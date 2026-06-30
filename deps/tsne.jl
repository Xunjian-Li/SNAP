# src/tsne.jl
# Public API: tsne(X; kwargs...) -> Y

"""
    tsne(X; kwargs...) -> Y::Matrix{Float64}

Run Sparse-Newton t-SNE on the data matrix `X` (n × d, rows = samples).
Returns the 2-D embedding `Y` (n × 2).

# Key parameters

| Parameter                | Default  | Description                                      |
|--------------------------|----------|--------------------------------------------------|
| `perplexity`             | 50.0     | Perplexity (≈ effective number of neighbours)    |
| `max_iter`               | 1000     | Total gradient iterations                        |
| `early_exag_coeff`       | 12.0     | Early-exaggeration multiplier on P               |
| `stop_early_exag_iter`   | 250      | Iteration to end early exaggeration              |
| `reduce_dims`            | 50       | PCA pre-reduction dimension (0 = skip)           |
| `initialization`         | "pca"    | `"pca"` or `"random"`                           |
| `nthreads`               | -1       | Worker threads (-1 = all available)              |
| `seed`                   | 0        | Random seed                                      |
| `return_loss`            | false    | Also return per-iteration KL costs               |
| `solver`                 | "sn"     | `"sn"` (Sparse Newton) or `"gd"` (gradient desc)|

# Sparse Newton tuning

| Parameter         | Default | Description                              |
|-------------------|---------|------------------------------------------|
| `sn_mu`           | auto    | PCG regularisation μ (auto = 2e-4/n)    |
| `sn_lin_reltol`   | 1e-2    | PCG relative tolerance                  |
| `sn_lin_maxit`    | 50      | PCG max iterations                      |
| `sn_alpha_max`    | 10.0    | Max step-size multiplier α              |
| `sn_warm_start`   | true    | Warm-start PCG from previous δ          |
| `sn_verbose`      | false   | Per-iteration SN diagnostics            |
"""
function tsne(
    X::AbstractMatrix{<:Real};
    # ── Data / embedding ──────────────────────────────────────
    reduce_dims::Int          = 50,
    perplexity::Real          = 50.0,
    initialization::String    = "pca",
    seed::Int                 = 0,
    # ── Optimisation schedule ─────────────────────────────────
    max_iter::Int             = 1000,
    early_exag_coeff::Real    = 12.0,
    stop_early_exag_iter::Int = 250,
    mom_switch_iter::Int      = 250,
    momentum::Real            = 0.5,
    final_momentum::Real      = 0.8,
    learning_rate             = "auto",
    # ── Solver ────────────────────────────────────────────────
    solver::String            = "sn",
    # ── Sparse Newton parameters ──────────────────────────────
    sn_mu::Real               = -1.0,   # -1 = auto (2e-4/n)
    sn_lin_reltol::Real       = 1e-2,
    sn_lin_maxit::Int         = 50,
    sn_alpha_max::Real        = 10.0,
    sn_warm_start::Bool       = true,
    sn_verbose::Bool          = false,
    # ── FFT approximation ─────────────────────────────────────
    nterms::Int               = 3,
    intervals_per_integer::Real = 1.0,
    min_num_intervals::Int    = 50,
    # ── KNN ───────────────────────────────────────────────────
    knn_algo::String          = "annoy",
    n_trees::Int              = 50,
    search_k::Int             = -1,
    # ── Misc ──────────────────────────────────────────────────
    nthreads::Int             = -1,
    return_loss::Bool         = false,
    keep_tmp::Bool            = false,
)
    # ── Validate ──────────────────────────────────────────────────────────
    solver in ("sn", "gd") || error("solver must be \"sn\" or \"gd\"")
    initialization in ("pca", "random") ||
        error("initialization must be \"pca\" or \"random\"")

    binary = _binary()

    # ── Prepare data ──────────────────────────────────────────────────────
    Xf = Matrix{Float64}(X)
    n, d = size(Xf)

    Xf .-= mean(Xf, dims=1)
    σ = std(Xf)
    σ > 0 || error("X has zero standard deviation")
    Xf ./= σ

    if 0 < reduce_dims < d
        Xf = _pca(Xf, reduce_dims)
    end

    # ── Learning rate ─────────────────────────────────────────────────────
    lr = if learning_rate == "auto"
        _lr_auto(n)
    elseif learning_rate isa Number
        Float64(learning_rate)
    else
        error("learning_rate must be \"auto\" or a number")
    end

    # ── KNN encoding ──────────────────────────────────────────────────────
    nbody_i = Int32(2)   # FFT
    knn_i   = knn_algo == "annoy" ? Int32(1) :
              knn_algo == "vp"    ? Int32(2) :
              error("knn_algo must be \"annoy\" or \"vp\"")

    perp = Float64(perplexity)
    sk   = search_k < 0 ? Int32(round(Int, 3 * perp * n_trees)) : Int32(search_k)

    # ── Initialisation ────────────────────────────────────────────────────
    initY = if initialization == "pca"
        Y0 = _pca_init_2d(Xf)
        Y0 ./= max(std(view(Y0, :, 1)), eps(Float64))
        Y0 .*= 1e-4
        Y0
    else
        nothing
    end

    # ── Temp dir ──────────────────────────────────────────────────────────
    tmpdir      = mktempdir()
    data_path   = joinpath(tmpdir, "data.dat")
    result_path = joinpath(tmpdir, "result.dat")

    _write_data!(
        data_path, Xf;
        theta                  = Float64(0.5),
        perplexity             = perp,
        no_dims                = Int32(2),
        max_iter               = Int32(max_iter),
        stop_lying_iter        = Int32(stop_early_exag_iter),
        mom_switch_iter        = Int32(mom_switch_iter),
        momentum               = Float64(momentum),
        final_momentum         = Float64(final_momentum),
        learning_rate          = lr,
        max_step_norm          = -1.0,
        K                      = Int32(-1),
        sigma                  = -1.0,
        nbody_algo             = nbody_i,
        knn_algo               = knn_i,
        early_exag_coeff       = Float64(early_exag_coeff),
        no_momentum_during_exag = Int32(0),
        n_trees                = Int32(n_trees),
        search_k               = sk,
        start_late_exag_iter   = Int32(-1),
        late_exag_coeff        = -1.0,
        nterms                 = Int32(nterms),
        intervals_per_integer  = Float64(intervals_per_integer),
        min_num_intervals      = Int32(min_num_intervals),
        rand_seed              = Int32(seed),
        df                     = 1.0,
        load_affinities        = Int32(0),
        initY                  = initY,
    )

    # ── Build environment ─────────────────────────────────────────────────
    env = Dict{String,String}()

    if solver == "sn"
        env["FASTTSNE_SOLVER"] = "sn"

        mu_val = sn_mu < 0 ? 2e-4 / n : Float64(sn_mu)
        env["FASTTSNE_SN_MU"]          = string(mu_val)
        env["FASTTSNE_SN_LIN_RELTOL"]  = string(Float64(sn_lin_reltol))
        env["FASTTSNE_SN_LIN_MAXIT"]   = string(sn_lin_maxit)
        env["FASTTSNE_SN_ALPHA_MAX"]   = string(Float64(sn_alpha_max))
        env["FASTTSNE_SN_WARM_START"]  = sn_warm_start ? "1" : "0"
        env["FASTTSNE_SN_VERBOSE"]     = sn_verbose ? "1" : "0"
    end

    nthreads_arg = nthreads < 0 ? 0 : nthreads

    # ── Run ───────────────────────────────────────────────────────────────
    cd(tmpdir) do
        withenv(env...) do
            run(`$binary 0.1.0 data.dat result.dat $nthreads_arg`)
        end
    end

    Y, costs = _read_result(result_path)

    if !keep_tmp
        rm(tmpdir; recursive=true, force=true)
    else
        @info "keep_tmp=true; tmpdir kept at $tmpdir"
    end

    return return_loss ? (Y, costs) : Y
end
