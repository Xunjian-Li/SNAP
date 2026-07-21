# file: src/FitSNEBridge.jl

using LinearAlgebra
using Statistics
using MultivariateStats
using Random
using Printf

export tsne_sn_c, umap_sn_c

const FAST_TSNE_BINARY_VERSION = "0.1.0"

learning_rate_auto(n::Int) = max(200.0, n / 12.0)

_default_outtype(::Type{T}) where {T<:AbstractFloat} = T
_default_outtype(::Type{<:Real}) = Float64

function _resolve_outtype(
    X::AbstractMatrix{<:Real},
    outtype::Union{Nothing,Type}=nothing,
)
    if outtype !== nothing
        outtype <: AbstractFloat || throw(ArgumentError("outtype must be a subtype of AbstractFloat"))
        return outtype
    end
    return _default_outtype(eltype(X))
end

function _normalize_X!(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    μ = mean(X, dims=1)
    X .-= μ

    σ = std(X)
    σ > zero(T) || throw(ArgumentError("Zero std in X"))

    X ./= σ
    return X
end

function _reduce_dims_pca(
    X::AbstractMatrix{T},
    reduce_dims::Int,
) where {T<:AbstractFloat}
    if !(0 < reduce_dims < size(X, 2))
        return X
    end

    Xdn = transpose(X)
    M = fit(PCA, Xdn; maxoutdim=reduce_dims)
    return Matrix{T}(transpose(transform(M, Xdn)))
end

function _preprocess_X(
    X::AbstractMatrix{<:Real};
    normalize_X::Bool,
    reduce_dims::Int,
    outtype::Type{T},
) where {T<:AbstractFloat}
    Xf = Matrix{T}(X)

    if normalize_X
        _normalize_X!(Xf)
    end

    return _reduce_dims_pca(Xf, reduce_dims)
end

function pca_init(
    X::AbstractMatrix{<:Real};
    outtype::Type{T},
) where {T<:AbstractFloat}
    Xf = Matrix{T}(X)
    Xf .-= mean(Xf, dims=1)

    Xdn = transpose(Xf)
    M = fit(PCA, Xdn; maxoutdim=2)
    Y = Matrix{T}(transpose(transform(M, Xdn)))

    s = std(view(Y, :, 1))
    s > zero(T) || (s = one(T))
    Y ./= s
    Y .*= T(1e-4)

    return Y
end

function _write_matrix_rowmajor(io::IO, X::AbstractMatrix{<:Real})
    n, d = size(X)
    @inbounds for i in 1:n
        for j in 1:d
            write(io, Float64(X[i, j]))
        end
    end
    return nothing
end

function write_data_dat!(
    path::String,
    X::AbstractMatrix{T};
    theta::Real,
    perplexity::Real,
    no_dims::Int32,
    max_iter::Int32,
    stop_lying_iter::Int32,
    mom_switch_iter::Int32,
    momentum::Real,
    final_momentum::Real,
    learning_rate::Real,
    max_step_norm::Real,
    K::Int32,
    sigma::Real,
    nbody_algo::Int32,
    knn_algo::Int32,
    early_exag_coeff::Real,
    no_momentum_during_exag::Int32,
    n_trees::Int32,
    search_k::Int32,
    start_late_exag_iter::Int32,
    late_exag_coeff::Real,
    nterms::Int32,
    intervals_per_integer::Real,
    min_num_intervals::Int32,
    rand_seed::Int32,
    df::Real,
    load_affinities::Int32,
    initY::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
) where {T<:AbstractFloat}
    n, d = size(X)

    open(path, "w") do io
        write(io, Int32(n))
        write(io, Int32(d))
        write(io, Float64(theta))
        write(io, Float64(perplexity))
        write(io, Int32(no_dims))
        write(io, Int32(max_iter))
        write(io, Int32(stop_lying_iter))
        write(io, Int32(mom_switch_iter))
        write(io, Float64(momentum))
        write(io, Float64(final_momentum))
        write(io, Float64(learning_rate))
        write(io, Float64(max_step_norm))
        write(io, Int32(K))
        write(io, Float64(sigma))
        write(io, Int32(nbody_algo))
        write(io, Int32(knn_algo))
        write(io, Float64(early_exag_coeff))
        write(io, Int32(no_momentum_during_exag))
        write(io, Int32(n_trees))
        write(io, Int32(search_k))
        write(io, Int32(start_late_exag_iter))
        write(io, Float64(late_exag_coeff))
        write(io, Int32(nterms))
        write(io, Float64(intervals_per_integer))
        write(io, Int32(min_num_intervals))

        _write_matrix_rowmajor(io, X)

        write(io, Int32(rand_seed))
        write(io, Float64(df))
        write(io, Int32(load_affinities))

        if initY !== nothing
            size(initY, 1) == n || throw(ArgumentError("initY row count mismatch"))
            size(initY, 2) == Int(no_dims) || throw(ArgumentError("initY col count mismatch"))
            _write_matrix_rowmajor(io, initY)
        end
    end

    return nothing
end

function _read_matrix_rowmajor(io::IO, n::Int, d::Int, ::Type{T}) where {T<:AbstractFloat}
    Y = Matrix{T}(undef, n, d)
    @inbounds for i in 1:n
        for j in 1:d
            Y[i, j] = T(read(io, Float64))
        end
    end
    return Y
end

function read_result_dat(
    path::String,
    ::Type{T};
    read_costs::Bool=true,
) where {T<:AbstractFloat}
    open(path, "r") do io
        n = Int(read(io, Int32))
        d = Int(read(io, Int32))
        Y = _read_matrix_rowmajor(io, n, d, T)

        max_iter = Int(read(io, Int32))

        if read_costs
            costs = Vector{T}(undef, max_iter)
            @inbounds for t in 1:max_iter
                costs[t] = T(read(io, Float64))
            end
            return Y, costs
        else
            return Y, nothing
        end
    end
end

function _solver_envs(
    solver::String,
    sn_env::AbstractDict{<:AbstractString,<:AbstractString},
    ::Type{T},
) where {T<:AbstractFloat}
    envs =
        solver == "sn"      ? Dict{String,String}("FASTTSNE_SOLVER" => "sn") :
        solver == "umap_sn" ? Dict{String,String}("FASTTSNE_SOLVER" => "umap_sn") :
        solver == "gd"      ? Dict{String,String}() :
        throw(ArgumentError("solver must be \"gd\", \"sn\", or \"umap_sn\""))

    if T === Float32
        envs["FASTTSNE_FLOAT32"] = "1"
    end

    for (k, v) in sn_env
        envs[String(k)] = String(v)
    end

    return envs
end

function _run_fast_tsne!(
    tmpdir::String,
    fitsne_exe::String,
    nthreads_arg::Int,
    envs::Dict{String,String},
)
    cmd = `$fitsne_exe $FAST_TSNE_BINARY_VERSION data.dat result.dat $nthreads_arg`

    flush(stdout)
    flush(stderr)

    cd(tmpdir) do
        try
            if isempty(envs)
                run(cmd)
            else
                withenv(envs...) do
                    run(cmd)
                end
            end
        catch err
            @error "fast_tsne subprocess failed" exception=(err, catch_backtrace())
            flush(stdout)
            flush(stderr)
            rethrow()
        end
    end

    return nothing
end

function fast_tsne_run(
    X::AbstractMatrix{<:Real};
    reduce_dims::Int=50,
    perplexity::Real=30,
    max_iter::Int=100,
    exact::Bool=false,
    nbody_algo::String="FFT",
    knn_algo::String="annoy",
    theta::Real=0.5,
    initialization::String="pca",
    learning_rate="auto",
    early_exag_coeff::Real=12.0,
    stop_early_exag_iter::Int=4,
    mom_switch_iter::Int=250,
    momentum::Real=0.5,
    final_momentum::Real=0.8,
    nthreads::Int=-1,
    seed::Int=0,
    return_loss::Bool=false,
    nterms::Int=3,
    intervals_per_integer::Real=1.0,
    min_num_intervals::Int=50,
    n_trees::Int=50,
    search_k::Int=-1,
    fitsne_bin::Union{Nothing,String}=nothing,
    normalize_X::Bool=true,
    solver::String="sn",
    sn_env::AbstractDict{<:AbstractString,<:AbstractString}=Dict{String,String}(),
    keep_tmp::Bool=false,
    outtype::Union{Nothing,Type}=nothing,
)
    T = _resolve_outtype(X, outtype)

    fitsne_exe = abspath(expanduser(something(fitsne_bin, _default_fitsne_bin(solver))))
    isfile(fitsne_exe) || error("fast_tsne binary not found: $fitsne_exe")

    reset_timer!(TO)

    Xp = @ptimeit "preprocess" _preprocess_X(
        X;
        normalize_X=normalize_X,
        reduce_dims=reduce_dims,
        outtype=T,
    )

    theta_use = exact ? 0.0 : Float64(theta)
    n = size(Xp, 1)

    nbody_i =
        nbody_algo == "BH"  ? Int32(1) :
        nbody_algo == "FFT" ? Int32(2) :
        throw(ArgumentError("nbody_algo must be \"BH\" or \"FFT\""))

    knn_i =
        knn_algo == "annoy" ? Int32(1) :
        knn_algo == "hnsw"  ? Int32(2) :
        knn_algo == "vp"    ? Int32(3) :
        throw(ArgumentError("knn_algo must be \"annoy\", \"hnsw\", or \"vp\""))

    lr =
        learning_rate == "auto" ? learning_rate_auto(n) :
        learning_rate isa Number ? Float64(learning_rate) :
        throw(ArgumentError("learning_rate must be \"auto\" or a number"))

    nthreads_arg = nthreads < 0 ? 0 : nthreads
    perp = Float64(perplexity)
    sk = search_k < 0 ? Int32(round(Int, 3 * perp * n_trees)) : Int32(search_k)

    initY = @ptimeit "initY" begin
        if initialization == "pca"
            pca_init(Xp; outtype=T)
        elseif initialization == "random"
            nothing
        else
            throw(ArgumentError("initialization must be \"pca\" or \"random\""))
        end
    end

    tmpdir, data_path, result_path = @ptimeit "mktemp" begin
        td = mktempdir()
        (td, joinpath(td, "data.dat"), joinpath(td, "result.dat"))
    end

    try
        @ptimeit "write_dat" begin
            write_data_dat!(
                data_path,
                Xp;
                theta=theta_use,
                perplexity=perp,
                no_dims=Int32(2),
                max_iter=Int32(max_iter),
                stop_lying_iter=Int32(stop_early_exag_iter),
                mom_switch_iter=Int32(mom_switch_iter),
                momentum=Float64(momentum),
                final_momentum=Float64(final_momentum),
                learning_rate=lr,
                max_step_norm=-1.0,
                K=Int32(-1),
                sigma=-1.0,
                nbody_algo=nbody_i,
                knn_algo=knn_i,
                early_exag_coeff=Float64(early_exag_coeff),
                no_momentum_during_exag=Int32(0),
                n_trees=Int32(n_trees),
                search_k=sk,
                start_late_exag_iter=Int32(-1),
                late_exag_coeff=-1.0,
                nterms=Int32(nterms),
                intervals_per_integer=Float64(intervals_per_integer),
                min_num_intervals=Int32(min_num_intervals),
                rand_seed=Int32(seed),
                df=1.0,
                load_affinities=Int32(0),
                initY=initY,
            )
        end

        @ptimeit "run_cpp" begin
            _run_fast_tsne!(
                tmpdir,
                fitsne_exe,
                nthreads_arg,
                _solver_envs(solver, sn_env, T),
            )
        end

        Y, costs = @ptimeit "read_dat" read_result_dat(
            result_path,
            T;
            read_costs=return_loss,
        )

        show(stdout, MIME"text/plain"(), TO)
        println()

        return return_loss ? (Y, costs) : (Y, nothing)
    finally
        if keep_tmp
            @info "keep_tmp=true; tmpdir kept at $tmpdir"
        else
            rm(tmpdir; recursive=true, force=true)
        end
    end
end

function tsne_sn_c(
    X::AbstractMatrix{<:Real};
    reduce_dims::Int = 50,
    perplexity::Real = 30.0,
    max_iter::Int = 50,
    nbody_algo::String = "FFT",
    knn_algo::String = "annoy",
    theta::Real = 0.5,
    initialization::String = "pca",
    learning_rate = "auto",
    early_exag_coeff::Real = 12.0,
    stop_early_exag_iter::Int = 3,
    nthreads::Int = -1,
    seed::Int = rand(0:Int(typemax(Int32))),
    return_loss::Bool = false,
    nterms::Int = 3,
    intervals_per_integer::Real = 1.0,
    min_num_intervals::Int = 50,
    n_trees::Int = 50,
    search_k::Int = -1,
    fitsne_bin::Union{Nothing,String} = nothing,
    exact::Bool = false,
    solver::String = "sn",

    # Sparse Newton parameters
    mu::Real = 1e-3,
    Kcg::Int = 5,
    cg_reltol::Real = 1e-3,
    cg_maxit::Int = 30,
    eps0::Real = 1e-3,
    sn_verbose::Bool = false,

    # Additional or overriding environment variables
    sn_env::AbstractDict = Dict{String,String}(),

    keep_tmp::Bool = false,
    outtype::Union{Nothing,Type} = nothing,
)
    n = size(X, 1)
    n > 0 || throw(ArgumentError("X must contain at least one observation."))

    env = Dict{String,String}(
        "FASTTSNE_SN_MU"         => string(mu / n),
        "FASTTSNE_SN_KCG"        => string(Kcg),
        "FASTTSNE_SN_LIN_RELTOL" => string(cg_reltol),
        "FASTTSNE_SN_LIN_MAXIT"  => string(cg_maxit),
        "FASTTSNE_EPS0"          => string(eps0),
        "FASTTSNE_SN_VERBOSE"    => string(sn_verbose),
    )

    # Explicit sn_env entries override the keyword parameters above
    for (key, value) in sn_env
        env[string(key)] = string(value)
    end

    return fast_tsne_run(
        X;
        reduce_dims = reduce_dims,
        perplexity = perplexity,
        max_iter = max_iter,
        nbody_algo = nbody_algo,
        knn_algo = knn_algo,
        theta = theta,
        initialization = initialization,
        learning_rate = learning_rate,
        early_exag_coeff = early_exag_coeff,
        stop_early_exag_iter = stop_early_exag_iter,
        nthreads = nthreads,
        seed = seed,
        return_loss = return_loss,
        nterms = nterms,
        intervals_per_integer = intervals_per_integer,
        min_num_intervals = min_num_intervals,
        n_trees = n_trees,
        search_k = search_k,
        fitsne_bin = fitsne_bin,
        normalize_X = true,
        exact = exact,
        solver = solver,
        sn_env = env,
        keep_tmp = keep_tmp,
        outtype = outtype,
    )
end

function umap_sn_c(
    X::AbstractMatrix{<:Real};
    reduce_dims::Int = 50,
    perplexity::Real = 30.0,
    max_iter::Int = 50,
    nbody_algo::String = "FFT",
    knn_algo::String = "annoy",
    theta::Real = 0.5,
    initialization::String = "pca",
    learning_rate = "auto",
    early_exag_coeff::Real = 12.0,
    stop_early_exag_iter::Int = 3,
    nthreads::Int = -1,
    seed::Int = rand(0:Int(typemax(Int32))),
    return_loss::Bool = false,
    nterms::Int = 3,
    intervals_per_integer::Real = 1.0,
    min_num_intervals::Int = 50,
    n_trees::Int = 50,
    search_k::Int = -1,
    fitsne_bin::Union{Nothing,String} = nothing,
    exact::Bool = false,

    # UMAP parameters
    spread::Real = 1.0,
    min_dist::Real = 0.1,
    gamma::Union{Nothing,Real} = nothing,
    n_neighbors::Int = 15,

    # Sparse Newton parameters
    Kcg::Int = 10,
    cg_reltol::Real = 1e-2,
    cg_maxit::Int = 30,
    eps0::Real = 1e-3,
    verbose::Bool = false,

    # Extra or overriding environment variables
    sn_env::AbstractDict = Dict{String,String}(),

    keep_tmp::Bool = false,
    outtype::Union{Nothing,Type} = nothing,
)
    n = size(X, 1)

    # Default corresponding to 10 / n
    gamma_value = isnothing(gamma) ? 10 / n : gamma / n

    env = Dict{String,String}(
        "FASTUMAP_SPREAD"          => string(spread),
        "FASTUMAP_MIN_DIST"        => string(min_dist),
        "FASTUMAP_GAMMA"           => string(gamma_value),
        "FASTUMAP_N_NEIGHBORS"     => string(n_neighbors),
        "FASTUMAP_SN_KCG"          => string(Kcg),
        "FASTUMAP_SN_LIN_RELTOL"   => string(cg_reltol),
        "FASTUMAP_EPS0"            => string(eps0),
        "FASTUMAP_SN_VERBOSE"      => string(verbose),
        "FASTTSNE_SN_LIN_MAXIT"    => string(cg_maxit),
    )

    # User-provided sn_env values override the explicit defaults above
    for (key, value) in sn_env
        env[string(key)] = string(value)
    end

    return fast_tsne_run(
        X;
        reduce_dims = reduce_dims,
        perplexity = perplexity,
        max_iter = max_iter,
        nbody_algo = nbody_algo,
        knn_algo = knn_algo,
        theta = theta,
        initialization = initialization,
        learning_rate = learning_rate,
        early_exag_coeff = early_exag_coeff,
        stop_early_exag_iter = stop_early_exag_iter,
        nthreads = nthreads,
        seed = seed,
        return_loss = return_loss,
        nterms = nterms,
        intervals_per_integer = intervals_per_integer,
        min_num_intervals = min_num_intervals,
        n_trees = n_trees,
        search_k = search_k,
        fitsne_bin = fitsne_bin,
        normalize_X = true,
        exact = exact,
        solver = "umap_sn",
        sn_env = env,
        keep_tmp = keep_tmp,
        outtype = outtype,
    )
end

