# The FFT N-body approximation replicates the original FIt-SNE (nbodyfft.cpp):
#   - Lagrange polynomial interpolation (not B-spline)
#   - Toeplitz-to-circulant embedding for convolution
#   - Charges in the top-left quadrant; results read from bottom-right quadrant
#   - Two separate convolution passes:
#       Pass 1: squared kernel w² × charges [xs, ys, 1]  → repulsive gradient numerator
#       Pass 2: linear  kernel w  × charge  [1]          → partition function Z = Σ_{i≠j} w_ij
#   - Julia's irfft is normalized; no manual division by nf² needed


# P / affinity construction (useful for reuse)
export fitsne_build_sparse_P
export csr_to_undirected_edges
export csr_row_topk_sym_edges
export symmetrize_edges
export knn_search_max
export perplexity_knn_parallel!
export default_K_attr, default_Kcg

# Force backends & caches (public because user may choose backend / reuse cache)
export JuliaFftCache, FftCache
export julia_fft_init, julia_fft_free!
export BHCache2D

# Public evaluation hooks (debug / research)
export grad_sparse_rep!
export kl_sparse_edge

# Convenience
export center2!

# Re-export the connected-edge builder (optional but useful)
export ConnectedSparseGraph
# const ConnectedSparseGraph =
#     ConnectedSparseGraph.ConnectedSparseGraph
export csr_row_topk_connected_edges_fast
# const csr_row_topk_connected_edges_fast =
#     ConnectedSparseGraph.csr_row_topk_connected_edges_fast

export sne_kl


# const PROFILE = true
# const TO = TimerOutput()

# macro ptimeit(lbl, ex)
#     PROFILE ?
#         esc(:(TimerOutputs.@timeit($TO, $lbl, $ex))) :
#         esc(ex)
# end

# ===========================================================================
# FFT repulsive-force cache
# ===========================================================================

mutable struct JuliaFftCache
    n::Int
    n_interp::Int
    min_num_intervals::Int
    intervals_per_integer::Float64

    M::Int
    lo::Float64
    hi::Float64
    box_width::Float64

    x_tilde::Vector{Float64}

    fft_kernel_sq::Matrix{ComplexF64}
    fft_kernel_lin::Matrix{ComplexF64}

    wc_sq::Array{Float64,3}
    wc_lin::Matrix{Float64}

    phi_sq::Array{Float64,3}
    phi_lin::Matrix{Float64}

    fi::Matrix{Float64}
    fc::Matrix{ComplexF64}
    fr::Matrix{Float64}

    # FFTW plans — avoid Any (dynamic dispatch can trigger allocations/slow paths)
    pfwd::AbstractFFTs.Plan
    pinv::AbstractFFTs.Plan

    spc::Vector{Float64}
    lw::Vector{Float64}
    lw2::Vector{Float64}
    Z_lin::Base.RefValue{Float64}

    cache_M::Int
    cache_lo::Float64
    cache_hi::Float64
end

function julia_fft_init(
    n::Integer;
    nip::Integer = 3,
    intervals_per_integer::Real = 1.0,
    min_num_intervals::Integer = 50,
)
    n = Int(n)
    M0 = Int(min_num_intervals)

    P0  = nip * M0
    nf0 = 2P0
    nc  = nf0 ÷ 2 + 1

    fi0 = zeros(nf0, nf0)
    fc0 = zeros(ComplexF64, nc, nf0)

    return JuliaFftCache(
        n,
        Int(nip),
        M0,
        Float64(intervals_per_integer),

        M0,
        0.0,
        1.0,
        1.0 / M0,

        zeros(P0),

        zeros(ComplexF64, nc, nf0),
        zeros(ComplexF64, nc, nf0),

        zeros(P0, P0, 3),
        zeros(P0, P0),

        zeros(P0, P0, 3),
        zeros(P0, P0),

        fi0,
        fc0,
        zeros(nf0, nf0),

        plan_rfft(fi0),
        plan_irfft(fc0, nf0),

        [(k - 0.5) / nip for k in 1:nip],
        zeros(nip),
        zeros(nip),
        Ref(0.0),

        -1,
        NaN,
        NaN,
    )
end

julia_fft_free!(::JuliaFftCache) = nothing
julia_fft_free!(::Nothing) = nothing

# ---------------------------------------------------------------------------
# Grid size selection — mirrors the allowed list in the original tsne.cpp
# ---------------------------------------------------------------------------
function _compute_M(lo::Float64, hi::Float64, ipi::Float64, min_M::Int)::Int
    M_raw = max(min_M, floor(Int, (hi - lo) / ipi))

    allowed = (
        25, 36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96, 100, 110, 120, 130,
        140, 150, 175, 200, 225, 250, 275, 300, 350, 400, 450, 500,
    )

    for a in allowed
        a >= M_raw && return a
    end

    return M_raw
end

# Reallocate all size-dependent buffers and recreate FFTW plans.
# Called only when M changes (expensive due to plan creation).
function _rebuild_buffers!(fc::JuliaFftCache, M::Int)
    nip = fc.n_interp
    P   = nip * M
    nf  = 2P
    nc  = nf ÷ 2 + 1

    fi_new = zeros(nf, nf)
    fc_new = zeros(ComplexF64, nc, nf)

    fc.M = M

    fc.wc_sq  = zeros(P, P, 3)
    fc.wc_lin = zeros(P, P)

    fc.phi_sq  = zeros(P, P, 3)
    fc.phi_lin = zeros(P, P)

    fc.fi = fi_new
    fc.fc = fc_new
    fc.fr = zeros(nf, nf)

    fc.pfwd = plan_rfft(fi_new)
    fc.pinv = plan_irfft(fc_new, nf)

    fc.x_tilde = zeros(P)

    h_spc = 1.0 / nip
    fc.spc = [(k - 0.5) * h_spc for k in 1:nip]

    fc.lw  = zeros(nip)
    fc.lw2 = zeros(nip)

    fc.fft_kernel_sq  = zeros(ComplexF64, nc, nf)
    fc.fft_kernel_lin = zeros(ComplexF64, nc, nf)

    fc.cache_M  = M
    fc.cache_lo = NaN
    fc.cache_hi = NaN
    
    if M != fc.M
        @show fc.M M
    end

    return nothing
end

# Recompute interpolation nodes and kernel FFTs for new spatial bounds.
# Called whenever lo/hi change (cheaper than full rebuild).
function _update_bounds!(fc::JuliaFftCache, lo::Float64, hi::Float64, s::Float64)
    M   = fc.M
    nip = fc.n_interp

    bw = (hi - lo) / M
    h  = 1.0 / nip
    hr = h * bw

    P = nip * M

    for k in 1:P
        fc.x_tilde[k] = lo + hr / 2 + (k - 1) * hr
    end

    xt  = fc.x_tilde
    fi  = fc.fi
    fco = fc.fc

    fill!(fi, 0.0)
    for i in 0:P-1, j in 0:P-1
        r2 = (xt[1] - xt[j + 1])^2 + (xt[1] - xt[i + 1])^2
        vsq = (1.0 / (1.0 + r2 / s))^2

        fi[P + i + 1, P + j + 1] = vsq

        i > 0 && (fi[P - i + 1, P + j + 1] = vsq)
        j > 0 && (fi[P + i + 1, P - j + 1] = vsq)
        i > 0 && j > 0 && (fi[P - i + 1, P - j + 1] = vsq)
    end

    FFTW.mul!(fco, fc.pfwd, fi)  # <-- was mul!
    copyto!(fc.fft_kernel_sq, fco)

    fill!(fi, 0.0)
    for i in 0:P-1, j in 0:P-1
        r2 = (xt[1] - xt[j + 1])^2 + (xt[1] - xt[i + 1])^2
        vlin = 1.0 / (1.0 + r2 / s)

        fi[P + i + 1, P + j + 1] = vlin

        i > 0 && (fi[P - i + 1, P + j + 1] = vlin)
        j > 0 && (fi[P + i + 1, P - j + 1] = vlin)
        i > 0 && j > 0 && (fi[P - i + 1, P - j + 1] = vlin)
    end

    FFTW.mul!(fco, fc.pfwd, fi)  # <-- was mul!
    copyto!(fc.fft_kernel_lin, fco)

    fc.box_width = bw
    fc.lo = lo
    fc.hi = hi

    fc.cache_lo = lo
    fc.cache_hi = hi

    return nothing
end

function _rebuild!(fc::JuliaFftCache, lo::Float64, hi::Float64, s::Float64)
    M = _compute_M(lo, hi, fc.intervals_per_integer, fc.min_num_intervals)

    if M != fc.M
        _rebuild_buffers!(fc, M)
    end

    _update_bounds!(fc, lo, hi, s)

    return nothing
end

# ---------------------------------------------------------------------------
# Lagrange polynomial weights for a single point inside its box.
# Matches the original interpolate() in nbodyfft.cpp.
# ---------------------------------------------------------------------------
@inline function _lagrange_weights!(
    out::Vector{Float64},
    y_in_box::Float64,
    spacings::Vector{Float64},
    n_interp::Int,
)
    for i in 1:n_interp
        d = 1.0
        for j in 1:n_interp
            j != i && (d *= spacings[i] - spacings[j])
        end

        v = 1.0
        for k in 1:n_interp
            k != i && (v *= y_in_box - spacings[k])
        end

        out[i] = v / d
    end

    return nothing
end

# ---------------------------------------------------------------------------
# Step 1 — Scatter: interpolate point charges onto the P×P node grid.
# ---------------------------------------------------------------------------
function _scatter!(
    fc::JuliaFftCache,
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64},
)
    N   = length(xs)
    M   = fc.M
    nip = fc.n_interp

    bw = fc.box_width
    lo = fc.lo

    spc_v = fc.spc
    lw    = fc.lw
    lw2   = fc.lw2

    fill!(fc.wc_sq, 0.0)
    fill!(fc.wc_lin, 0.0)

    for i in 1:N
        xi = xs[i]
        yi = ys[i]

        (!isfinite(xi) || !isfinite(yi)) && continue

        bxi = clamp(floor(Int, (xi - lo) / bw), 0, M - 1)
        byi = clamp(floor(Int, (yi - lo) / bw), 0, M - 1)

        xib = clamp((xi - (lo + bxi * bw)) / bw, 0.0, 1.0)
        yib = clamp((yi - (lo + byi * bw)) / bw, 0.0, 1.0)

        _lagrange_weights!(lw,  xib, spc_v, nip)
        _lagrange_weights!(lw2, yib, spc_v, nip)

        for ii in 1:nip
            r = bxi * nip + ii
            @inbounds for jj in 1:nip
                c = byi * nip + jj
                w = lw[ii] * lw2[jj]

                fc.wc_sq[r, c, 1] += w * xi
                fc.wc_sq[r, c, 2] += w * yi
                fc.wc_sq[r, c, 3] += w

                fc.wc_lin[r, c] += w
            end
        end
    end

    return nothing
end

# ---------------------------------------------------------------------------
# Step 2 — Convolve: FFT-based convolution for each charge term.
# ---------------------------------------------------------------------------
function _convolve!(fc::JuliaFftCache)
    P = fc.n_interp * fc.M

    fi   = fc.fi
    fco  = fc.fc
    fr   = fc.fr
    pfwd = fc.pfwd
    pinv = fc.pinv

    Ksq  = fc.fft_kernel_sq
    Klin = fc.fft_kernel_lin

    for d in 1:3
        phi_d = @view fc.phi_sq[:, :, d]
        wc_d  = @view fc.wc_sq[:, :, d]

        fill!(fi, 0.0)
        @inbounds for j in 1:P, i in 1:P
            fi[i, j] = wc_d[i, j]
        end

        FFTW.mul!(fco, pfwd, fi)

        @inbounds for k in eachindex(fco)
            fco[k] *= Ksq[k]
        end

        FFTW.mul!(fr, pinv, fco)

        @inbounds for j in 1:P, i in 1:P
            phi_d[i, j] = fr[P + i, P + j]
        end
    end

    fill!(fi, 0.0)
    @inbounds for j in 1:P, i in 1:P
        fi[i, j] = fc.wc_lin[i, j]
    end

    FFTW.mul!(fco, pfwd, fi)  # <-- was mul!
    @inbounds for k in eachindex(fco)
        fco[k] *= Klin[k]
    end

    FFTW.mul!(fr, pinv, fco)  # <-- was mul!
    @inbounds for j in 1:P, i in 1:P
        fc.phi_lin[i, j] = fr[P + i, P + j]
    end

    return nothing
end

# ---------------------------------------------------------------------------
# Step 3 — Gather: interpolate node values back to each point.
# ---------------------------------------------------------------------------
function _gather!(
    G::Matrix{Float64},
    fc::JuliaFftCache,
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64},
)
    N   = length(xs)
    M   = fc.M
    nip = fc.n_interp

    bw = fc.box_width
    lo = fc.lo

    spc_v = fc.spc
    lw    = fc.lw
    lw2   = fc.lw2

    fill!(G, 0.0)

    Z_lin = 0.0

    for i in 1:N
        xi = xs[i]
        yi = ys[i]

        (!isfinite(xi) || !isfinite(yi)) && continue

        bxi = clamp(floor(Int, (xi - lo) / bw), 0, M - 1)
        byi = clamp(floor(Int, (yi - lo) / bw), 0, M - 1)

        xib = clamp((xi - (lo + bxi * bw)) / bw, 0.0, 1.0)
        yib = clamp((yi - (lo + byi * bw)) / bw, 0.0, 1.0)

        _lagrange_weights!(lw,  xib, spc_v, nip)
        _lagrange_weights!(lw2, yib, spc_v, nip)

        p1   = 0.0
        p2   = 0.0
        p3   = 0.0
        plin = 0.0

        for ii in 1:nip
            r = bxi * nip + ii
            @inbounds for jj in 1:nip
                c = byi * nip + jj
                w = lw[ii] * lw2[jj]

                p1   += w * fc.phi_sq[r, c, 1]
                p2   += w * fc.phi_sq[r, c, 2]
                p3   += w * fc.phi_sq[r, c, 3]
                plin += w * fc.phi_lin[r, c]
            end
        end

        Z_lin += plin

        G[i, 1] = xi * p3 - p1
        G[i, 2] = yi * p3 - p2
    end

    # Subtract self-interaction: each point contributes w(0,0)=1 to its own sum
    fc.Z_lin[] = max(Z_lin - N, eps(Float64))

    return nothing
end

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

function julia_fft_repulsive_full!(
    fc::JuliaFftCache,
    G::Matrix{Float64},
    Y::Matrix{Float64},
    s::Float64,
)::Float64
    xs = view(Y, :, 1)
    ys = view(Y, :, 2)

    # -----------------------------------------------------------------------
    # FIt-SNE style: square bbox + padding + hysteresis (only grow) + M nondecreasing
    # -----------------------------------------------------------------------
    xmin =  Inf
    xmax = -Inf
    ymin =  Inf
    ymax = -Inf

    @inbounds for i in eachindex(xs)
        x = xs[i]
        y = ys[i]
        (!isfinite(x) || !isfinite(y)) && continue

        x < xmin && (xmin = x)
        x > xmax && (xmax = x)

        y < ymin && (ymin = y)
        y > ymax && (ymax = y)
    end

    if xmin == Inf
        fill!(G, 0.0)
        return eps(Float64)
    end

    # Square box around center
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    xrange = xmax - xmin
    yrange = ymax - ymin
    range  = max(xrange, yrange)

    # Avoid degenerate
    range = max(range, 1e-4)

    # Padding (FIt-SNE typically uses some margin)
    pad_frac = 0.05 ## key parameter increasing space
    half = 0.5 * range * (1.0 + 2.0 * pad_frac)

    lo_new = min(cx - half, cy - half)
    hi_new = max(cx + half, cy + half)

    # Hysteresis: only grow bbox (never shrink)
    # If we already have a valid cached bbox and it contains the new bbox,
    # we do nothing (no kernel rebuild).
    bbox_grew = true
    if isfinite(fc.cache_lo) && isfinite(fc.cache_hi)
        if lo_new >= fc.cache_lo && hi_new <= fc.cache_hi
            bbox_grew = false
            lo_new = fc.cache_lo
            hi_new = fc.cache_hi
        else
            # Expand from the cached box to include the new one (still square)
            lo_new = min(lo_new, fc.cache_lo)
            hi_new = max(hi_new, fc.cache_hi)

            # Keep square after merging
            c  = 0.5 * (lo_new + hi_new)
            r  = hi_new - lo_new
            r  = max(r, 1e-4)
            hh = 0.5 * r
            lo_new = c - hh
            hi_new = c + hh
        end
    end

    # Compute M from (possibly expanded) bbox, but NEVER decrease M
    M_needed = _compute_M(
        lo_new,
        hi_new,
        fc.intervals_per_integer,
        fc.min_num_intervals,
    )
    if fc.cache_M > 0
        M_needed = max(M_needed, fc.cache_M)
    end

    # Decide what to update:
    #  - M changed => rebuild buffers/plans AND update bounds/kernel FFT
    #  - bbox grew (but M same) => only update bounds/kernel FFT
    #  - else => do nothing
    if fc.cache_M != M_needed
        _rebuild_buffers!(fc, M_needed)
        _update_bounds!(fc, lo_new, hi_new, s)
        fc.cache_M  = M_needed
        fc.cache_lo = lo_new
        fc.cache_hi = hi_new
    elseif bbox_grew
        _update_bounds!(fc, lo_new, hi_new, s)
        fc.cache_lo = lo_new
        fc.cache_hi = hi_new
    end

    # -----------------------------------------------------------------------
    # The rest stays identical
    # -----------------------------------------------------------------------
    _scatter!(fc, xs, ys)
    _convolve!(fc)
    _gather!(G, fc, xs, ys)

    return fc.Z_lin[]
end

function julia_fft_repulsive_fixedgrid!(
    fc::JuliaFftCache,
    Gtmp::Matrix{Float64},
    Ytmp::Matrix{Float64},
    s::Float64,
)
    xs = view(Ytmp, :, 1)
    ys = view(Ytmp, :, 2)

    _scatter!(fc, xs, ys)
    _convolve!(fc)
    _gather!(Gtmp, fc, xs, ys)

    return nothing
end

# Aliases for backward compatibility with the rest of the module
const FftCache = JuliaFftCache

fftcpp_init!(
    n;
    lib = nothing,
    nip = 3,
    intervals_per_integer = 1.0,
    min_num_intervals = 50,
    nthreads = 1,
) = julia_fft_init(
    n;
    nip = nip,
    intervals_per_integer = intervals_per_integer,
    min_num_intervals = min_num_intervals,
)

fftcpp_free!(fc::JuliaFftCache) = julia_fft_free!(fc)

fftcpp_repulsive_full!(fc, G, Y, s) =
    julia_fft_repulsive_full!(fc, G, Y, s)

fftcpp_repulsive_fixedgrid!(fc, Gtmp, Ytmp, s) =
    julia_fft_repulsive_fixedgrid!(fc, Gtmp, Ytmp, s)

_cpp_default_lib() = ""

# ------------------------------------------------------------------

# ==========================================================
# Utility functions and main solver — identical to the original module.
# ==========================================================

@inline function center2!(Y::Matrix{Float64})
    μ1 = mean(@view Y[:, 1])
    μ2 = mean(@view Y[:, 2])

    @inbounds for i in 1:size(Y, 1)
        Y[i, 1] -= μ1
        Y[i, 2] -= μ2
    end

    return nothing
end

@inline function pack2!(v::Vector{Float64}, M::Matrix{Float64})
    @inbounds for i in 1:size(M, 1)
        v[2i - 1] = M[i, 1]
        v[2i]     = M[i, 2]
    end

    return v
end

@inline function axpy2!(Y::Matrix{Float64}, α::Float64, d::Vector{Float64})
    @inbounds for i in 1:size(Y, 1)
        Y[i, 1] += α * d[2i - 1]
        Y[i, 2] += α * d[2i]
    end

    return Y
end

# KNN search and perplexity-based affinities

function knn_search_max(X::Matrix{Float64}, Kmax::Int)
    data = permutedims(X)
    tree = KDTree(data)

    idxs, dists = knn(tree, data, Kmax + 1, true)

    n = size(X, 1)

    nbrs = Matrix{Int}(undef, n, Kmax)
    d2   = Matrix{Float64}(undef, n, Kmax)

    @inbounds for i in 1:n
        kk = 0

        ids = idxs[i]
        ds  = dists[i]

        for t in 1:length(ids)
            j = ids[t]
            j == i && continue

            kk += 1
            nbrs[i, kk] = j
            d2[i, kk]   = ds[t]

            kk == Kmax && break
        end
    end

    return nbrs, d2
end

@inline function _Hbeta_knn!(P::Vector{Float64}, D::Vector{Float64}, β::Float64)
    @inbounds @. P = exp(-β * D)

    s = sum(P)
    s = max(s, eps(Float64))

    H = log(s) + β * dot(D, P) / s

    @inbounds @. P = P / s

    return H
end

function perplexity_knn_parallel!(
    pdir::AbstractMatrix{Float64},
    d2::AbstractMatrix{Float64},
    perplexity::Float64;
    tol::Float64 = 1e-5,
    max_iter::Int = 50,
)
    n, K = size(d2)

    @assert size(pdir, 1) == n
    @assert size(pdir, 2) == K

    Ht = log(perplexity)

    nt = Threads.maxthreadid()

    tmpD = [Vector{Float64}(undef, K) for _ in 1:nt]
    tmpP = [Vector{Float64}(undef, K) for _ in 1:nt]

    Threads.@threads for i in 1:n
        tid = threadid()

        Di = tmpD[tid]
        Pi = tmpP[tid]

        @inbounds for k in 1:K
            Di[k] = d2[i, k]
        end

        mD = minimum(Di)
        @inbounds for k in 1:K
            Di[k] -= mD
        end

        β    = 1.0
        βmin = 0.0
        βmax = Inf

        H  = _Hbeta_knn!(Pi, Di, β)
        Hd = H - Ht

        it = 0
        while abs(Hd) > tol && it < max_iter
            if Hd > 0
                βmin = β
                β = isfinite(βmax) ? 0.5 * (β + βmax) : 2β
            else
                βmax = β
                β = 0.5 * (β + βmin)
            end

            H  = _Hbeta_knn!(Pi, Di, β)
            Hd = H - Ht

            it += 1
        end

        @inbounds for k in 1:K
            pdir[i, k] = Pi[k] / n
        end
    end

    return pdir
end

@inline function _edgekey_u64(i::Int, j::Int)::UInt64
    a = UInt64(ifelse(i < j, i, j))
    b = UInt64(ifelse(i < j, j, i))
    return (a << 32) | b
end

function symmetrize_edges(nbrs::AbstractMatrix{Int}, pdir::AbstractMatrix{Float64})
    n, K = size(nbrs)
    m = n * K

    keys = Vector{UInt64}(undef, m)
    vals = Vector{Float64}(undef, m)

    c = 0
    @inbounds for i in 1:n, k in 1:K
        c += 1
        j = nbrs[i, k]

        keys[c] = _edgekey_u64(i, j)
        vals[c] = pdir[i, k]
    end

    perm = sortperm(keys)
    keys = keys[perm]
    vals = vals[perm]

    ei = Int[]
    ej = Int[]
    pv = Float64[]

    sizehint!(ei, c ÷ 2)
    sizehint!(ej, c ÷ 2)
    sizehint!(pv, c ÷ 2)

    @inbounds begin
        key0 = keys[1]
        s = vals[1]

        for t in 2:c
            kt = keys[t]
            if kt == key0
                s += vals[t]
            else
                push!(ei, Int(key0 >> 32))
                push!(ej, Int(key0 & 0xffffffff))
                push!(pv, s)

                key0 = kt
                s = vals[t]
            end
        end

        push!(ei, Int(key0 >> 32))
        push!(ej, Int(key0 & 0xffffffff))
        push!(pv, s)
    end

    return ei, ej, pv
end

# FIt-SNE binary interface: build sparse affinity matrix P

function fitsne_build_sparse_P(
    X::AbstractMatrix{<:Real};
    perplexity::Float64 = 30.0,
    theta::Float64 = 0.5,
    knn_algo::Symbol = :annoy,
    nbody_algo::Symbol = :bh,
    n_trees::Int = 50,
    search_k::Int = -1,
    nthreads::Int = 0,
    fitsne_bin::String,
    log_mode::Symbol = :rewrite,
    log_context::NamedTuple = (;),
)
    fitsne_bin_abs = abspath(fitsne_bin)
    (isempty(fitsne_bin_abs) || !isfile(fitsne_bin_abs)) &&
        error("fitsne_bin not found: $fitsne_bin_abs")

    knn_algo_i =
        knn_algo === :annoy ? 1 :
        knn_algo === :vp    ? 2 :
        error("knn_algo must be :vp or :annoy")

    nbody_algo_i =
        nbody_algo === :bh  ? 1 :
        nbody_algo === :fft ? 2 :
        error("nbody_algo must be :bh or :fft")

    if search_k < 0
        search_k = Int(3 * perplexity * n_trees)
    end

    Xf = Float64.(X)
    n, d = size(Xf)

    tmpdir  = mktempdir()
    infile  = joinpath(tmpdir, "data.dat")
    outfile = joinpath(tmpdir, "result.dat")

    open(infile, "w") do io
        write(io, Int32(n))
        write(io, Int32(d))
        write(io, Float64(theta))
        write(io, Float64(perplexity))

        write(io, Int32(2))
        write(io, Int32(0))
        write(io, Int32(0))
        write(io, Int32(0))

        write(io, Float64(0.5))
        write(io, Float64(0.8))
        write(io, Float64(200.0))
        write(io, Float64(-1.0))

        write(io, Int32(-1))
        write(io, Float64(-1.0))
        write(io, Int32(nbody_algo_i))
        write(io, Int32(knn_algo_i))

        write(io, Float64(12.0))
        write(io, Int32(0))
        write(io, Int32(n_trees))
        write(io, Int32(search_k))

        write(io, Int32(-1))
        write(io, Float64(-1.0))
        write(io, Int32(3))
        write(io, Float64(1.0))
        write(io, Int32(50))

        @inbounds for i in 1:n, j in 1:d
            write(io, Xf[i, j])
        end

        write(io, Int32(-1))
        write(io, Float64(1.0))
        write(io, Int32(2))
    end

    _ctx_str(ctx::NamedTuple) =
        isempty(ctx) ? "" : " | ctx=$(ctx)"

    function _parse_fast_tsne_nthreads(outstr)
        for line in split(outstr, '\n')
            if occursin("fast_tsne nthreads:", line)
                m = match(r"fast_tsne nthreads:\s*(\d+)", line)
                return m === nothing ? nothing : parse(Int, m.captures[1])
            end
        end
        return nothing
    end

    function _rewrite_and_print(outstr)
        act_nt = _parse_fast_tsne_nthreads(outstr)

        println(
            "fast_tsne(P only): knn_algo=$(knn_algo), " *
            "nbody_algo=$(nbody_algo), " *
            "nthreads=$(act_nt === nothing ? "unknown" : string(act_nt))" *
            _ctx_str(log_context),
        )

        skip_params = false
        for line in split(outstr, '\n')
            if startswith(line, "Read the following parameters:")
                skip_params = true
                continue
            end

            if skip_params
                if isempty(line) || startswith(line, '\t')
                    continue
                else
                    skip_params = false
                end
            end

            occursin("Will use momentum during exaggeration phase", line) && continue
            (occursin("Learning embedding", line) || occursin("Randomly initializing", line)) && continue

            println(line)
        end
    end

    cd(tmpdir) do
        cmd = `$fitsne_bin_abs 0.1.0 data.dat result.dat $nthreads`

        if log_mode == :silent
            run(pipeline(cmd, stdout = devnull, stderr = devnull))
        else
            io = IOBuffer()
            run(pipeline(cmd, stdout = io, stderr = io))

            outstr = String(take!(io))

            if log_mode == :passthrough
                print(outstr)
            elseif log_mode == :summary
                println("fast_tsne summary")
            else
                _rewrite_and_print(outstr)
            end
        end
    end

    prow_path = joinpath(tmpdir, "P_row.dat")
    pcol_path = joinpath(tmpdir, "P_col.dat")
    pval_path = joinpath(tmpdir, "P_val.dat")

    isfile(prow_path) || error("P_row.dat not found")
    isfile(pcol_path) || error("P_col.dat not found")
    isfile(pval_path) || error("P_val.dat not found")

    rowptr = open(prow_path, "r") do io
        read!(io, Vector{UInt32}(undef, n + 1))
    end

    nnz = Int(rowptr[end])

    colidx = open(pcol_path, "r") do io
        read!(io, Vector{UInt32}(undef, nnz))
    end

    val = open(pval_path, "r") do io
        read!(io, Vector{Float64}(undef, nnz))
    end

    rm(tmpdir; recursive = true, force = true)

    return rowptr, colidx, val
end

@inline function csr_to_undirected_edges(rowptr, colidx, val)
    n = length(rowptr) - 1
    cnt = 0

    @inbounds for i in 1:n, t in Int(rowptr[i]) + 1:Int(rowptr[i + 1])
        cnt += (i < Int(colidx[t]) + 1)
    end

    ei = Vector{Int}(undef, cnt)
    ej = Vector{Int}(undef, cnt)
    pv = Vector{Float64}(undef, cnt)

    p = 1
    @inbounds for i in 1:n
        for t in Int(rowptr[i]) + 1:Int(rowptr[i + 1])
            j = Int(colidx[t]) + 1
            if i < j
                ei[p] = i
                ej[p] = j
                pv[p] = val[t]
                p += 1
            end
        end
    end

    return ei, ej, pv
end

function csr_row_topk_sym_edges(rowptr, colidx, val, K)
    n = length(rowptr) - 1
    K > 0 || error("K>0")

    mmax = n * K

    keys = Vector{UInt64}(undef, mmax)
    vals = Vector{Float64}(undef, mmax)

    nt = Threads.nthreads()
    counts = zeros(Int, nt)

    bestj_tls = [Vector{Int}(undef, K) for _ in 1:nt]
    bestv_tls = [Vector{Float64}(undef, K) for _ in 1:nt]

    Threads.@threads :static for tid in 1:nt
        bestj = bestj_tls[tid]
        bestv = bestv_tls[tid]

        i0 = fld((tid - 1) * n, nt) + 1
        i1 = fld(tid * n, nt)

        local_count = 0

        @inbounds for i in i0:i1
            a = Int(rowptr[i]) + 1
            b = Int(rowptr[i + 1])

            deg = b - a + 1
            deg <= 0 && continue

            kk = min(K, deg)

            for u in 1:kk
                bestj[u] = 0
                bestv[u] = -Inf
            end

            minpos = 1
            minval = -Inf

            for t in a:b
                j = Int(colidx[t]) + 1
                j == i && continue

                v = val[t]

                if bestj[minpos] == 0
                    bestj[minpos] = j
                    bestv[minpos] = v
                elseif v > minval
                    bestj[minpos] = j
                    bestv[minpos] = v
                else
                    continue
                end

                minpos = 1
                minval = bestv[1]

                for u in 2:kk
                    if bestj[u] == 0
                        minpos = u
                        minval = -Inf
                        break
                    end

                    vu = bestv[u]
                    if vu < minval
                        minval = vu
                        minpos = u
                    end
                end
            end

            for u in 1:kk
                local_count += (bestj[u] != 0)
            end
        end

        counts[tid] = local_count
    end

    offsets = Vector{Int}(undef, nt + 1)
    offsets[1] = 1

    @inbounds for tid in 1:nt
        offsets[tid + 1] = offsets[tid] + counts[tid]
    end

    total = offsets[end] - 1

    Threads.@threads :static for tid in 1:nt
        bestj = bestj_tls[tid]
        bestv = bestv_tls[tid]

        i0 = fld((tid - 1) * n, nt) + 1
        i1 = fld(tid * n, nt)

        p = offsets[tid]

        @inbounds for i in i0:i1
            a = Int(rowptr[i]) + 1
            b = Int(rowptr[i + 1])

            deg = b - a + 1
            deg <= 0 && continue

            kk = min(K, deg)

            for u in 1:kk
                bestj[u] = 0
                bestv[u] = -Inf
            end

            minpos = 1
            minval = -Inf

            for t in a:b
                j = Int(colidx[t]) + 1
                j == i && continue

                v = val[t]

                if bestj[minpos] == 0
                    bestj[minpos] = j
                    bestv[minpos] = v
                elseif v > minval
                    bestj[minpos] = j
                    bestv[minpos] = v
                else
                    continue
                end

                minpos = 1
                minval = bestv[1]

                for u in 2:kk
                    if bestj[u] == 0
                        minpos = u
                        minval = -Inf
                        break
                    end

                    vu = bestv[u]
                    if vu < minval
                        minval = vu
                        minpos = u
                    end
                end
            end

            for u in 1:kk
                j = bestj[u]
                if j != 0
                    keys[p] = _edgekey_u64(i, j)
                    vals[p] = bestv[u]
                    p += 1
                end
            end
        end
    end

    resize!(keys, total)
    resize!(vals, total)

    perm = sortperm(keys)
    keys_s = keys[perm]
    vals_s = vals[perm]

    nunique = 1
    @inbounds for t in 2:total
        nunique += (keys_s[t] != keys_s[t - 1])
    end

    ei = Vector{Int}(undef, nunique)
    ej = Vector{Int}(undef, nunique)
    pv = Vector{Float64}(undef, nunique)

    @inbounds begin
        out = 1
        key0 = keys_s[1]
        s = vals_s[1]

        for t in 2:total
            kt = keys_s[t]
            if kt == key0
                s += vals_s[t]
            else
                ei[out] = Int(key0 >> 32)
                ej[out] = Int(key0 & 0xffffffff)
                pv[out] = 0.5 * s

                out += 1
                key0 = kt
                s = vals_s[t]
            end
        end

        ei[out] = Int(key0 >> 32)
        ej[out] = Int(key0 & 0xffffffff)
        pv[out] = 0.5 * s
    end

    return ei, ej, pv
end

# Sparse Hessian structure

@inline function blk_coeffs(dx1, dx2, w, p, Z, s)
    a_out = (8.0 * w * w / (s * s)) * (w / Z)
    a_I   = 2.0 * w / s * 2.0 * p

    return a_out * dx1 * dx1 + a_I,
           a_out * dx1 * dx2,
           a_out * dx2 * dx2 + a_I
end

mutable struct WS
    n::Int
    ei::Vector{Int}
    ej::Vector{Int}
    p::Vector{Float64}

    dx1::Vector{Float64}
    dx2::Vector{Float64}
    w::Vector{Float64}

    d11::Vector{Float64}
    d12::Vector{Float64}
    d22::Vector{Float64}

    o11::Vector{Float64}
    o12::Vector{Float64}
    o22::Vector{Float64}

    ptr::Vector{Int}
    nbr::Vector{Int}
    eidx::Vector{Int}
    pw::Vector{Float64}
end

function WS(n, ei, ej, p)
    ne = length(ei)

    ws = WS(
        n,
        ei,
        ej,
        p,

        zeros(ne),
        zeros(ne),
        zeros(ne),

        zeros(n),
        zeros(n),
        zeros(n),

        zeros(ne),
        zeros(ne),
        zeros(ne),

        Int[],
        Int[],
        Int[],
        Float64[],
    )

    build_adj!(ws)

    return ws
end

function build_adj!(ws)
    n  = ws.n
    ne = length(ws.ei)

    deg = zeros(Int, n)

    @inbounds for k in 1:ne
        deg[ws.ei[k]] += 1
        deg[ws.ej[k]] += 1
    end

    resize!(ws.ptr, n + 1)
    ws.ptr[1] = 1

    @inbounds for i in 1:n
        ws.ptr[i + 1] = ws.ptr[i] + deg[i]
    end

    m = ws.ptr[end] - 1

    resize!(ws.nbr, m)
    resize!(ws.eidx, m)
    resize!(ws.pw, m)

    cur = copy(ws.ptr[1:n])

    @inbounds for k in 1:ne
        i  = ws.ei[k]
        j  = ws.ej[k]
        pk = ws.p[k]

        pos = cur[i]
        ws.nbr[pos]  = j
        ws.eidx[pos] = k
        ws.pw[pos]   = pk
        cur[i] = pos + 1

        pos = cur[j]
        ws.nbr[pos]  = i
        ws.eidx[pos] = k
        ws.pw[pos]   = pk
        cur[j] = pos + 1
    end

    return nothing
end

function update_edges!(ws, Y, invs)
    ne = length(ws.ei)

    @inbounds for k in 1:ne
        i = ws.ei[k]
        j = ws.ej[k]

        dx1 = Y[i, 1] - Y[j, 1]
        dx2 = Y[i, 2] - Y[j, 2]

        d2 = dx1 * dx1 + dx2 * dx2

        ws.dx1[k] = dx1
        ws.dx2[k] = dx2
        ws.w[k]   = 1.0 / (1.0 + d2 * invs)
    end

    return nothing
end

function assemble_hess!(ws, Z, s, μ; floor_p::Float64 = 0.01)
    fill!(ws.d11, μ)
    fill!(ws.d12, 0.0)
    fill!(ws.d22, μ)

    ne = length(ws.ei)

    @inbounds for k in 1:ne
        i = ws.ei[k]
        j = ws.ej[k]

        a11, a12, a22 = blk_coeffs(ws.dx1[k], ws.dx2[k], ws.w[k], ws.p[k], Z, s)

        ws.o11[k] = -a11
        ws.o12[k] = -a12
        ws.o22[k] = -a22

        ws.d11[i] += a11
        ws.d12[i] += a12
        ws.d22[i] += a22

        ws.d11[j] += a11
        ws.d12[j] += a12
        ws.d22[j] += a22
    end

    return nothing
end

struct HopFast
    n::Int
    d11::Vector{Float64}
    d12::Vector{Float64}
    d22::Vector{Float64}

    ptr::Vector{Int}
    nbr::Vector{Int}

    a11::Vector{Float64}
    a12::Vector{Float64}
    a22::Vector{Float64}
end

Base.size(H::HopFast) = (2H.n, 2H.n)

function HopFast(ws)
    n = ws.n
    m = ws.ptr[end] - 1

    ptr = copy(ws.ptr)
    nbr = Vector{Int}(undef, m)

    a11 = Vector{Float64}(undef, m)
    a12 = Vector{Float64}(undef, m)
    a22 = Vector{Float64}(undef, m)

    cur = copy(ptr[1:n])

    @inbounds for k in eachindex(ws.ei)
        i = ws.ei[k]
        j = ws.ej[k]

        v11 = ws.o11[k]
        v12 = ws.o12[k]
        v22 = ws.o22[k]

        p = cur[i]
        nbr[p] = j
        a11[p] = v11
        a12[p] = v12
        a22[p] = v22
        cur[i] = p + 1

        p = cur[j]
        nbr[p] = i
        a11[p] = v11
        a12[p] = v12
        a22[p] = v22
        cur[j] = p + 1
    end

    return HopFast(n, ws.d11, ws.d12, ws.d22, ptr, nbr, a11, a12, a22)
end

function refresh_hopfast!(H, ws)
    cur = copy(H.ptr[1:ws.n])

    @inbounds for k in eachindex(ws.ei)
        i = ws.ei[k]
        j = ws.ej[k]

        v11 = ws.o11[k]
        v12 = ws.o12[k]
        v22 = ws.o22[k]

        p = cur[i]
        H.a11[p] = v11
        H.a12[p] = v12
        H.a22[p] = v22
        cur[i] = p + 1

        p = cur[j]
        H.a11[p] = v11
        H.a12[p] = v12
        H.a22[p] = v22
        cur[j] = p + 1
    end

    return nothing
end

function LinearAlgebra.mul!(y::Vector{Float64}, H::HopFast, x::Vector{Float64})
    n   = H.n
    d11 = H.d11
    d12 = H.d12
    d22 = H.d22

    ptr = H.ptr
    nbr = H.nbr

    a11 = H.a11
    a12 = H.a12
    a22 = H.a22

    Threads.@threads for i in 1:n
        @inbounds begin
            bi = 2i - 1

            x1 = x[bi]
            x2 = x[bi + 1]

            yi1 = d11[i] * x1 + d12[i] * x2
            yi2 = d12[i] * x1 + d22[i] * x2

            for p in ptr[i]:ptr[i + 1] - 1
                j = nbr[p]
                bj = 2j - 1

                xj1 = x[bj]
                xj2 = x[bj + 1]

                yi1 += a11[p] * xj1 + a12[p] * xj2
                yi2 += a12[p] * xj1 + a22[p] * xj2
            end

            y[bi]     = yi1
            y[bi + 1] = yi2
        end
    end

    return y
end

struct BJ
    inv11::Vector{Float64}
    inv12::Vector{Float64}
    inv22::Vector{Float64}
end

function LinearAlgebra.ldiv!(z, P::BJ, r)
    n = length(P.inv11)

    @inbounds for i in 1:n
        r1 = r[2i - 1]
        r2 = r[2i]

        z[2i - 1] = P.inv11[i] * r1 + P.inv12[i] * r2
        z[2i]     = P.inv12[i] * r1 + P.inv22[i] * r2
    end

    return z
end

function update_bj!(Pbj, ws)
    n = ws.n

    @inbounds for i in 1:n
        a11 = ws.d11[i]
        a12 = ws.d12[i]
        a22 = ws.d22[i]

        det = a11 * a22 - a12 * a12
        det = det == 0.0 ? eps(Float64) : det

        invdet = 1.0 / det

        Pbj.inv11[i] = a22 * invdet
        Pbj.inv12[i] = -a12 * invdet
        Pbj.inv22[i] = a11 * invdet
    end

    return nothing
end

# Repulsive force methods: exact O(n²) and Barnes-Hut approximation

function repulsive_exact!(G, Y, s)
    n = size(Y, 1)

    fill!(G, 0.0)

    invs = 1.0 / s
    Z = 0.0

    @inbounds for j in 2:n
        yj1 = Y[j, 1]
        yj2 = Y[j, 2]

        Gj1 = 0.0
        Gj2 = 0.0

        for i in 1:j-1
            dx1 = Y[i, 1] - yj1
            dx2 = Y[i, 2] - yj2

            d2 = dx1 * dx1 + dx2 * dx2

            w  = 1.0 / (1.0 + d2 * invs)
            w2 = w * w

            Z += 2.0 * w

            fx1 = w2 * dx1
            fx2 = w2 * dx2

            G[i, 1] += fx1
            G[i, 2] += fx2

            Gj1 -= fx1
            Gj2 -= fx2
        end

        G[j, 1] += Gj1
        G[j, 2] += Gj2
    end

    return max(Z, eps(Float64))
end

mutable struct BHCache2D
    maxnodes::Int
    nnodes::Int

    xmin::Vector{Float64}
    xmax::Vector{Float64}
    ymin::Vector{Float64}
    ymax::Vector{Float64}

    mass::Vector{Int}
    com1::Vector{Float64}
    com2::Vector{Float64}

    c1::Vector{Int}
    c2::Vector{Int}
    c3::Vector{Int}
    c4::Vector{Int}
    pt::Vector{Int}

    stack::Vector{Vector{Int}}
    ztls::Vector{Float64}
end

function BHCache2D(n)
    maxnodes = max(4n, 16)
    nt = Threads.maxthreadid()

    return BHCache2D(
        maxnodes,
        0,

        zeros(maxnodes),
        zeros(maxnodes),
        zeros(maxnodes),
        zeros(maxnodes),

        zeros(Int, maxnodes),
        zeros(maxnodes),
        zeros(maxnodes),

        zeros(Int, maxnodes),
        zeros(Int, maxnodes),
        zeros(Int, maxnodes),
        zeros(Int, maxnodes),
        zeros(Int, maxnodes),

        [Vector{Int}(undef, maxnodes) for _ in 1:nt],
        zeros(nt),
    )
end

@inline function _newnode!(bh, xmin, xmax, ymin, ymax)
    bh.nnodes += 1
    idx = bh.nnodes

    bh.xmin[idx] = xmin
    bh.xmax[idx] = xmax
    bh.ymin[idx] = ymin
    bh.ymax[idx] = ymax

    bh.mass[idx] = 0
    bh.com1[idx] = 0.0
    bh.com2[idx] = 0.0

    bh.c1[idx] = 0
    bh.c2[idx] = 0
    bh.c3[idx] = 0
    bh.c4[idx] = 0
    bh.pt[idx] = 0

    return idx
end

@inline function _child_quadrant(x, y, mx, my)
    y >= my ? (x < mx ? 1 : 2) : (x < mx ? 3 : 4)
end

@inline function _ensure_child!(bh, node, q)
    xmin = bh.xmin[node]
    xmax = bh.xmax[node]
    ymin = bh.ymin[node]
    ymax = bh.ymax[node]

    mx = 0.5 * (xmin + xmax)
    my = 0.5 * (ymin + ymax)

    if q == 1
        c = bh.c1[node]
        if c == 0
            c = _newnode!(bh, xmin, mx, my, ymax)
            bh.c1[node] = c
        end
        return c
    elseif q == 2
        c = bh.c2[node]
        if c == 0
            c = _newnode!(bh, mx, xmax, my, ymax)
            bh.c2[node] = c
        end
        return c
    elseif q == 3
        c = bh.c3[node]
        if c == 0
            c = _newnode!(bh, xmin, mx, ymin, my)
            bh.c3[node] = c
        end
        return c
    else
        c = bh.c4[node]
        if c == 0
            c = _newnode!(bh, mx, xmax, ymin, my)
            bh.c4[node] = c
        end
        return c
    end
end

function _insert!(bh, node, Y, pidx)
    x = Y[pidx, 1]
    y = Y[pidx, 2]

    if bh.pt[node] == 0 && bh.c1[node] == 0 && bh.mass[node] == 0
        bh.pt[node]   = pidx
        bh.mass[node] = 1
        bh.com1[node] = x
        bh.com2[node] = y
        return nothing
    end

    if bh.c1[node] == 0 && bh.pt[node] != 0
        oldp = bh.pt[node]
        bh.pt[node] = 0

        mx = 0.5 * (bh.xmin[node] + bh.xmax[node])
        my = 0.5 * (bh.ymin[node] + bh.ymax[node])

        qold = _child_quadrant(Y[oldp, 1], Y[oldp, 2], mx, my)
        cold = _ensure_child!(bh, node, qold)

        _insert!(bh, cold, Y, oldp)
    end

    mx = 0.5 * (bh.xmin[node] + bh.xmax[node])
    my = 0.5 * (bh.ymin[node] + bh.ymax[node])

    q = _child_quadrant(x, y, mx, my)
    c = _ensure_child!(bh, node, q)

    _insert!(bh, c, Y, pidx)

    m = bh.mass[node]
    bh.mass[node] = m + 1

    bh.com1[node] = (bh.com1[node] * m + x) / (m + 1)
    bh.com2[node] = (bh.com2[node] * m + y) / (m + 1)

    return nothing
end

function build_tree!(bh, Y)
    n = size(Y, 1)
    bh.nnodes = 0

    xmin = minimum(@view Y[:, 1])
    xmax = maximum(@view Y[:, 1])

    ymin = minimum(@view Y[:, 2])
    ymax = maximum(@view Y[:, 2])

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    half = max(xmax - xmin, ymax - ymin) * 0.5 + 1e-6

    root = _newnode!(bh, cx - half, cx + half, cy - half, cy + half)

    @inbounds for i in 1:n
        _insert!(bh, root, Y, i)
    end

    return root
end

function repulsive_bh!(bh, G, Y, s; theta = 0.5)
    n = size(Y, 1)

    invs = 1.0 / s

    fill!(G, 0.0)
    fill!(bh.ztls, 0.0)

    root = build_tree!(bh, Y)

    @threads for i in 1:n
        tid = threadid()

        stack = bh.stack[tid]
        top = 1
        stack[1] = root

        yi1 = Y[i, 1]
        yi2 = Y[i, 2]

        Gi1 = 0.0
        Gi2 = 0.0

        Zi = 0.0

        @inbounds while top > 0
            node = stack[top]
            top -= 1

            m = bh.mass[node]
            m == 0 && continue

            dx = yi1 - bh.com1[node]
            dy = yi2 - bh.com2[node]

            dist2 = dx * dx + dy * dy
            width = bh.xmax[node] - bh.xmin[node]

            if bh.c1[node] == 0 && bh.c2[node] == 0 && bh.c3[node] == 0 && bh.c4[node] == 0
                j = bh.pt[node]
                if j != 0 && j != i
                    dxj = yi1 - Y[j, 1]
                    dyj = yi2 - Y[j, 2]

                    d2 = dxj * dxj + dyj * dyj

                    w  = 1.0 / (1.0 + d2 * invs)
                    w2 = w * w

                    Zi  += w
                    Gi1 += w2 * dxj
                    Gi2 += w2 * dyj
                end
                continue
            end

            if dist2 > 0.0 && (width / sqrt(dist2)) < theta
                w  = 1.0 / (1.0 + dist2 * invs)
                w2 = w * w

                Zi  += m * w
                Gi1 += m * w2 * dx
                Gi2 += m * w2 * dy
            else
                cn = bh.c1[node]
                cn != 0 && (top += 1; stack[top] = cn)

                cn = bh.c2[node]
                cn != 0 && (top += 1; stack[top] = cn)

                cn = bh.c3[node]
                cn != 0 && (top += 1; stack[top] = cn)

                cn = bh.c4[node]
                cn != 0 && (top += 1; stack[top] = cn)
            end
        end

        G[i, 1] = Gi1
        G[i, 2] = Gi2

        bh.ztls[tid] += Zi
    end

    return max(sum(bh.ztls), eps(Float64))
end

# Gradient computation

@inline function attractive_from_adj!(grad, ws_attr, Y, invs)
    n   = ws_attr.n
    ptr = ws_attr.ptr
    nbr = ws_attr.nbr
    eidx = ws_attr.eidx
    pv  = ws_attr.p

    Y1 = @view Y[:, 1]
    Y2 = @view Y[:, 2]

    G1 = @view grad[:, 1]
    G2 = @view grad[:, 2]

    c0 = 4.0 * invs

    Threads.@threads :static for i in 1:n
        yi1 = Y1[i]
        yi2 = Y2[i]

        gi1 = 0.0
        gi2 = 0.0

        @inbounds for p in ptr[i]:ptr[i + 1] - 1
            j = nbr[p]
            pij = pv[eidx[p]]

            dx1 = yi1 - Y1[j]
            dx2 = yi2 - Y2[j]

            d2 = dx1 * dx1 + dx2 * dx2

            w = 1.0 / (1.0 + d2 * invs)
            c = c0 * pij * w

            gi1 += c * dx1
            gi2 += c * dx2
        end

        G1[i] += gi1
        G2[i] += gi2
    end

    return nothing
end

function grad_sparse_rep!(
    bh,
    fftcache,
    grad,
    G,
    ws_attr,
    Y,
    s;
    repulsive_method = :exact,
    theta = 0.5,
)
    n = size(Y, 1)

    invs = 1.0 / s
    fill!(grad, 0.0)

    @ptimeit "julia_fft_repulsive_full!" begin
        Z = if repulsive_method === :exact
            repulsive_exact!(G, Y, s)
        elseif repulsive_method === :bh
            bh === nothing && error(":bh requires BHCache2D")
            repulsive_bh!(bh, G, Y, s; theta = theta)
        elseif repulsive_method === :fft
            fftcache === nothing && error(":fft requires FftCache")
            julia_fft_repulsive_full!(fftcache, G, Y, s)
        else
            error("Unknown repulsive_method=$repulsive_method")
        end
    end

    @ptimeit "attractive_from_adj!" begin
        attractive_from_adj!(grad, ws_attr, Y, invs)
    end

    c_rep = -4.0 / (s * max(Z, eps(Float64)))

    @ptimeit "grad[i,1] += c_rep*G[i,1]" begin
        Threads.@threads :static for i in 1:n
            @inbounds begin
                grad[i, 1] += c_rep * G[i, 1]
                grad[i, 2] += c_rep * G[i, 2]
            end
        end
    end

    return Z
end

# Step-size estimation

mutable struct StepBuf
    gvec::Vector{Float64}
    Ytmp::Matrix{Float64}
    Gtmp::Matrix{Float64}

    acc_tls::Vector{Float64}
    neg_tls::Vector{Float64}
    q_tls::Vector{Float64}
end

StepBuf(n) = StepBuf(
    zeros(2n),
    zeros(n, 2),
    zeros(n, 2),
    zeros(Threads.maxthreadid()),
    zeros(Threads.maxthreadid()),
    zeros(Threads.maxthreadid()),
)

@inline function _q_att_sparse!(tls::Vector{Float64}, ws_attr, δ, s)
    ei = ws_attr.ei
    ej = ws_attr.ej
    pv = ws_attr.p
    wv = ws_attr.w

    ne = length(ei)
    nt = Threads.nthreads()

    fill!(tls, 0.0)

    cs = 4.0 / s

    Threads.@threads :static for tid in 1:nt
        acc = 0.0

        k0 = fld((tid - 1) * ne, nt) + 1
        k1 = fld(tid * ne, nt)

        @inbounds @simd for k in k0:k1
            pk = pv[k]
            if pk > 0.0
                i = ei[k]
                j = ej[k]

                dx = δ[2i - 1] - δ[2j - 1]
                dy = δ[2i]     - δ[2j]

                acc += (cs * pk * wv[k]) * (dx * dx + dy * dy)
            end
        end

        tls[tid] = acc
    end

    return sum(@view tls[1:nt])
end

@inline function _adaptive_eps_bbox(user_eps, Y, δ; frac_box = 1e-3, eps_min = 1e-12)
    xmin = minimum(@view Y[:, 1])
    xmax = maximum(@view Y[:, 1])

    ymin = minimum(@view Y[:, 2])
    ymax = maximum(@view Y[:, 2])

    wbox = max(max(xmax - xmin, ymax - ymin), 1e-6)

    maxd = 0.0
    @inbounds @simd for k in eachindex(δ)
        ak = abs(δ[k])
        maxd = ak > maxd ? ak : maxd
    end

    maxd = max(maxd, eps(Float64))

    eps_lim = frac_box * wbox / maxd

    return max(min(user_eps, eps_lim), eps_min)
end

@inline _repulsive_rank1_beta(s, Z) = 16.0 / (s * s * max(Z, eps(Float64))^2)
@inline _repulsive_aout_coef(s, Z)  = 8.0  / (s * s * max(Z, eps(Float64)))

@inline function _gv_dot(G, δ)
    n = size(G, 1)

    acc = 0.0
    @inbounds @simd for i in 1:n
        acc += G[i, 1] * δ[2i - 1] + G[i, 2] * δ[2i]
    end

    return acc
end

function repulsive_dTHd_exact_quadratic(Y, δ, s, Z, G)
    n = size(Y, 1)

    invs = 1.0 / s
    coef = _repulsive_aout_coef(s, Z)

    acc = 0.0

    @inbounds for j in 2:n
        yj1 = Y[j, 1]
        yj2 = Y[j, 2]

        dj1 = δ[2j - 1]
        dj2 = δ[2j]

        for i in 1:j-1
            dx1 = Y[i, 1] - yj1
            dx2 = Y[i, 2] - yj2

            d2 = dx1 * dx1 + dx2 * dx2

            w = 1.0 / (1.0 + d2 * invs)

            t1 = δ[2i - 1] - dj1
            t2 = δ[2i]     - dj2

            dt = dx1 * t1 + dx2 * t2

            acc += (coef * (w * w * w)) * (dt * dt)
        end
    end

    β  = _repulsive_rank1_beta(s, Z)
    gv = _gv_dot(G, δ)

    acc += -β * (gv * gv)

    return acc
end

function stepsize_rep_fdpos!(
    sb,
    bh,
    fftcache,
    Y,
    grad,
    G,
    ws_attr,
    δ,
    s,
    Z,
    μ;
    eps_fd = 1e-3,
    αmax = 10.0,
    repulsive_method = :exact,
    theta = 0.5,
    frac_box = 1e-3,
)
    n = size(Y, 1)

    pack2!(sb.gvec, grad)
    gTd = dot(sb.gvec, δ)

    q_att = _q_att_sparse!(sb.q_tls, ws_attr, δ, s)

    acc_tls = sb.acc_tls
    neg_tls = sb.neg_tls

    fill!(acc_tls, 0.0)
    fill!(neg_tls, 0.0)

    @ptimeit "q_mu=μ*dot(δ,δ)" begin
        q_mu = μ * dot(δ, δ)

        if repulsive_method === :exact
            q_rep = repulsive_dTHd_exact_quadratic(Y, δ, s, Z, G)
            denom = q_att + q_mu + q_rep

            α = (isfinite(denom) && denom > 0.0 && isfinite(gTd)) ?
                clamp(-gTd / denom, 0.0, αmax) :
                1.0

            return α, (
                eps   = 0.0,
                q_att = q_att,
                q_mu  = q_mu,
                q_rep = q_rep,
                denom = denom,
            )
        end

        eps_use = _adaptive_eps_bbox(
            Float64(eps_fd),
            Y,
            δ;
            frac_box = Float64(frac_box),
        )

        @inbounds for i in 1:n
            sb.Ytmp[i, 1] = Y[i, 1] + eps_use * δ[2i - 1]
            sb.Ytmp[i, 2] = Y[i, 2] + eps_use * δ[2i]
        end
    end

    @ptimeit "julia_fft_repulsive_fixedgrid" begin
        if repulsive_method === :fft
            julia_fft_repulsive_fixedgrid!(fftcache, sb.Gtmp, sb.Ytmp, s)
        elseif repulsive_method === :bh
            repulsive_bh!(bh, sb.Gtmp, sb.Ytmp, s; theta = theta)
        else
            error("Unknown repulsive_method=$repulsive_method")
        end
    end

    c_rep  = -4.0 / (s * max(Z, eps(Float64)))
    inv_eps = c_rep / eps_use

    @ptimeit "hv1=(sb.Gtmp[i,1]-G[i,1])" begin
        Threads.@threads :static for tid in 1:Threads.nthreads()
            local_acc = 0.0
            local_neg = 0.0

            istart = fld((tid - 1) * n, Threads.nthreads()) + 1
            iend   = fld(tid * n, Threads.nthreads())

            @inbounds @simd for i in istart:iend
                hv1 = (sb.Gtmp[i, 1] - G[i, 1]) * inv_eps
                hv2 = (sb.Gtmp[i, 2] - G[i, 2]) * inv_eps

                ci = δ[2i - 1] * hv1 + δ[2i] * hv2

                local_acc += ci
                local_neg += max(-ci, 0.0)
            end

            acc_tls[tid] = local_acc
            neg_tls[tid] = local_neg
        end
    end

    q_rep_fd   = sum(acc_tls)
    q_neg_diag = 0.0

    q_rep_pos = isfinite(q_rep_fd + q_neg_diag) ?
        max(q_rep_fd + q_neg_diag, 0.0) :
        0.0

    denom = q_att + q_mu + q_rep_pos

    α = (isfinite(denom) && denom > 0.0 && isfinite(gTd)) ?
        clamp(-gTd / denom, 0.0, αmax) :
        1.0

    return α, (
        eps      = eps_use,
        q_att    = q_att,
        q_mu     = q_mu,
        q_repFD  = q_rep_fd,
        q_negD   = q_neg_diag,
        q_repPos = q_rep_pos,
    )
end

# KL divergence

function _repulsive_Z_only!(bh, fftcache, Gtmp, Y, s, repulsive_method, theta)
    repulsive_method === :exact && return repulsive_exact!(Gtmp, Y, s)
    repulsive_method === :bh    && return repulsive_bh!(bh, Gtmp, Y, s; theta = theta)
    repulsive_method === :fft   && return julia_fft_repulsive_full!(fftcache, Gtmp, Y, s)

    error("Unknown repulsive_method=$repulsive_method")
end

function kl_sparse_edge(ws_attr, Y, invs, Z)
    ne = length(ws_attr.ei)

    acc = 0.0
    sumP_half = 0.0

    @inbounds for k in 1:ne
        i = ws_attr.ei[k]
        j = ws_attr.ej[k]

        pij = ws_attr.p[k]
        pij <= 0 && continue

        dx1 = Y[i, 1] - Y[j, 1]
        dx2 = Y[i, 2] - Y[j, 2]

        d2 = dx1 * dx1 + dx2 * dx2

        w = 1.0 / (1.0 + d2 * invs)

        sumP_half += pij
        acc += pij * log(pij / w)
    end

    sumP = max(2.0 * sumP_half, eps(Float64))
    sumQ = max(Z, eps(Float64))

    return (2.0 * acc) / sumP + log(sumQ / sumP)
end

# Preconditioned conjugate gradient solver

mutable struct PCGState
    r::Vector{Float64}
    z::Vector{Float64}
    p::Vector{Float64}
    Ap::Vector{Float64}
end

@inline function add_Q!(y, x)
    n = length(x) >>> 1

    mx = 0.0
    my = 0.0

    @inbounds for i in 1:n
        mx += x[2i - 1]
        my += x[2i]
    end

    mx /= n
    my /= n

    @inbounds for i in 1:n
        y[2i - 1] += mx
        y[2i]     += my
    end

    return y
end

function pcg!(
    x,
    A,
    b;
    Pl,
    state,
    reltol = 1e-3,
    maxiter = 100,
    initially_zero = true,
)
    r  = state.r
    z  = state.z
    p  = state.p
    Ap = state.Ap

    n = length(b)

    if initially_zero
        fill!(x, 0.0)
        @inbounds for i in 1:n
            r[i] = b[i]
        end
    else
        mul!(Ap, A, x)
        @inbounds for i in 1:n
            r[i] = b[i] - Ap[i]
        end
    end

    ldiv!(z, Pl, r)

    @inbounds for i in 1:n
        p[i] = z[i]
    end

    nb  = sqrt(max(sum(abs2, b), eps(Float64)))
    tol = reltol * nb

    rz = 0.0
    @inbounds @simd for i in 1:n
        rz += r[i] * z[i]
    end

    it = 0
    while it < maxiter
        it += 1

        project_out_translation!(p)

        mul!(Ap, A, p)
        add_Q!(Ap, p)

        project_out_translation!(Ap)

        pAp = 0.0
        @inbounds @simd for i in 1:n
            pAp += p[i] * Ap[i]
        end

        !(isfinite(pAp) && pAp > 0.0) && break

        α = rz / pAp

        @inbounds @simd for i in 1:n
            x[i] += α * p[i]
            r[i] -= α * Ap[i]
        end

        nr = sqrt(sum(abs2, r))
        nr <= tol && break

        ldiv!(z, Pl, r)

        rz_new = 0.0
        @inbounds @simd for i in 1:n
            rz_new += r[i] * z[i]
        end

        β = rz_new / rz
        rz = rz_new

        @inbounds @simd for i in 1:n
            p[i] = z[i] + β * p[i]
        end
    end

    return x
end

function project_out_translation!(b)
    n = length(b) ÷ 2

    mx = 0.0
    my = 0.0

    @inbounds for i in 1:n
        mx += b[2i - 1]
        my += b[2i]
    end

    mx /= n
    my /= n

    @inbounds for i in 1:n
        b[2i - 1] -= mx
        b[2i]     -= my
    end

    return b
end

# Default parameter helpers

default_K_attr(perp) = max(1, Int(round(3 * perp)))
default_Kcg(n; frac = 0.005, minK = 50) = max(minK, Int(ceil(frac * (n - 1))))

@inline function clip_delta_by_quantile_tail!(
    δ::Vector{Float64},
    work::Vector{Float64};
    q::Float64 = 0.95,
    multiplier::Float64 = 2.0,
    eps::Float64 = 1e-12,
)
    n = length(δ) >>> 1

    @inbounds for i in 1:n
        dx = δ[2i - 1]
        dy = δ[2i]
        work[i] = sqrt(dx * dx + dy * dy)
    end

    c = quantile(work, q)
    c = max(c, eps)
    c_clip = multiplier * c

    nclipped = 0
    @inbounds for i in 1:n
        r = work[i]
        if r > c_clip
            s = c_clip / (r + eps)
            δ[2i - 1] *= s
            δ[2i]     *= s
            nclipped += 1
        end
    end

    return δ, c, c_clip, nclipped
end

# Connected sparse graph utilities

module ConnectedSparseGraph

export csr_row_topk_connected_edges_fast, csr_row_topk_connected_edges_fast

mutable struct UnionFind
    parent::Vector{Int}
    rank::Vector{UInt8}
    ncomp::Int
end

UnionFind(n) = UnionFind(collect(1:n), zeros(UInt8, n), n)

@inline function find_root!(uf, x)
    p = uf.parent[x]
    if p != x
        uf.parent[x] = find_root!(uf, p)
    end
    return uf.parent[x]
end

@inline function union!(uf, a, b)
    ra = find_root!(uf, a)
    rb = find_root!(uf, b)

    ra == rb && return false

    if uf.rank[ra] < uf.rank[rb]
        uf.parent[ra] = rb
    elseif uf.rank[ra] > uf.rank[rb]
        uf.parent[rb] = ra
    else
        uf.parent[rb] = ra
        uf.rank[ra] += 0x01
    end

    uf.ncomp -= 1

    return true
end

@inline function edgekey_u64(i, j)
    a = UInt64(i < j ? i : j)
    b = UInt64(i < j ? j : i)
    return (a << 32) | b
end

@inline unpack_edgekey(k) = Int(k >> 32), Int(k & 0xffffffff)

function csr_row_topk_sym_edges_fast(rowptr, colidx, val, K)
    n = length(rowptr) - 1
    K > 0 || error("K>0")
    n >= 1 || return Int[], Int[], Float64[]

    mmax = n * K

    keys = Vector{UInt64}(undef, mmax)
    vals = Vector{Float64}(undef, mmax)

    bestj = Vector{Int}(undef, K)
    bestv = Vector{Float64}(undef, K)

    c = 0

    @inbounds for i in 1:n
        lo = Int(rowptr[i]) + 1
        hi = Int(rowptr[i + 1])

        deg = hi - lo + 1
        deg <= 0 && continue

        kk = min(K, deg)

        for t in 1:kk
            bestj[t] = 0
            bestv[t] = -Inf
        end

        minpos = 1
        minval = -Inf

        for p in lo:hi
            j = Int(colidx[p]) + 1
            j == i && continue

            w = Float64(val[p])

            if bestj[minpos] == 0
                bestj[minpos] = j
                bestv[minpos] = w
            elseif w > minval
                bestj[minpos] = j
                bestv[minpos] = w
            else
                continue
            end

            minpos = 1
            minval = bestv[1]

            for u in 2:kk
                if bestj[u] == 0
                    minpos = u
                    minval = -Inf
                    break
                end

                vu = bestv[u]
                if vu < minval
                    minval = vu
                    minpos = u
                end
            end
        end

        for t in 1:kk
            j = bestj[t]
            j == 0 && continue

            c += 1
            keys[c] = edgekey_u64(i, j)
            vals[c] = bestv[t]
        end
    end

    resize!(keys, c)
    resize!(vals, c)

    c == 0 && return Int[], Int[], Float64[]

    perm = sortperm(keys)
    keys = keys[perm]
    vals = vals[perm]

    nunique = 1
    @inbounds for t in 2:c
        nunique += (keys[t] != keys[t - 1])
    end

    ei = Vector{Int}(undef, nunique)
    ej = Vector{Int}(undef, nunique)
    ev = Vector{Float64}(undef, nunique)

    @inbounds begin
        out  = 1
        key0 = keys[1]
        best = vals[1]

        for t in 2:c
            kt = keys[t]
            vt = vals[t]

            if kt == key0
                best = ifelse(vt > best, vt, best)
            else
                ei[out], ej[out] = unpack_edgekey(key0)
                ev[out] = best

                out += 1
                key0 = kt
                best = vt
            end
        end

        ei[out], ej[out] = unpack_edgekey(key0)
        ev[out] = best
    end

    return ei, ej, ev
end

function csr_row_topk_connected_edges_fast(
    rowptr,
    colidx,
    val,
    K;
    max_rounds = typemax(Int),
    return_parts = true,
)
    n = length(rowptr) - 1

    eiK, ejK, pK = csr_row_topk_sym_edges_fast(rowptr, colidx, val, K)

    uf = UnionFind(n)
    @inbounds for k in eachindex(eiK)
        union!(uf, eiK[k], ejK[k])
    end

    if uf.ncomp == 1
        return return_parts ?
            (eiK, ejK, pK, (Int[], Int[], Float64[]), (eiK, ejK, pK), true, 1) :
            (eiK, ejK, pK)
    end

    eiB_all = Int[]
    ejB_all = Int[]
    pB_all  = Float64[]

    roots    = Vector{Int}(undef, n)
    root2cid = zeros(Int, n)

    best_u = Vector{Int}(undef, n)
    best_v = Vector{Int}(undef, n)
    best_w = Vector{Float64}(undef, n)

    for _ in 1:max_rounds
        uf.ncomp == 1 && break

        @inbounds for i in 1:n
            roots[i] = find_root!(uf, i)
        end

        fill!(root2cid, 0)

        ncomp_now = 0
        @inbounds for i in 1:n
            r = roots[i]
            if root2cid[r] == 0
                ncomp_now += 1
                root2cid[r] = ncomp_now
            end
        end

        ncomp_now <= 1 && break

        @inbounds for cid in 1:ncomp_now
            best_u[cid] = 0
            best_v[cid] = 0
            best_w[cid] = -Inf
        end

        @inbounds for i in 1:n
            ri = roots[i]
            ci = root2cid[ri]

            lo = Int(rowptr[i]) + 1
            hi = Int(rowptr[i + 1])

            for p in lo:hi
                j = Int(colidx[p]) + 1
                j == i && continue

                rj = roots[j]
                ri == rj && continue

                w = Float64(val[p])
                if w > best_w[ci]
                    best_u[ci] = i
                    best_v[ci] = j
                    best_w[ci] = w
                end
            end
        end

        @inbounds for cid in 1:ncomp_now
            i = best_u[cid]
            i == 0 && continue

            j = best_v[cid]
            w = best_w[cid]

            if union!(uf, i, j)
                push!(eiB_all, i)
                push!(ejB_all, j)
                push!(pB_all, w)
            end
        end
    end

    eiC = vcat(eiK, eiB_all)
    ejC = vcat(ejK, ejB_all)
    pC  = vcat(pK, pB_all)

    is_connected = (uf.ncomp == 1)
    ncomp_final  = uf.ncomp

    is_connected || error("Failed to connect graph; ncomp=$ncomp_final")

    return return_parts ?
        (eiC, ejC, pC, (eiB_all, ejB_all, pB_all), (eiK, ejK, pK), is_connected, ncomp_final) :
        (eiC, ejC, pC)
end

end # module ConnectedSparseGraph

# src/sne_kl.jl

"""
    sne_kl(X, Y; kwargs...) -> kl::Float64

Compute (t-)SNE KL divergence for given high-D data `X` and embedding `Y`
using the same preprocessing + sparse-P construction flow as `tsne_sn`.

`pca_init` is kept for API compatibility:
- if `pca_init=true` and `0 < reduce_dims < size(X,2)`, apply PCA reduction on X (same as tsne_sn)
- if `pca_init=false`, skip PCA reduction on X even if `reduce_dims>0`
"""
function sne_kl(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    reduce_dims::Int = 50,
    perplexity::Real = 50.0,
    pca_init::Bool = true,
    seed::Union{Nothing, Int} = nothing,
    s::Real = 1.0,
    repulsive_method::Symbol = :fft,   # :exact | :bh | :fft
    theta::Real = 0.5,
    use_fitsne_P::Bool = true,
    fitsne_bin::String = _default_fitsne_bin(),
    fitsne_knn_algo::Symbol = :annoy,
    fitsne_nthreads::Int = 0,
    fitsne_n_trees::Int = 50,
    fitsne_search_k::Int = -1,
    fft_nip::Int = 3,
    fft_intervals_per_integer::Real = 1.0,
    fft_min_num_intervals::Int = 50,
)
    seed === nothing || Random.seed!(seed)

    local function _pca_local(Xin::Matrix{Float64}, k::Int)
        n, d = size(Xin)
        d <= k && return Xin
        Yc = Xin .- mean(Xin, dims = 1)
        C  = Symmetric((Yc' * Yc) / max(n - 1, 1))
        Ce = eigen(C, (d - k + 1):d)
        return Yc * reverse(Ce.vectors, dims = 2)
    end

    sF   = Float64(s)
    invs = 1.0 / sF
    perp = Float64(perplexity)
    θ    = Float64(theta)

    nX = size(X, 1)
    nY = size(Y, 1)
    nX == nY || throw(DimensionMismatch("X has n=$nX rows, Y has n=$nY rows"))
    size(Y, 2) == 2 || throw(DimensionMismatch("Y must be n×2"))

    fitsne_nthreads = (fitsne_nthreads == 0) ? Threads.nthreads() : fitsne_nthreads

    # ---- Data Preparation (match tsne_sn, with pca_init gate) ----
    Xf = begin
        Xf0 = Float64.(X)
        Xstd = std(Xf0)
        Xstd > 0 || throw(ArgumentError("Zero std in X"))
        Xf0 .*= 1.0 / Xstd
        if pca_init && (0 < reduce_dims < size(Xf0, 2))
            Xf0 = _pca_local(Xf0, max(reduce_dims, 2))
        end
        Xf0
    end

    n = size(Xf, 1)

    # ---- Build sparse P (ws_attr) ----
    ws_attr = if use_fitsne_P
        rowptr, colidx, val = fitsne_build_sparse_P(
            Xf;
            perplexity = perp,
            theta = 0.5,
            knn_algo = fitsne_knn_algo,
            nbody_algo = (repulsive_method == :fft ? :fft : :bh),
            n_trees = fitsne_n_trees,
            search_k = fitsne_search_k,
            nthreads = fitsne_nthreads,
            fitsne_bin = fitsne_bin,
            log_mode = :silent,
            log_context = (;),
        )
        eiA, ejA, pA = csr_to_undirected_edges(rowptr, colidx, val)
        WS(n, eiA, ejA, pA)
    else
        Kattr = default_K_attr(perp)
        nbrs, d2 = knn_search_max(Xf, Kattr)
        pdir = Matrix{Float64}(undef, n, Kattr)
        perplexity_knn_parallel!(pdir, d2, perp)
        eiA, ejA, pA = symmetrize_edges(nbrs, pdir)
        WS(n, eiA, ejA, pA)
    end

    # ---- Repulsive cache ----
    bh = (repulsive_method == :bh) ? BHCache2D(n) : nothing
    fftcache = (repulsive_method == :fft) ? julia_fft_init(
        n;
        nip = fft_nip,
        intervals_per_integer = fft_intervals_per_integer,
        min_num_intervals = fft_min_num_intervals,
    ) : nothing

    # ---- KL ----
    sb = StepBuf(n)
    Yf = Float64.(Y)

    Z_kl = _repulsive_Z_only!(bh, fftcache, sb.Gtmp, Yf, sF, repulsive_method, θ)
    kl = kl_sparse_edge(ws_attr, Yf, invs, Z_kl)

    julia_fft_free!(fftcache)
    return Float64(kl)
end


