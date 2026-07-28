module SparseNewtonTSNE

using Random
using Statistics
using LinearAlgebra
using Printf
using FFTW
using TimerOutputs
using NearestNeighbors
using AppleAccelerate
using ..GraphBuilderRunner

export sparse_newton_tsne

# =============================================================================
# small helpers
# =============================================================================

const ENABLE_TIMING = false

macro _timeit(to, label, body)
    if ENABLE_TIMING
        return quote
            if $(esc(to)) === nothing
                $(esc(body))
            else
                @timeit $(esc(to)) $(esc(label)) $(esc(body))
            end
        end
    else
        return esc(body)
    end
end

@inline function _max_threadid()
    @static if isdefined(Base.Threads, :maxthreadid)
        Threads.maxthreadid()
    else
        Threads.nthreads()
    end
end

function _to_output_device(A, device::Symbol)
    if device === :cpu
        return A
    elseif device === :cuda
        isdefined(Main, :CUDA) || error("device=:cuda requires `using CUDA` in Main")
        return Main.CUDA.cu(A)
    elseif device === :metal
        isdefined(Main, :Metal) || error("device=:metal requires `using Metal` in Main")
        return Main.Metal.mtl(A)
    else
        error("unsupported device: $device")
    end
end

function center!(Y::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(Y, 1)
    mx = zero(T)
    my = zero(T)
    @inbounds for i in 1:n
        mx += Y[i, 1]
        my += Y[i, 2]
    end
    mx /= T(n)
    my /= T(n)
    @inbounds for i in 1:n
        Y[i, 1] -= mx
        Y[i, 2] -= my
    end
    return Y
end

function pca(X::Matrix{T}, k::Int) where {T<:AbstractFloat}
    n, d = size(X)
    d <= k && return X
    Xc = X .- mean(X, dims=1)
    C = Symmetric((Xc' * Xc) / T(max(n - 1, 1)))
    e = eigen(C, (d - k + 1):d)
    return Xc * reverse(e.vectors, dims=2)
end

function mat2vec!(v::AbstractVector{T}, M::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(M, 1)
    @inbounds for i in 1:n
        v[2i - 1] = M[i, 1]
        v[2i]     = M[i, 2]
    end
    return v
end

function step!(Y::AbstractMatrix{T}, a::T, d::AbstractVector{T}) where {T<:AbstractFloat}
    n = size(Y, 1)
    @inbounds for i in 1:n
        Y[i, 1] += a * d[2i - 1]
        Y[i, 2] += a * d[2i]
    end
    return Y
end

function remove_mean!(v::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(v) >>> 1
    sx = zero(T)
    sy = zero(T)
    @inbounds for i in 1:n
        sx += v[2i - 1]
        sy += v[2i]
    end
    sx /= T(n)
    sy /= T(n)
    @inbounds for i in 1:n
        v[2i - 1] -= sx
        v[2i]     -= sy
    end
    return v
end

@inline function copy_vec!(y::Vector{T}, x::Vector{T}) where {T<:AbstractFloat}
    @inbounds @simd for i in eachindex(x)
        y[i] = x[i]
    end
    return y
end

@inline function neg_copy_vec!(y::Vector{T}, x::Vector{T}) where {T<:AbstractFloat}
    @inbounds @simd for i in eachindex(x)
        y[i] = -x[i]
    end
    return y
end

@inline function dot_vec(x::Vector{T}, y::Vector{T}) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds @simd for i in eachindex(x)
        s += x[i] * y[i]
    end
    return s
end

function project_out_translation!(v::Vector{T}) where {T<:AbstractFloat}
    n = length(v) >>> 1
    mx = zero(T)
    my = zero(T)
    @inbounds for i in 1:n
        mx += v[2i - 1]
        my += v[2i]
    end
    mx /= T(n)
    my /= T(n)
    @inbounds for i in 1:n
        v[2i - 1] -= mx
        v[2i]     -= my
    end
    return v
end

@inline function update_p_vec!(p::Vector{T}, z::Vector{T}, β::T) where {T<:AbstractFloat}
    @inbounds @simd for i in eachindex(p)
        p[i] = z[i] + β * p[i]
    end
    return p
end

@inline function axpy_residual!(
    x::Vector{T},
    r::Vector{T},
    α::T,
    p::Vector{T},
    Ap::Vector{T},
) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds @simd for i in eachindex(x)
        xi = x[i] + α * p[i]
        ri = r[i] - α * Ap[i]
        x[i] = xi
        r[i] = ri
        s += ri * ri
    end
    return s
end

# =============================================================================
# clip workspace
# =============================================================================

mutable struct ClipWS{T<:AbstractFloat}
    norms::Vector{T}
    work::Vector{T}
end

ClipWS(::Type{T}, n::Int) where {T<:AbstractFloat} =
    ClipWS(Vector{T}(undef, n), Vector{T}(undef, n))

function _quantile_inplace!(ws::ClipWS{T}, q::T) where {T<:AbstractFloat}
    n = length(ws.norms)
    copyto!(ws.work, ws.norms)
    k = clamp(Int(ceil(q * T(n))), 1, n)
    partialsort!(ws.work, k)
    return ws.work[k]
end

function clip!(
    delta::Vector{T},
    n::Int,
    ws::ClipWS{T};
    q::T = T(0.99),
    mult::T = T(1.0),
    cap::T = T(Inf),
) where {T<:AbstractFloat}
    norms = ws.norms
    @inbounds for i in 1:n
        norms[i] = hypot(delta[2i - 1], delta[2i])
    end
    if n > 10
        thr = _quantile_inplace!(ws, q) * mult
        @inbounds for i in 1:n
            r = norms[i]
            if r > thr && r > zero(T)
                s = thr / r
                delta[2i - 1] *= s
                delta[2i] *= s
            end
        end
    end
    if isfinite(cap)
        mx = maximum(norms)
        if mx > cap && mx > zero(T)
            delta .*= cap / mx
        end
    end
    return delta
end

# =============================================================================
# t-SNE graph construction
# =============================================================================

function _perplexity_sigma(
    dists::AbstractVector{<:Real};
    k::Int,
    perplexity::Float64 = 30.0,
    tol::Float64 = 1e-5,
    maxiter::Int = 200,
)
    dc = Float64.(dists[1:k])
    target_H = log(perplexity)

    lo = 1e-20
    hi = 1e4
    beta = 1.0
    p = similar(dc)

    for _ in 1:maxiter
        beta = 0.5 * (lo + hi)

        @inbounds for t in 1:k
            p[t] = exp(-dc[t]^2 * beta)
        end
        sp = max(sum(p), 1e-300)
        inv_sp = 1.0 / sp

        H = 0.0
        @inbounds for t in 1:k
            pt = p[t] * inv_sp
            if pt > 1e-30
                H -= pt * log(pt)
            end
        end

        abs(H - target_H) < tol && break
        H > target_H ? (lo = beta) : (hi = beta)
    end

    return beta
end

function tsne_graph(
    X::Matrix{T},
    k::Int;
    perplexity::Real = 30.0,
    graph_backend::Symbol = :julia,
    graph_lib::Union{Nothing,AbstractString} = nothing,
    graph_nthreads::Integer = 0,
    knn_algo::Integer = 3,
) where {T<:AbstractFloat}
    graph_backend, knn_algo = _normalize_tsne_graph_backend(graph_backend, knn_algo)

    if graph_backend === :julia
        return _tsne_graph_julia(
            X,
            k,
            perplexity,
        )
    elseif graph_backend === :exe_hnsw
        return _tsne_graph_exe(
            X,
            k,
            perplexity;
            knn_algo = knn_algo,
            nthreads = graph_nthreads,
            lib = graph_lib,
        )
    else
        error("unsupported graph_backend: $graph_backend")
    end
end

function _normalize_tsne_graph_backend(
    graph_backend::Symbol,
    knn_algo::Integer,
)
    if graph_backend === :annoy
        return :exe_hnsw, 1
    elseif graph_backend === :hnsw
        return :exe_hnsw, 2
    elseif graph_backend === :vp
        return :exe_hnsw, 3
    elseif graph_backend === :cpp || graph_backend === :exe
        return :exe_hnsw, knn_algo
    else
        return graph_backend, knn_algo
    end
end

function _tsne_graph_julia(
    X::Matrix{T},
    k::Int,
    perplexity::Real,
) where {T<:AbstractFloat}
    n, d = size(X)
    n > 1 || error("need at least 2 points")
    k = max(1, min(k, n - 1))

    data = permutedims(X)
    tree = d <= 15 ? KDTree(data) : BallTree(data)

    nbrs  = Matrix{Int}(undef, n, k)
    dists = Matrix{T}(undef, n, k)

    Threads.@threads for i in 1:n
        idxs, d2s = knn(tree, view(data, :, i), k + 1, true)
        kk = 0
        @inbounds for t in 1:length(idxs)
            j = idxs[t]
            j == i && continue
            kk += 1
            nbrs[i, kk]  = j
            dists[i, kk] = sqrt(T(d2s[t]))
            kk == k && break
        end
    end

    pji = Matrix{T}(undef, n, k)
    Threads.@threads for i in 1:n
        beta = _perplexity_sigma(
            view(dists, i, :);
            k = k,
            perplexity = Float64(perplexity),
        )
        @inbounds begin
            s = zero(T)
            for t in 1:k
                v = exp(-dists[i, t]^2 * T(beta))
                pji[i, t] = v
                s += v
            end
            s = max(s, T(1e-300))
            invs = inv(s)
            for t in 1:k
                pji[i, t] *= invs
            end
        end
    end

    edgekey(i, j) = (UInt64(min(i, j)) << 32) | UInt64(max(i, j))

    m = n * k
    ks = Vector{UInt64}(undef, m)
    vs = Vector{T}(undef, m)
    c = 0
    @inbounds for i in 1:n, t in 1:k
        c += 1
        ks[c] = edgekey(i, nbrs[i, t])
        vs[c] = pji[i, t]
    end

    pm = sortperm(view(ks, 1:c))
    ks = ks[pm]
    vs = vs[pm]

    src = Int[]
    dst = Int[]
    wt  = T[]
    sizehint!(src, c >>> 1)
    sizehint!(dst, c >>> 1)
    sizehint!(wt,  c >>> 1)

    inv2n = one(T) / T(2n)
    ptr = 1
    while ptr <= c
        key = ks[ptr]
        acc = vs[ptr]
        q = ptr + 1
        while q <= c && ks[q] == key
            acc += vs[q]
            q += 1
        end
        push!(src, Int(key >> 32))
        push!(dst, Int(key & 0xffffffff))
        push!(wt, acc * inv2n)
        ptr = q
    end

    return src, dst, wt
end

function _tsne_graph_exe(
    X::Matrix{T},
    k::Int,
    perplexity::Real;
    nthreads::Integer = 0,
    knn_algo::Integer = 3,
    lib::Union{Nothing,AbstractString} = nothing,
) where {T<:AbstractFloat}
    n = size(X, 1)

    kw = (
        perplexity = perplexity,
        K = k,
        knn_algo = knn_algo,
        nthreads = nthreads,
    )

    if lib !== nothing
        kw = (; kw..., lib = lib)
    end

    g = GraphBuilderRunner.build_tsne_graph_hnsw_exe(
        X;
        kw...,
    )

    row_ptr = g.row_ptr
    col_ind = g.col_ind
    values  = g.values

    src = Int[]
    dst = Int[]
    wt  = T[]

    sizehint!(src, length(col_ind) >>> 1)
    sizehint!(dst, length(col_ind) >>> 1)
    sizehint!(wt, length(values) >>> 1)

    @inbounds for i in 1:n
        for p in row_ptr[i]:(row_ptr[i + 1] - 1)
            j = col_ind[p]

            if i < j
                push!(src, i)
                push!(dst, j)
                push!(wt, T(values[p]))
            end
        end
    end

    return src, dst, wt
end

# =============================================================================
# graph structures
# =============================================================================

struct Edges{T<:AbstractFloat}
    n::Int
    src::Vector{Int}
    dst::Vector{Int}
    wt::Vector{T}
    sq::Vector{T}
    prec::Vector{T}
    alpha_cache::Vector{T}
end

function Edges(n::Int, s::Vector{Int}, d::Vector{Int}, w::Vector{T}) where {T<:AbstractFloat}
    ne = length(s)
    return Edges{T}(
        n,
        s,
        d,
        copy(w),
        zeros(T, ne),
        zeros(T, n),
        zeros(T, ne),
    )
end

struct RowGraph{T<:AbstractFloat}
    row_ptr::Vector{Int}
    col::Vector{Int}
    eidx::Vector{Int}
    wt_adj::Vector{T}
    cdir::Vector{T}
end

function build_rowgraph(E::Edges{T}) where {T<:AbstractFloat}
    n  = E.n
    ne = length(E.src)

    deg = zeros(Int, n)
    @inbounds for k in 1:ne
        deg[E.src[k]] += 1
        deg[E.dst[k]] += 1
    end

    row_ptr = Vector{Int}(undef, n + 1)
    row_ptr[1] = 1
    @inbounds for i in 1:n
        row_ptr[i + 1] = row_ptr[i] + deg[i]
    end

    m = row_ptr[end] - 1
    col    = Vector{Int}(undef, m)
    eidx   = Vector{Int}(undef, m)
    wt_adj = Vector{T}(undef, m)
    cdir   = zeros(T, m)

    cur = copy(row_ptr[1:n])

    @inbounds for k in 1:ne
        i = E.src[k]
        j = E.dst[k]
        w = E.wt[k]

        p = cur[i]
        col[p] = j
        eidx[p] = k
        wt_adj[p] = w
        cur[i] = p + 1

        p = cur[j]
        col[p] = i
        eidx[p] = k
        wt_adj[p] = w
        cur[j] = p + 1
    end

    return RowGraph{T}(row_ptr, col, eidx, wt_adj, cdir)
end

@inline _edgekey_u64(i, j) =
    (UInt64(ifelse(i < j, i, j)) << 32) | UInt64(ifelse(i < j, j, i))


function build_cg_edges_topk(E::Edges{T}, Kcg::Int) where {T<:AbstractFloat}
    n  = E.n
    ne = length(E.src)
    Kcg > 0 || error("Kcg > 0")

    deg = zeros(Int, n)
    @inbounds for k in 1:ne
        deg[E.src[k]] += 1
        deg[E.dst[k]] += 1
    end

    maxdeg = maximum(deg)
    if Kcg >= maxdeg
        return copy(E.src), copy(E.dst), copy(E.wt)
    end

    ptr = Vector{Int}(undef, n + 1)
    ptr[1] = 1
    @inbounds for i in 1:n
        ptr[i + 1] = ptr[i] + deg[i]
    end

    m = ptr[end] - 1
    nbr  = Vector{Int}(undef, m)
    eidx = Vector{Int}(undef, m)
    wdir = Vector{T}(undef, m)
    cur  = copy(ptr[1:n])

    @inbounds for k in 1:ne
        i = E.src[k]
        j = E.dst[k]
        w = E.wt[k]

        p = cur[i]
        nbr[p] = j
        eidx[p] = k
        wdir[p] = w
        cur[i] = p + 1

        p = cur[j]
        nbr[p] = i
        eidx[p] = k
        wdir[p] = w
        cur[j] = p + 1
    end

    selected = falses(ne)

    tmp_e = Vector{Int}(undef, Kcg)
    tmp_w = Vector{T}(undef, Kcg)

    @inbounds for i in 1:n
        a = ptr[i]
        b = ptr[i + 1] - 1
        di = b - a + 1
        di <= 0 && continue

        kk = min(Kcg, di)

        for t in 1:kk
            tmp_e[t] = 0
            tmp_w[t] = -typemax(T)
        end

        minpos = 1
        minval = -typemax(T)

        for p in a:b
            w = wdir[p]

            if tmp_e[minpos] == 0
                tmp_e[minpos] = eidx[p]
                tmp_w[minpos] = w
            elseif w > minval
                tmp_e[minpos] = eidx[p]
                tmp_w[minpos] = w
            else
                continue
            end

            minpos = 1
            minval = tmp_w[1]
            for t in 2:kk
                if tmp_e[t] == 0
                    minpos = t
                    minval = -typemax(T)
                    break
                end
                if tmp_w[t] < minval
                    minval = tmp_w[t]
                    minpos = t
                end
            end
        end

        for t in 1:kk
            k = tmp_e[t]
            k != 0 && (selected[k] = true)
        end
    end

    cnt = count(selected)
    ei = Vector{Int}(undef, cnt)
    ej = Vector{Int}(undef, cnt)
    ew = Vector{T}(undef, cnt)

    q = 0
    @inbounds for k in 1:ne
        if selected[k]
            q += 1
            ei[q] = E.src[k]
            ej[q] = E.dst[k]
            ew[q] = E.wt[k]
        end
    end

    return ei, ej, ew
end

# =============================================================================
# attractive part
# =============================================================================

@inline tsne_kernel_q(s::T) where {T<:AbstractFloat} = inv(one(T) + s)
@inline function tsne_kernel_q2(s::T) where {T<:AbstractFloat}
    q = inv(one(T) + s)
    return q * q
end

function tsne_attractive_grad_rowwise!(
    grad::Matrix{T},
    RG::RowGraph{T},
    Y::Matrix{T},
) where {T<:AbstractFloat}

    n = size(Y, 1)
    nt = Threads.nthreads()

    row_ptr = RG.row_ptr
    col     = RG.col
    wt_adj  = RG.wt_adj
    cdir    = RG.cdir

    Y1 = @view Y[:, 1]
    Y2 = @view Y[:, 2]
    G1 = @view grad[:, 1]
    G2 = @view grad[:, 2]

    let n=n, nt=nt, row_ptr=row_ptr, col=col, wt_adj=wt_adj,
        cdir=cdir, Y1=Y1, Y2=Y2, G1=G1, G2=G2

        Threads.@threads for cid in 1:nt
            lo, hi = _chunkbounds(n, nt, cid)

            @inbounds for i in lo:hi
                yi0 = Y1[i]
                yi1 = Y2[i]

                gi0 = zero(T)
                gi1 = zero(T)

                for pp in row_ptr[i]:(row_ptr[i + 1] - 1)
                    j = col[pp]

                    dx = yi0 - Y1[j]
                    dy = yi1 - Y2[j]
                    d2 = dx * dx + dy * dy

                    q = inv(one(T) + d2)
                    c = T(4) * wt_adj[pp] * q

                    cdir[pp] = c
                    gi0 += c * dx
                    gi1 += c * dy
                end

                G1[i] = gi0
                G2[i] = gi1
            end
        end
    end

    return grad
end

function q_att_from_cdir(
    RG::RowGraph{T},
    delta::Vector{T},
) where {T<:AbstractFloat}

    n = length(RG.row_ptr) - 1
    nt = Threads.nthreads()

    row_ptr = RG.row_ptr
    col     = RG.col
    cdir    = RG.cdir

    tls = zeros(T, nt)

    let n=n, nt=nt, row_ptr=row_ptr, col=col, cdir=cdir,
        delta=delta, tls=tls

        Threads.@threads for cid in 1:nt
            lo, hi = _chunkbounds(n, nt, cid)

            local_acc = zero(T)

            @inbounds for i in lo:hi
                di0 = delta[2i - 1]
                di1 = delta[2i]

                for pp in row_ptr[i]:(row_ptr[i + 1] - 1)
                    j = col[pp]

                    dd0 = di0 - delta[2j - 1]
                    dd1 = di1 - delta[2j]

                    local_acc += cdir[pp] * (dd0 * dd0 + dd1 * dd1)
                end
            end

            tls[cid] = local_acc
        end
    end

    s = zero(T)
    @inbounds for cid in 1:nt
        s += tls[cid]
    end

    return T(0.5) * s
end

# =============================================================================
# exact repulsive
# =============================================================================

function tsne_repulsive_exact!(
    G::Matrix{T},
    Y::Matrix{T},
) where {T<:AbstractFloat}
    n = size(Y, 1)
    fill!(G, zero(T))

    nt = _max_threadid()
    Z_tls = zeros(T, nt)
    G_tls = [zeros(T, n, 2) for _ in 1:nt]

    Threads.@threads for j in 2:n
        tid = Threads.threadid()
        Gloc = G_tls[tid]
        Zloc = zero(T)
        @inbounds begin
            yj0 = Y[j, 1]
            yj1 = Y[j, 2]
            gj0 = zero(T)
            gj1 = zero(T)
            for i in 1:(j - 1)
                dx = Y[i, 1] - yj0
                dy = Y[i, 2] - yj1
                d2 = dx * dx + dy * dy
                q  = inv(one(T) + d2)
                q2 = q * q
                Zloc += T(2) * q

                gx = q2 * dx
                gy = q2 * dy
                Gloc[i, 1] += gx
                Gloc[i, 2] += gy
                gj0 -= gx
                gj1 -= gy
            end
            Gloc[j, 1] += gj0
            Gloc[j, 2] += gj1
        end
        Z_tls[tid] += Zloc
    end

    Z = zero(T)
    @inbounds for t in 1:nt
        Z += Z_tls[t]
    end
    @inbounds for t in 1:nt
        Gloc = G_tls[t]
        for i in 1:n
            G[i, 1] += Gloc[i, 1]
            G[i, 2] += Gloc[i, 2]
        end
    end

    return G, max(Z, T(1e-300))
end

function tsne_repulsive_dTHd_exact(
    Y::Matrix{T},
    delta::Vector{T},
    Z::T,
    Gnum::Matrix{T},
) where {T<:AbstractFloat}
    n    = size(Y, 1)
    Zsf  = max(Z, T(1e-300))
    coef = T(8) / Zsf

    acc = zero(T)
    @inbounds for j in 2:n
        yj0 = Y[j, 1]
        yj1 = Y[j, 2]
        dj0 = delta[2j - 1]
        dj1 = delta[2j]
        for i in 1:(j - 1)
            dx = Y[i, 1] - yj0
            dy = Y[i, 2] - yj1
            d2 = dx * dx + dy * dy
            q  = inv(one(T) + d2)
            q3 = q * q * q

            t0 = delta[2i - 1] - dj0
            t1 = delta[2i]     - dj1
            dt = dx * t0 + dy * t1

            acc += coef * q3 * dt * dt
        end
    end

    beta = T(16) / (Zsf * Zsf)
    gv = zero(T)
    @inbounds for i in 1:n
        gv += Gnum[i, 1] * delta[2i - 1] + Gnum[i, 2] * delta[2i]
    end
    acc -= beta * gv * gv

    return acc
end

# =============================================================================
# FFT backend
# =============================================================================

const _FFT_M_CANDIDATES = (
    25, 36, 50, 55, 60, 65, 70, 75, 80, 85,
    90, 96, 100, 110, 120, 130, 140, 150, 175, 200
)

@inline function _pick_fft_M(Mraw::Int)
    for a in _FFT_M_CANDIDATES
        a >= Mraw && return a
    end
    return Mraw
end

mutable struct TsneFFTBackend{T<:AbstractFloat}
    n::Int
    nip::Int
    intervals_per_integer::T
    min_num_intervals::Int
    nthreads::Int

    has_grid::Bool
    min_coord::T
    max_coord::T
    n_boxes_per_dim::Int

    box_lower_bounds::Vector{T}
    box_upper_bounds::Vector{T}
    y_tilde_spacings::Vector{T}
    x_tilde::Vector{T}
    y_tilde::Vector{T}

    fft_kernel_tilde::Matrix{Complex{T}}

    point_box_idx::Vector{Int}
    x_in_box::Vector{T}
    y_in_box::Vector{T}

    x_interp::Matrix{T}
    y_interp::Matrix{T}

    charges::Matrix{T}
    potentials::Matrix{T}

    w_coefficients::Vector{T}
    y_tilde_values::Vector{T}
    mpol_sort::Vector{T}

    fft_input::Matrix{T}
    fft_output::Matrix{T}
    fft_coeffs::Matrix{Complex{T}}

    pfwd::Any
    pinv::Any

    lag_denom_inv::Vector{T}
    lagbuf_x::Matrix{T}
    lagbuf_y::Matrix{T}
end

function TsneFFTBackend(
    ::Type{T},
    n::Int;
    nip::Int = 3,
    intervals_per_integer::Real = 1.0,
    min_num_intervals::Int = 50,
    nthreads::Int = Threads.nthreads(),
) where {T<:AbstractFloat}

    nt = max(1, nthreads, _max_threadid())
    M0 = _pick_fft_M(min_num_intervals)
    nip1d = nip * M0
    nf = 2 * nip1d
    nboxes2 = M0 * M0
    total_interp_points = nboxes2 * nip * nip

    fft_input = zeros(T, nf, nf)
    fft_coeffs = zeros(Complex{T}, (nf >>> 1) + 1, nf)
    fft_output = zeros(T, nf, nf)

    y_tilde_spacings = zeros(T, nip)
    h = one(T) / T(nip)
    y_tilde_spacings[1] = h / T(2)
    @inbounds for i in 2:nip
        y_tilde_spacings[i] = y_tilde_spacings[i - 1] + h
    end

    lag_denom_inv = zeros(T, nip)
    @inbounds for i in 1:nip
        d = one(T)
        si = y_tilde_spacings[i]
        for j in 1:nip
            j == i && continue
            d *= (si - y_tilde_spacings[j])
        end
        lag_denom_inv[i] = inv(d)
    end

    pfwd = plan_rfft(fft_input)
    pinv = plan_irfft(fft_coeffs, nf)

    return TsneFFTBackend{T}(
        n, nip, T(intervals_per_integer), min_num_intervals, nt,
        false, zero(T), zero(T), M0,
        zeros(T, 2 * nboxes2), zeros(T, 2 * nboxes2),
        y_tilde_spacings, zeros(T, nip1d), zeros(T, nip1d),
        zeros(Complex{T}, (nf >>> 1) + 1, nf),
        zeros(Int, n), zeros(T, n), zeros(T, n),
        zeros(T, nip, n), zeros(T, nip, n),
        zeros(T, n, 4), zeros(T, n, 4),
        zeros(T, total_interp_points * 4),
        zeros(T, total_interp_points * 4),
        zeros(T, total_interp_points),
        fft_input, fft_output, fft_coeffs,
        pfwd, pinv,
        lag_denom_inv,
        zeros(T, nip, nt), zeros(T, nip, nt),
    )
end

@inline function _lagrange_w!(
    out::AbstractVector{T},
    x::T,
    spc::AbstractVector{T},
    dinv::AbstractVector{T},
    nip::Int,
) where {T<:AbstractFloat}
    @inbounds for i in 1:nip
        v = one(T)
        for k in 1:nip
            k == i && continue
            v *= (x - spc[k])
        end
        out[i] = v * dinv[i]
    end
    return out
end

function _resize_backend_grid!(fc::TsneFFTBackend{T}, n_boxes_per_dim::Int) where {T<:AbstractFloat}
    nip = fc.nip
    nt = max(fc.nthreads, _max_threadid())
    fc.nthreads = nt
    fc.n_boxes_per_dim = n_boxes_per_dim

    nboxes2 = n_boxes_per_dim * n_boxes_per_dim
    nip1d = nip * n_boxes_per_dim
    nf = 2 * nip1d
    total_interp_points = nboxes2 * nip * nip

    resize!(fc.box_lower_bounds, 2 * nboxes2)
    resize!(fc.box_upper_bounds, 2 * nboxes2)
    resize!(fc.x_tilde, nip1d)
    resize!(fc.y_tilde, nip1d)

    fc.fft_input  = zeros(T, nf, nf)
    fc.fft_coeffs = zeros(Complex{T}, (nf >>> 1) + 1, nf)
    fc.fft_output = zeros(T, nf, nf)
    fc.fft_kernel_tilde = zeros(Complex{T}, (nf >>> 1) + 1, nf)

    fc.pfwd = plan_rfft(fc.fft_input)
    fc.pinv = plan_irfft(fc.fft_coeffs, nf)

    resize!(fc.w_coefficients, total_interp_points * 4)
    resize!(fc.y_tilde_values, total_interp_points * 4)
    resize!(fc.mpol_sort, total_interp_points)

    fc.lagbuf_x = zeros(T, nip, nt)
    fc.lagbuf_y = zeros(T, nip, nt)

    return fc
end

function _compute_bbox(Y::Matrix{T}) where {T<:AbstractFloat}
    mn = T(Inf)
    mx = T(-Inf)
    n = size(Y, 1)
    @inbounds for i in 1:n
        x = Y[i, 1]; y = Y[i, 2]
        mn = min(mn, min(x, y))
        mx = max(mx, max(x, y))
    end
    if !isfinite(mn) || !isfinite(mx)
        mn = zero(T); mx = zero(T)
    end
    return mn, mx
end

function _kernel_tsne_cauchy_squared(x1::T, x2::T, y1::T, y2::T) where {T<:AbstractFloat}
    dx = x1 - y1; dy = x2 - y2
    r2 = dx * dx + dy * dy
    return inv((one(T) + r2)^2)
end

function _rebuild_grid_if_needed!(fc::TsneFFTBackend{T}, Y::Matrix{T}) where {T<:AbstractFloat}
    mn, mx = _compute_bbox(Y)

    Mraw = floor(Int, max(
        T(fc.min_num_intervals),
        (mx - mn) / max(fc.intervals_per_integer, T(1e-12))
    ))
    nB = _pick_fft_M(Mraw)

    need_rebuild = (!fc.has_grid) ||
                   (nB != fc.n_boxes_per_dim) ||
                   (mn != fc.min_coord) ||
                   (mx != fc.max_coord)
    need_rebuild || return fc

    _resize_backend_grid!(fc, nB)

    fc.has_grid  = true
    fc.min_coord = mn
    fc.max_coord = mx

    n_boxes = nB * nB
    box_width = (mx - mn) / T(nB)

    @inbounds for i in 0:(nB - 1), j in 0:(nB - 1)
        idx = i * nB + j + 1
        fc.box_lower_bounds[idx] = T(j) * box_width + mn
        fc.box_upper_bounds[idx] = T(j + 1) * box_width + mn
        fc.box_lower_bounds[n_boxes + idx] = T(i) * box_width + mn
        fc.box_upper_bounds[n_boxes + idx] = T(i + 1) * box_width + mn
    end

    nip1d = fc.nip * nB
    h = box_width / T(fc.nip)
    fc.x_tilde[1] = mn + h / T(2)
    fc.y_tilde[1] = mn + h / T(2)
    @inbounds for i in 2:nip1d
        fc.x_tilde[i] = fc.x_tilde[i - 1] + h
        fc.y_tilde[i] = fc.y_tilde[i - 1] + h
    end

    nf = 2 * nip1d
    fill!(fc.fft_input, zero(T))
    @inbounds for i in 0:(nip1d - 1), j in 0:(nip1d - 1)
        tmp = _kernel_tsne_cauchy_squared(
            fc.y_tilde[1], fc.x_tilde[1],
            fc.y_tilde[i + 1], fc.x_tilde[j + 1]
        )
        fc.fft_input[nip1d + i + 1, nip1d + j + 1] = tmp
        fc.fft_input[nip1d - i + 1, nip1d + j + 1] = tmp
        fc.fft_input[nip1d + i + 1, nip1d - j + 1] = tmp
        fc.fft_input[nip1d - i + 1, nip1d - j + 1] = tmp
    end

    mul!(fc.fft_coeffs, fc.pfwd, fc.fft_input)
    copyto!(fc.fft_kernel_tilde, fc.fft_coeffs)

    return fc
end

function _n_body_fft_2d!(
    fc::TsneFFTBackend{T},
    Y::Matrix{T},
    n_terms::Int,
) where {T<:AbstractFloat}
    n = size(Y, 1)
    nip = fc.nip
    nB = fc.n_boxes_per_dim
    n_boxes = nB * nB
    total_interp_points = n_boxes * nip * nip
    coord_min = fc.box_lower_bounds[1]
    box_width = fc.box_upper_bounds[1] - fc.box_lower_bounds[1]

    @inbounds for i in 1:n
        xi = Y[i, 1]; yi = Y[i, 2]
        x_idx = clamp(floor(Int, (xi - coord_min) / box_width), 0, nB - 1)
        y_idx = clamp(floor(Int, (yi - coord_min) / box_width), 0, nB - 1)
        box_idx = y_idx * nB + x_idx
        fc.point_box_idx[i] = box_idx
        fc.x_in_box[i] = (xi - fc.box_lower_bounds[box_idx + 1]) / box_width
        fc.y_in_box[i] = (yi - fc.box_lower_bounds[n_boxes + box_idx + 1]) / box_width
    end

    Threads.@threads for i in 1:n
        tid = Threads.threadid()
        bufx = @view fc.lagbuf_x[:, tid]
        bufy = @view fc.lagbuf_y[:, tid]
        _lagrange_w!(bufx, fc.x_in_box[i], fc.y_tilde_spacings, fc.lag_denom_inv, nip)
        _lagrange_w!(bufy, fc.y_in_box[i], fc.y_tilde_spacings, fc.lag_denom_inv, nip)
        @inbounds for j in 1:nip
            fc.x_interp[j, i] = bufx[j]
            fc.y_interp[j, i] = bufy[j]
        end
    end

    @inbounds for i in 1:n
        x = Y[i, 1]; y = Y[i, 2]
        fc.charges[i, 1] = one(T)
        fc.charges[i, 2] = x
        fc.charges[i, 3] = y
        fc.charges[i, 4] = x * x + y * y
    end

    fill!(fc.w_coefficients, zero(T))

    @inbounds for i in 1:n
        box_idx = fc.point_box_idx[i]
        box_j = fld(box_idx, nB)
        box_i = box_idx - box_j * nB
        for interp_i in 1:nip
            xi = fc.x_interp[interp_i, i]
            row_base = (box_i * nip + (interp_i - 1)) * (nB * nip) + box_j * nip
            for interp_j in 1:nip
                idx0 = row_base + interp_j
                wxy = xi * fc.y_interp[interp_j, i]
                base = (idx0 - 1) * 4
                for d in 1:n_terms
                    fc.w_coefficients[base + d] += wxy * fc.charges[i, d]
                end
            end
        end
    end

    nip1d = nip * nB
    nf    = 2 * nip1d

    for d in 1:n_terms
        fill!(fc.fft_input, zero(T))
        @inbounds for idx in 1:total_interp_points
            fc.mpol_sort[idx] = fc.w_coefficients[(idx - 1) * 4 + d]
        end
        @inbounds for i in 1:nip1d, j in 1:nip1d
            fc.fft_input[i, j] = fc.mpol_sort[(i - 1) * nip1d + j]
        end
        mul!(fc.fft_coeffs, fc.pfwd, fc.fft_input)
        @inbounds @simd for k in eachindex(fc.fft_coeffs)
            fc.fft_coeffs[k] *= fc.fft_kernel_tilde[k]
        end
        mul!(fc.fft_output, fc.pinv, fc.fft_coeffs)
        @inbounds for i in 1:nip1d, j in 1:nip1d
            fc.mpol_sort[(i - 1) * nip1d + j] = fc.fft_output[nip1d + i, nip1d + j]
        end
        @inbounds for idx in 1:total_interp_points
            fc.y_tilde_values[(idx - 1) * 4 + d] = fc.mpol_sort[idx]
        end
    end

    fill!(fc.potentials, zero(T))
    Threads.@threads for i in 1:n
        box_idx = fc.point_box_idx[i]
        box_j = fld(box_idx, nB)
        box_i = box_idx - box_j * nB
        @inbounds for interp_i in 1:nip
            xi = fc.x_interp[interp_i, i]
            row_base = (box_i * nip + (interp_i - 1)) * (nB * nip) + box_j * nip
            for interp_j in 1:nip
                idx0 = row_base + interp_j
                wxy = xi * fc.y_interp[interp_j, i]
                base = (idx0 - 1) * 4
                for d in 1:n_terms
                    fc.potentials[i, d] += wxy * fc.y_tilde_values[base + d]
                end
            end
        end
    end

    return fc
end

function repulsive_full!(
    fc::TsneFFTBackend{T},
    Y::Matrix{T},
    Gnum::Matrix{T},
) where {T<:AbstractFloat}
    _rebuild_grid_if_needed!(fc, Y)
    _n_body_fft_2d!(fc, Y, 4)

    n = size(Y, 1)
    sum_Q = zero(T)
    @inbounds for i in 1:n
        x = Y[i, 1]; y = Y[i, 2]
        φ1 = fc.potentials[i, 1]; φ2 = fc.potentials[i, 2]
        φ3 = fc.potentials[i, 3]; φ4 = fc.potentials[i, 4]
        sum_Q += (one(T) + x * x + y * y) * φ1 - T(2) * (x * φ2 + y * φ3) + φ4
    end
    Z = max(sum_Q - T(n), T(1e-300))

    @inbounds for i in 1:n
        x = Y[i, 1]; y = Y[i, 2]
        φ1 = fc.potentials[i, 1]; φ2 = fc.potentials[i, 2]; φ3 = fc.potentials[i, 3]
        Gnum[i, 1] = x * φ1 - φ2
        Gnum[i, 2] = y * φ1 - φ3
    end

    return Gnum, Z
end

function repulsive_fixedgrid!(
    fc::TsneFFTBackend{T},
    Y::Matrix{T},
    Gnum::Matrix{T},
) where {T<:AbstractFloat}
    fc.has_grid || error("fixedgrid called before full repulsive build")
    _n_body_fft_2d!(fc, Y, 3)

    n = size(Y, 1)
    @inbounds for i in 1:n
        x = Y[i, 1]; y = Y[i, 2]
        φ1 = fc.potentials[i, 1]; φ2 = fc.potentials[i, 2]; φ3 = fc.potentials[i, 3]
        Gnum[i, 1] = x * φ1 - φ2
        Gnum[i, 2] = y * φ1 - φ3
    end
    return Gnum
end

# =============================================================================
# diagonal PCG  (UMAP-style, replacing 2x2 block PCG)
# =============================================================================

struct TsneDiagPCG{T<:AbstractFloat}
    n::Int
    row_ptr::Vector{Int}
    col::Vector{Int}
    eidx::Vector{Int}
    alpha_dir::Vector{T}
end

function build_tsne_diag_pcg(E::Edges{T}) where {T<:AbstractFloat}
    n  = E.n
    ne = length(E.src)

    deg = zeros(Int, n)
    @inbounds for k in 1:ne
        deg[E.src[k]] += 1
        deg[E.dst[k]] += 1
    end

    row_ptr = Vector{Int}(undef, n + 1)
    row_ptr[1] = 1
    @inbounds for i in 1:n
        row_ptr[i + 1] = row_ptr[i] + deg[i]
    end

    m = row_ptr[end] - 1
    col = Vector{Int}(undef, m)
    eidx = Vector{Int}(undef, m)
    alpha_dir = zeros(T, m)
    cur = copy(row_ptr[1:n])

    @inbounds for k in 1:ne
        i = E.src[k]
        j = E.dst[k]

        p = cur[i]
        col[p] = j
        eidx[p] = k
        cur[i] = p + 1

        p = cur[j]
        col[p] = i
        eidx[p] = k
        cur[j] = p + 1
    end

    return TsneDiagPCG{T}(n, row_ptr, col, eidx, alpha_dir)
end

struct AssembleWS{T<:AbstractFloat}
    prec_tls::Matrix{T}
end

function AssembleWS(::Type{T}, n::Int) where {T<:AbstractFloat}
    nt = Threads.nthreads()
    return AssembleWS{T}(zeros(T, n, nt))
end

@inline function _chunkbounds(N::Int, nt::Int, cid::Int)
    q, r = divrem(N, nt)
    len = q + ifelse(cid <= r, 1, 0)
    lo = (cid - 1) * q + min(cid - 1, r) + 1
    hi = lo + len - 1
    return lo, hi
end

function update_tsne_alpha_prec_parallel!(
    E::Edges{T},
    Y::Matrix{T},
    mu::T,
    ws::AssembleWS{T},
) where {T<:AbstractFloat}

    n  = E.n
    ne = length(E.src)
    nt = Threads.nthreads()

    size(ws.prec_tls, 1) == n || error("ws.prec_tls has wrong n")
    size(ws.prec_tls, 2) >= nt || error("ws.prec_tls has fewer columns than Threads.nthreads()")

    fill!(E.prec, mu)
    fill!(ws.prec_tls, zero(T))

    src = E.src
    dst = E.dst
    wt  = E.wt
    sq  = E.sq
    alpha_cache = E.alpha_cache
    prec_tls = ws.prec_tls

    Y1 = @view Y[:, 1]
    Y2 = @view Y[:, 2]

    let src=src, dst=dst, wt=wt, sq=sq, alpha_cache=alpha_cache,
        prec_tls=prec_tls, Y1=Y1, Y2=Y2, ne=ne, nt=nt

        Threads.@threads for cid in 1:nt
            lo, hi = _chunkbounds(ne, nt, cid)

            @inbounds for k in lo:hi
                i = src[k]
                j = dst[k]

                dx = Y1[i] - Y1[j]
                dy = Y2[i] - Y2[j]
                d2 = dx * dx + dy * dy
                q  = inv(one(T) + d2)

                ak = T(4) * wt[k] * q

                sq[k] = d2
                alpha_cache[k] = ak

                prec_tls[i, cid] += ak
                prec_tls[j, cid] += ak
            end
        end
    end

    Threads.@threads for cid in 1:nt
        lo, hi = _chunkbounds(n, nt, cid)

        @inbounds for i in lo:hi
            acc = mu
            for t in 1:nt
                acc += ws.prec_tls[i, t]
            end
            E.prec[i] = acc
        end
    end

    return E
end

function fill_alpha_dir!(
    G::TsneDiagPCG{T},
    E::Edges{T},
) where {T<:AbstractFloat}
    eidx = G.eidx
    alpha_dir = G.alpha_dir
    alpha_cache = E.alpha_cache

    @inbounds @simd for p in eachindex(eidx)
        alpha_dir[p] = alpha_cache[eidx[p]]
    end

    return G
end

function tsne_spmv!(
    y::Vector{T},
    x::Vector{T},
    G::TsneDiagPCG{T},
    prec::Vector{T},
) where {T<:AbstractFloat}

    n = G.n
    nt = Threads.nthreads()

    row_ptr   = G.row_ptr
    col       = G.col
    alpha_dir = G.alpha_dir

    let n=n, nt=nt, row_ptr=row_ptr, col=col,
        alpha_dir=alpha_dir, prec=prec, x=x, y=y

        Threads.@threads for cid in 1:nt
            lo, hi = _chunkbounds(n, nt, cid)

            @inbounds for i in lo:hi
                xi0 = x[2i - 1]
                xi1 = x[2i]

                yi0 = prec[i] * xi0
                yi1 = prec[i] * xi1

                for pp in row_ptr[i]:(row_ptr[i + 1] - 1)
                    j  = col[pp]
                    ak = alpha_dir[pp]

                    yi0 -= ak * x[2j - 1]
                    yi1 -= ak * x[2j]
                end

                y[2i - 1] = yi0
                y[2i]     = yi1
            end
        end
    end

    return y
end

@inline function _tsne_prec_dotrz_copyp!(
    z::Vector{T}, p::Vector{T}, r::Vector{T},
    prec::Vector{T}, n::Int, tiny::T,
) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds for i in 1:n
        inv_p = inv(max(prec[i], tiny))
        z1 = inv_p * r[2i - 1];  z2 = inv_p * r[2i]
        z[2i - 1] = z1;  z[2i] = z2
        p[2i - 1] = z1;  p[2i] = z2
        s += r[2i - 1] * z1 + r[2i] * z2
    end
    return s
end

function tsne_pcg_diag_solve!(
    x::Vector{T},
    G::TsneDiagPCG{T},
    E::Edges{T},
    rhs::Vector{T};
    r::Vector{T},
    z::Vector{T},
    p::Vector{T},
    Ap::Vector{T},
    reltol::T = T(1e-2),
    maxiter::Int = 50,
    initially_zero::Bool = true,
) where {T<:AbstractFloat}

    n = G.n
    n2 = 2n
    prec = E.prec
    tiny = T(1e-30)

    if initially_zero
        fill!(x, zero(T))
        copy_vec!(r, rhs)
    else
        project_out_translation!(x)
        tsne_spmv!(Ap, x, G, prec)
        @inbounds @simd for i in 1:n2
            r[i] = rhs[i] - Ap[i]
        end
    end

    project_out_translation!(r)

    tol2 = (reltol * sqrt(max(dot_vec(rhs, rhs), tiny)))^2
    dot_vec(r, r) <= tol2 && (project_out_translation!(x); return x, 0)

    rz = _tsne_prec_dotrz_copyp!(z, p, r, prec, n, tiny)
    project_out_translation!(p)

    !(isfinite(rz) && rz > zero(T)) && (project_out_translation!(x); return x, 0)

    nit = 0
    for itcg in 1:maxiter
        nit = itcg
        tsne_spmv!(Ap, p, G, prec)
        project_out_translation!(Ap)

        pAp = dot_vec(p, Ap)
        !(isfinite(pAp) && pAp > zero(T)) && break

        α = rz / pAp
        rn2 = axpy_residual!(x, r, α, p, Ap)
        rn2 <= tol2 && break

        @inbounds @simd for i in 1:n
            invp = inv(max(prec[i], tiny))
            z[2i - 1] = invp * r[2i - 1]
            z[2i] = invp * r[2i]
        end

        rz_new = dot_vec(r, z)
        !(isfinite(rz_new) && rz_new > zero(T)) && break

        β = rz_new / max(rz, tiny)
        rz = rz_new

        update_p_vec!(p, z, β)
        project_out_translation!(p)
    end

    project_out_translation!(x)
    return x, nit
end

# =============================================================================
# line search
# =============================================================================

function _adaptive_eps(
    Y::Matrix{T},
    delta::Vector{T},
    eps_fd::T,
    frac_box::T,
) where {T<:AbstractFloat}
    n = size(Y, 1)
    mn = T(Inf); mx = T(-Inf)
    @inbounds for i in 1:n
        mn = min(mn, Y[i, 1], Y[i, 2])
        mx = max(mx, Y[i, 1], Y[i, 2])
    end
    bbox = max(mx - mn, T(1e-300))
    maxd = zero(T)
    @inbounds for i in 1:(2n)
        maxd = max(maxd, abs(delta[i]))
    end
    maxd < T(1e-300) && return eps_fd
    return min(eps_fd, frac_box * bbox / maxd)
end

function tsne_linesearch!(
    gvec::Vector{T},
    delta::Vector{T},
    Y::Matrix{T},
    Gnum::Matrix{T},
    Z::T,
    mu::T,
    RG_attr::RowGraph{T},
    repulsive_method::Symbol,
    Ytmp::Matrix{T},
    Gtmp::Matrix{T},
    fft_backend::Union{Nothing,TsneFFTBackend{T}};
    amax::T     = T(10),
    eps_fd::T   = T(1e-4),
    frac_box::T = T(1e-3),
) where {T<:AbstractFloat}
    n   = size(Y, 1)
    gTd = dot_vec(gvec, delta)

    q_att = q_att_from_cdir(RG_attr, delta)
    q_mu  = mu * dot_vec(delta, delta)

    if repulsive_method === :exact
        q_rep = tsne_repulsive_dTHd_exact(Y, delta, Z, Gnum)
        denom = q_att + q_mu + max(q_rep, zero(T))
        α = (isfinite(denom) && denom > zero(T) && isfinite(gTd)) ?
            clamp(-gTd / denom, zero(T), amax) : one(T)
        return α, (q_att=q_att, q_mu=q_mu, q_repFD=q_rep)

    elseif repulsive_method === :fft
        eps_use = _adaptive_eps(Y, delta, eps_fd, frac_box)
        @inbounds for i in 1:n
            Ytmp[i, 1] = Y[i, 1] + eps_use * delta[2i - 1]
            Ytmp[i, 2] = Y[i, 2] + eps_use * delta[2i]
        end

        repulsive_fixedgrid!(fft_backend, Ytmp, Gtmp)

        invZ    = inv(max(Z, T(1e-300)))
        c_rep   = T(-4) * invZ
        inv_eps = c_rep / max(eps_use, T(1e-300))

        q_repFD = zero(T)
        @inbounds for i in 1:n
            hv0 = (Gtmp[i, 1] - Gnum[i, 1]) * inv_eps
            hv1 = (Gtmp[i, 2] - Gnum[i, 2]) * inv_eps
            q_repFD += delta[2i - 1] * hv0 + delta[2i] * hv1
        end

        q_rep_pos = max(q_repFD, zero(T))
        denom = q_att + q_mu + q_rep_pos
        α = (isfinite(denom) && denom > zero(T) && isfinite(gTd)) ?
            clamp(-gTd / denom, zero(T), amax) : one(T)
        return α, (q_att=q_att, q_mu=q_mu, q_repFD=q_repFD)

    else
        error("unsupported repulsive_method: $repulsive_method")
    end
end

function build_tsne_graph(
    Xf::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat} = Float32,
    k::Union{Nothing,Int} = nothing,
    perplexity::Real = 30.0,
    graph_backend::Symbol = :julia,
    graph_lib::Union{Nothing,AbstractString} = nothing,
    graph_nthreads::Integer = 0,
    knn_algo::Integer = 3,
    verbose::Bool = true,
)
    k_use = isnothing(k) ?
            Int(floor(3 * perplexity)) :
            k
    graph_backend_use, knn_algo_use = _normalize_tsne_graph_backend(
        graph_backend,
        knn_algo,
    )

    verbose && @printf(
        "Building t-SNE graph: n=%d d=%d k=%d T=%s backend=%s knn_algo=%d perplexity=%.1f\n",
        size(Xf, 1),
        size(Xf, 2),
        k_use,
        string(T),
        String(graph_backend_use),
        knn_algo_use,
        Float64(perplexity),
    )

    src, dst, wt = tsne_graph(
        Matrix{T}(Xf),
        k_use;
        perplexity = perplexity,
        graph_backend = graph_backend_use,
        graph_lib = graph_lib,
        graph_nthreads = graph_nthreads,
        knn_algo = knn_algo_use,
    )

    E = Edges(
        size(Xf, 1),
        src,
        dst,
        wt,
    )

    verbose && @printf(
        "t-SNE graph built: edges=%d\n",
        length(E.src),
    )

    return E
end

function initialize_embedding(
    Xf::Matrix{T};
    init::Symbol = :random,
    init_scale::Real = 1e-4,
    Y0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
) where {T<:AbstractFloat}

    n = size(Xf, 1)
    scalef = T(init_scale)

    scalef > zero(T) || throw(
        ArgumentError("init_scale must be positive.")
    )

    local Y::Matrix{T}

    if init === :pca
        size(Xf, 2) >= 2 || throw(
            ArgumentError(
                "PCA initialization requires at least two input dimensions."
            )
        )

        Y = Matrix{T}(pca(Xf, 2))
        center!(Y)

    elseif init === :random
        Y = scalef .* randn(T, n, 2)
        center!(Y)

    elseif init === :provided
        Y0 === nothing && throw(
            ArgumentError(
                "Y0 must be supplied when init=:provided."
            )
        )

        size(Y0) == (n, 2) || throw(
            ArgumentError(
                "Y0 must have size ($n, 2); received $(size(Y0))."
            )
        )

        Y = Matrix{T}(Y0)
        all(isfinite, Y) || throw(
            ArgumentError("Y0 contains NaN or Inf.")
        )

        center!(Y)

    else
        throw(
            ArgumentError(
                "Unsupported init=$(repr(init)). " *
                "Use :pca, :random, or :provided."
            )
        )
    end

    return Y
end


function sparse_newton_tsne_optimize(
    Xf_in::AbstractMatrix{<:Real},
    E_attr_in::Edges;
    T::Type{<:AbstractFloat}          = Float32,
    device::Symbol                    = :cpu,

    init::Symbol                      = :pca,
    init_scale::Real                  = 1e-4,
    Y0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
                
    maxiter::Int                      = 50,
    stop_lying_iter::Int              = 3,
    early_exag::Real                  = 12.0,

    # User supplies the unscaled value.
    # Internally, the optimizer uses mu / n.
    mu::Real                          = 1e-3,

    amax::Real                        = 10.0,
    cg_tol::Real                      = 1e-2,
    cg_maxit::Int                     = 30,
    warm::Bool                        = true,
    gtol::Real                        = 1e-10,
    Kcg::Int                          = 10,
    seed::Union{Nothing,Int}          = nothing,
    verbose::Bool                     = true,
    log_every::Int                    = 5,
    repulsive_method::Symbol          = :fft,
    fft_nip::Int                      = 3,
    fft_intervals_per_integer::Real   = 1.0,
    fft_min_num_intervals::Int        = 50,
    fftw_threads::Union{Nothing,Int}  = 1,
    timeoutput::Bool                  = true,
    to::Union{Nothing,TimerOutput}    = nothing,
    show_timer::Bool                  = true,
    reset_timer::Bool                 = false,
)
    Xf = Matrix{T}(Xf_in)
    n, d = size(Xf)

    n > 0 || throw(
        ArgumentError("Xf_in must contain at least one sample.")
    )

    mu >= 0 || throw(
        ArgumentError("mu must be nonnegative.")
    )

    maxiter >= 0 || throw(
        ArgumentError("maxiter must be nonnegative.")
    )

    Kcg > 0 || throw(
        ArgumentError("Kcg must be positive.")
    )

    cg_maxit > 0 || throw(
        ArgumentError("cg_maxit must be positive.")
    )

    cg_tol > 0 || throw(
        ArgumentError("cg_tol must be positive.")
    )

    log_every > 0 || throw(
        ArgumentError("log_every must be positive.")
    )

    early_exag > 0 || throw(
        ArgumentError("early_exag must be positive.")
    )

    repulsive_method in (:fft, :exact) || throw(
        ArgumentError(
            "repulsive_method must be either :fft or :exact; " *
            "received $(repr(repulsive_method))."
        )
    )

    init in (:pca, :random, :provided) || throw(
        ArgumentError(
            "init must be :pca, :random, or :provided; " *
            "received $(repr(init))."
        )
    )

    init_scale > 0 || throw(
        ArgumentError("init_scale must be positive.")
    )
    
    E_attr = Edges(
        E_attr_in.n,
        copy(E_attr_in.src),
        copy(E_attr_in.dst),
        Vector{T}(E_attr_in.wt),
    )

    E_attr.n == n || throw(
        ArgumentError(
            "Graph size E_attr.n=$(E_attr.n) does not match " *
            "size(Xf, 1)=$n."
        )
    )

    _to = if timeoutput
        to === nothing ? TimerOutput() : to
    else
        nothing
    end

    if _to !== nothing && reset_timer
        reset_timer!(_to)
    end

    seed !== nothing && Random.seed!(seed)

    nth_fft = fftw_threads === nothing ?
              Threads.nthreads() :
              Int(fftw_threads)

    nth_fft = max(1, nth_fft)

    FFTW.set_num_threads(nth_fft)

    verbose && @printf(
        "FFTW threads = %d, Julia threads = %d\n",
        nth_fft,
        Threads.nthreads(),
    )

    # ------------------------------------------------------------
    # Parameter scaling
    #
    # User input:
    #   mu = 1e-3
    #
    # Internal value:
    #   mu_internal = 1e-3 / n
    # ------------------------------------------------------------
    mu_init = T(mu) / T(n)
    mu_c    = mu_init

    amaxf    = T(amax)
    cg_tolf  = T(cg_tol)
    gtolf    = T(gtol)
    eps_fd   = T(1e-4)
    frac_box = T(1e-3)

    RG_attr = build_rowgraph(E_attr)

    local ei_cg::Vector{Int}
    local ej_cg::Vector{Int}
    local w_cg::Vector{T}

    @_timeit _to "prep:cg_graph" begin
        ei_cg, ej_cg, w_cg = build_cg_edges_topk(
            E_attr,
            Kcg,
        )
    end

    E_cg = Edges(
        n,
        ei_cg,
        ej_cg,
        w_cg,
    )

    Gcg = build_tsne_diag_pcg(E_cg)

    assemble_ws = AssembleWS(T, n)

    # ------------------------------------------------------------
    # Early exaggeration
    # ------------------------------------------------------------
    exag_factor = T(early_exag)

    @inbounds for k in eachindex(E_attr.wt)
        E_attr.wt[k] *= exag_factor
    end

    @inbounds for k in eachindex(RG_attr.wt_adj)
        RG_attr.wt_adj[k] *= exag_factor
    end

    @inbounds for k in eachindex(E_cg.wt)
        E_cg.wt[k] *= exag_factor
    end

    p_unexaggerated = false

    # ------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------
    local Y::Matrix{T}
    
    @_timeit _to "prep:init" begin
        Y = initialize_embedding(
            Xf;
            init = init,
            init_scale = init_scale,
            Y0 = Y0,
        )
    end

    # ------------------------------------------------------------
    # Repulsive-force backend
    # ------------------------------------------------------------
    fft_backend = nothing

    if repulsive_method === :fft
        fft_backend = TsneFFTBackend(
            T,
            n;
            nip = fft_nip,
            intervals_per_integer = fft_intervals_per_integer,
            min_num_intervals = fft_min_num_intervals,
            nthreads = Threads.nthreads(),
        )
    end
    
    verbose && @printf(
        "Optimization: n=%d d=%d T=%s device=%s init=%s init_scale=%.1e mu_input=%.1e mu_internal=%.1e early_exag=%.1f stop_lying=%d repulsive=%s\n",
        n,
        d,
        string(T),
        String(device),
        String(init),
        Float64(init_scale),
        Float64(mu),
        Float64(mu_c),
        Float64(early_exag),
        stop_lying_iter,
        String(repulsive_method),
    )

    verbose && @printf(
        "edges(attr)=%d  edges(CG)=%d\n",
        length(E_attr.src),
        length(E_cg.src),
    )

    # ------------------------------------------------------------
    # Work arrays
    # ------------------------------------------------------------
    nd = 2n

    grad   = zeros(T, n, 2)
    Gnum   = zeros(T, n, 2)
    Gtmp   = zeros(T, n, 2)
    Ytmp   = zeros(T, n, 2)

    gvec   = zeros(T, nd)
    bvec   = zeros(T, nd)
    delta  = zeros(T, nd)

    pcg_r  = zeros(T, nd)
    pcg_z  = zeros(T, nd)
    pcg_p  = zeros(T, nd)
    pcg_Ap = zeros(T, nd)

    hist = Matrix{T}[]

    local al = zero(T)

    local info = (
        q_att   = zero(T),
        q_mu    = zero(T),
        q_repFD = zero(T),
    )

    local Z = one(T)
    local pcg_it::Int = 0

    # ------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------
    @_timeit _to "Optimization" begin
        for it in 1:maxiter
            # Gradually increase the regularization coefficient.
            if it<=30
                mu_c /= T(0.95)
            end

            # Turn off early exaggeration after stop_lying_iter.
            if !p_unexaggerated &&
               stop_lying_iter >= 0 &&
               it > stop_lying_iter

                @_timeit _to "iter:unexag" begin
                    p_unexaggerated = true
                    inv_exag = inv(exag_factor)

                    @inbounds for k in eachindex(E_attr.wt)
                        E_attr.wt[k] *= inv_exag
                    end

                    @inbounds for k in eachindex(RG_attr.wt_adj)
                        RG_attr.wt_adj[k] *= inv_exag
                    end

                    @inbounds for k in eachindex(E_cg.wt)
                        E_cg.wt[k] *= inv_exag
                    end
                end

                verbose && @printf(
                    "    early exaggeration off at it=%d\n",
                    it,
                )
            end

            # ----------------------------------------------------
            # Repulsive gradient
            # ----------------------------------------------------
            @_timeit _to "iter:rep" begin
                if repulsive_method === :exact
                    _, Z = tsne_repulsive_exact!(
                        Gnum,
                        Y,
                    )
                else
                    _, Z = repulsive_full!(
                        fft_backend,
                        Y,
                        Gnum,
                    )
                end
            end

            # ----------------------------------------------------
            # Attractive gradient
            # ----------------------------------------------------
            @_timeit _to "iter:att" begin
                tsne_attractive_grad_rowwise!(
                    grad,
                    RG_attr,
                    Y,
                )
            end

            # ----------------------------------------------------
            # Complete gradient
            # ----------------------------------------------------
            @_timeit _to "iter:grad" begin
                invZ4 = T(4) * inv(max(Z, T(1e-300)))

                @inbounds for i in 1:n
                    grad[i, 1] -= invZ4 * Gnum[i, 1]
                    grad[i, 2] -= invZ4 * Gnum[i, 2]
                end
            end

            # ----------------------------------------------------
            # Hessian approximation and preconditioner
            # ----------------------------------------------------
            @_timeit _to "iter:hess" begin
                update_tsne_alpha_prec_parallel!(
                    E_cg,
                    Y,
                    mu_c,
                    assemble_ws,
                )

                fill_alpha_dir!(
                    Gcg,
                    E_cg,
                )
            end

            # ----------------------------------------------------
            # Right-hand side
            # ----------------------------------------------------
            @_timeit _to "iter:rhs" begin
                mat2vec!(
                    gvec,
                    grad,
                )

                remove_mean!(gvec)

                neg_copy_vec!(
                    bvec,
                    gvec,
                )

                remove_mean!(bvec)
            end

            # ----------------------------------------------------
            # PCG solve
            # ----------------------------------------------------
            @_timeit _to "iter:pcg" begin
                if it == 1
                    fill!(delta, zero(T))
                end

                delta, pcg_it = tsne_pcg_diag_solve!(
                    delta,
                    Gcg,
                    E_cg,
                    bvec;
                    r = pcg_r,
                    z = pcg_z,
                    p = pcg_p,
                    Ap = pcg_Ap,
                    reltol = cg_tolf,
                    maxiter = cg_maxit,
                    initially_zero = !(warm && it > 1),
                )
            end

            # ----------------------------------------------------
            # Line search
            # ----------------------------------------------------
            @_timeit _to "iter:step" begin
                al, info = tsne_linesearch!(
                    gvec,
                    delta,
                    Y,
                    Gnum,
                    Z,
                    mu_c,
                    RG_attr,
                    repulsive_method,
                    Ytmp,
                    Gtmp,
                    fft_backend;
                    amax = amaxf,
                    eps_fd = eps_fd,
                    frac_box = frac_box,
                )
            end

            # ----------------------------------------------------
            # Update embedding
            # ----------------------------------------------------
            @_timeit _to "iter:update" begin
                step!(
                    Y,
                    al,
                    delta,
                )

                center!(Y)
            end

            all(isfinite, Y) || throw(
                ErrorException(
                    "NaN or Inf detected in the embedding at iteration $it."
                )
            )

            ginf = maximum(abs, grad)

            # ----------------------------------------------------
            # Monitoring
            # ----------------------------------------------------
            if verbose &&
               (it % log_every == 0 || it == maxiter || it == 1)

                @_timeit _to "iter:monitor" begin
                    push!(hist, copy(Y))

                    if repulsive_method === :fft
                        @printf(
                            "it=%4d |g|=%.2e  pcg=%d  α=%.2e  q_att=%.1e  q_mu=%.1e  q_repFD=%.1e  mu=%.1e  M=%d\n",
                            it,
                            Float64(ginf),
                            pcg_it,
                            Float64(al),
                            Float64(info.q_att),
                            Float64(info.q_mu),
                            Float64(info.q_repFD),
                            Float64(mu_c),
                            fft_backend.n_boxes_per_dim,
                        )
                    else
                        @printf(
                            "it=%4d |g|=%.2e  pcg=%d  α=%.2e  Z=%.2e  q_att=%.1e  q_mu=%.1e  q_repFD=%.1e  mu=%.1e\n",
                            it,
                            Float64(ginf),
                            pcg_it,
                            Float64(al),
                            Float64(Z),
                            Float64(info.q_att),
                            Float64(info.q_mu),
                            Float64(info.q_repFD),
                            Float64(mu_c),
                        )
                    end
                end
            end

            if ginf < gtolf
                verbose && @printf(
                    "Converged at iteration %d: |g|=%.2e < gtol=%.2e\n",
                    it,
                    Float64(ginf),
                    Float64(gtolf),
                )

                break
            end
        end
    end

    if _to !== nothing && verbose && show_timer
        show(_to)
    end

    Yout = _to_output_device(
        Y,
        device,
    )

    return Yout, hist
end

function sparse_newton_tsne(
    X::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat}          = Float32,
    device::Symbol                    = :cpu,

    init::Symbol                      = :random,
    init_scale::Real                  = 1e-4,
    Y0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,

    k::Union{Nothing,Int}             = nothing,
        
# function sparse_newton_tsne(
#     X::AbstractMatrix{<:Real};
#     T::Type{<:AbstractFloat}          = Float64,
#     device::Symbol                    = :cpu,
#     k::Union{Nothing,Int}             = nothing,
    perplexity::Real                  = 30.0,
    maxiter::Int                      = 50,
    stop_lying_iter::Int              = 3,
    early_exag::Real                  = 12.0,

    # User supplies the unscaled value.
    # sparse_newton_tsne_optimize internally uses mu / n.
    mu::Real                          = 1e-3,

    amax::Real                        = 10.0,
    cg_tol::Real                      = 1e-2,
    cg_maxit::Int                     = 30,
    warm::Bool                        = true,
    gtol::Real                        = 1e-10,
    Kcg::Int                          = 10,
    seed::Union{Nothing,Int}          = nothing,
    verbose::Bool                     = true,
    log_every::Int                    = 5,
    repulsive_method::Symbol          = :fft,
    fft_nip::Int                      = 3,
    fft_intervals_per_integer::Real   = 1.0,
    fft_min_num_intervals::Int        = 50,
    fftw_threads::Union{Nothing,Int}  = 1,
    graph_backend::Symbol             = :julia,
    graph_lib::Union{Nothing,AbstractString} = nothing,
    graph_nthreads::Integer           = 0,
    knn_algo::Integer                 = 1,
    timeoutput::Bool                  = true,
    to::Union{Nothing,TimerOutput}    = nothing,
    show_timer::Bool                  = true,
    reset_timer::Bool                 = false,
)
    Xf = Matrix{T}(X)
    n = size(Xf, 1)

    n > 0 || throw(
        ArgumentError("X must contain at least one sample.")
    )

    mu >= 0 || throw(
        ArgumentError("mu must be nonnegative.")
    )

    perplexity > 0 || throw(
        ArgumentError("perplexity must be positive.")
    )

    maxiter >= 0 || throw(
        ArgumentError("maxiter must be nonnegative.")
    )

    Kcg > 0 || throw(
        ArgumentError("Kcg must be positive.")
    )

    cg_maxit > 0 || throw(
        ArgumentError("cg_maxit must be positive.")
    )

    log_every > 0 || throw(
        ArgumentError("log_every must be positive.")
    )

    _to = if timeoutput
        to === nothing ? TimerOutput() : to
    else
        nothing
    end

    if _to !== nothing && reset_timer
        reset_timer!(_to)
    end

    # ------------------------------------------------------------
    # Normalize input data
    # ------------------------------------------------------------
    s = std(Xf)

    isfinite(s) || throw(
        ArgumentError(
            "The standard deviation of X is not finite."
        )
    )

    iszero(s) && throw(
        ArgumentError(
            "X has zero standard deviation and cannot be normalized."
        )
    )

    Xf ./= s

    # ------------------------------------------------------------
    # Build t-SNE graph
    # ------------------------------------------------------------
    local E_attr::Edges{T}

    @_timeit _to "prep:graph" begin
        E_attr = build_tsne_graph(
            Xf;
            T = T,
            k = k,
            perplexity = perplexity,
            graph_backend = graph_backend,
            graph_lib = graph_lib,
            graph_nthreads = graph_nthreads,
            verbose = verbose,
        )
    end

    # Pass the unscaled mu value. The optimizer divides by n once.
    return sparse_newton_tsne_optimize(
        Xf,
        E_attr;
        T = T,
        device = device,

        init = init,
        init_scale = init_scale,
        Y0 = Y0,

        maxiter = maxiter,
        stop_lying_iter = stop_lying_iter,
        early_exag = early_exag,
        mu = mu,
        amax = amax,
        cg_tol = cg_tol,
        cg_maxit = cg_maxit,
        warm = warm,
        gtol = gtol,
        Kcg = Kcg,
        seed = seed,
        verbose = verbose,
        log_every = log_every,
        repulsive_method = repulsive_method,
        fft_nip = fft_nip,
        fft_intervals_per_integer = fft_intervals_per_integer,
        fft_min_num_intervals = fft_min_num_intervals,
        fftw_threads = fftw_threads,
        timeoutput = timeoutput,
        to = _to,
        show_timer = show_timer,
        reset_timer = false,
    )
end



end # module
