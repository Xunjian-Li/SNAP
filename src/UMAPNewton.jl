module UMAPNewton

using Random
using Statistics
using SparseArrays
using Arpack
using LinearAlgebra
using Printf
using FFTW
using TimerOutputs
using NearestNeighbors
using AppleAccelerate
# using ChunkSplitters
using ..GraphBuilderRunner

@inline _graphbuilder_module() = GraphBuilderRunner

export sparse_newton,
       fit_ab,
       expected_umap_loss,
       knn_preservation,
       neighborhood_recall,
       sampled_trustworthiness,
       sampled_continuity,
       sampled_distance_rank_correlation,
       evaluate_umap_solution,
       benchmark_umap_method,
       compare_umap_solutions

const ENABLE_TIMING = true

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

@inline function umap_rep_kernel(
    s::T,
    a::T,
    b::T,
    eps0::T,
    s_floor::T,
) where {T<:AbstractFloat}
    sf = ifelse(s < s_floor, s_floor, s)
    q = inv(one(T) + a * exp(b * log(sf)))
    return q / (s + eps0)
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

function mat2vec!(v::AbstractVector{T}, M::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(M, 1)
    @inbounds for i in 1:n
        v[2i - 1] = M[i, 1]
        v[2i] = M[i, 2]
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
    n = length(v) >> 1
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
        v[2i] -= sy
    end
    return v
end

function fit_ab(::Type{T}=Float32, spread::Real=1.0, min_dist::Real=0.1) where {T<:AbstractFloat}
    xv = collect(T.(range(zero(T), stop=T(spread * 3), length=300)))
    yv = similar(xv)
    @inbounds for i in eachindex(xv)
        x = xv[i]
        yv[i] = x < T(min_dist) ? one(T) : exp(-(x - T(min_dist)) / T(spread))
    end
    
    tol = T === Float32 ? T(1e-6) : T(1e-10)

    a = one(T)
    b = one(T)

    for _ in 1:200
        JtJ11 = T(1e-10)
        JtJ12 = zero(T)
        JtJ22 = T(1e-10)
        Jtr1 = zero(T)
        Jtr2 = zero(T)

        @inbounds for i in eachindex(xv)
            x = xv[i]
            x <= zero(T) && continue

            x2b = exp(T(2) * b * log(x))
            den = one(T) + a * x2b
            den2 = den * den
            ri = inv(den) - yv[i]
            lx = log(x)

            da = -x2b / den2
            db = -a * x2b * T(2) * lx / den2

            JtJ11 += da * da
            JtJ12 += da * db
            JtJ22 += db * db
            Jtr1 += da * ri
            Jtr2 += db * ri
        end

        JtJ = T[JtJ11 JtJ12; JtJ12 JtJ22]
        Jtr = T[Jtr1, Jtr2]
        s = JtJ \ Jtr

        a -= s[1]
        b -= s[2]
        a = max(a, T(1e-8))
        b = max(b, T(1e-4))
        norm(s) < tol && break
    end

    return a, b
end

function pca(X::Matrix{T}, k::Int) where {T<:AbstractFloat}
    n, d = size(X)
    d <= k && return X
    Xc = X .- mean(X, dims=1)
    C = Symmetric((Xc' * Xc) / T(max(n - 1, 1)))
    e = eigen(C, (d - k + 1):d)
    return Xc * reverse(e.vectors, dims=2)
end

@inline function _chunkbounds(N::Int, nt::Int, cid::Int)
    q, r = divrem(N, nt)
    len = q + ifelse(cid <= r, 1, 0)
    lo = (cid - 1) * q + min(cid - 1, r) + 1
    hi = lo + len - 1
    return lo, hi
end

function smooth_knn(
    d::AbstractVector{T};
    k::Int,
    local_connectivity::Real = 1.0,
    tol::Real = 1e-5,
    maxiter::Int = 64,
) where {T<:AbstractFloat}

    dc = sort(collect(@view d[1:k]))
    lc = T(local_connectivity)

    il = floor(Int, lc)
    fr = lc - T(il)

    rho =
        lc <= zero(T) ? zero(T) :
        il <= 0 ? (fr > zero(T) ? fr * dc[1] : zero(T)) :
        il >= k ? dc[k] :
        dc[il] + fr * (dc[min(il + 1, k)] - dc[il])

    target = log2(T(k))
    lo = T(1e-12)
    hi = max(maximum(dc) - rho, T(1e-3))
    sig = hi
    tolf = T(tol)

    for _ in 1:maxiter
        sig = T(0.5) * (lo + hi)
        s = zero(T)

        @inbounds for t in 1:k
            x = dc[t] - rho
            s += x > zero(T) ? exp(-x / sig) : one(T)
        end

        abs(s - target) < tolf && break

        if s > target
            hi = sig
        else
            lo = sig
        end
    end

    return rho, max(sig, T(1e-12))
end

function fuzzy_graph(
    X::Matrix{T},
    k::Int;
    local_connectivity::Real=1.0,
) where {T<:AbstractFloat}
    n, d = size(X)
    n > 1 || error("need at least 2 points")
    k = max(1, min(k, n - 1))

    data = permutedims(X)
    tree = d <= 15 ? KDTree(data) : BallTree(data)

    nbrs  = Matrix{Int}(undef, n, k)
    dists = Matrix{T}(undef, n, k)

    # let block: fresh bindings so the @threads closure does not box locals.
    let tree=tree, data=data, k=k, nbrs=nbrs, dists=dists
        Threads.@threads for i in 1:n
            idxs, d2s = knn(tree, view(data, :, i), k + 1, true)
            kk = 0
            @inbounds for t in 1:length(idxs)
                j = idxs[t]
                j == i && continue
                kk += 1
                nbrs[i, kk] = j
                dists[i, kk] = sqrt(T(d2s[t]))
                kk == k && break
            end
        end
    end

    rho = Vector{T}(undef, n)
    sig = Vector{T}(undef, n)
    @inbounds for i in 1:n
        r, s = smooth_knn(view(dists, i, :); k=k, local_connectivity=local_connectivity)
        rho[i] = T(r)
        sig[i] = T(s)
    end

    pdir = Matrix{T}(undef, n, k)
    @inbounds for i in 1:n, t in 1:k
        x = dists[i, t] - rho[i]
        pdir[i, t] = x > 0 ? exp(-x / sig[i]) : one(T)
    end

    edgekey(i, j) = (UInt64(min(i, j)) << 32) | UInt64(max(i, j))

    m = n * k
    ks = Vector{UInt64}(undef, m)
    vs = Vector{T}(undef, m)

    c = 0
    @inbounds for i in 1:n, t in 1:k
        c += 1
        ks[c] = edgekey(i, nbrs[i, t])
        vs[c] = pdir[i, t]
    end

    pm = sortperm(view(ks, 1:c))
    ks = ks[pm]
    vs = vs[pm]

    ei = Int[]
    ej = Int[]
    w  = T[]
    sizehint!(ei, c >>> 1)
    sizehint!(ej, c >>> 1)
    sizehint!(w,  c >>> 1)

    ptr = 1
    while ptr <= c
        key = ks[ptr]
        pij = vs[ptr]
        pji = zero(T)
        q = ptr + 1
        while q <= c && ks[q] == key
            pji += vs[q]
            q += 1
        end
        push!(ei, Int(key >> 32))
        push!(ej, Int(key & 0xffffffff))
        push!(w, pij + pji - pij * pji)
        ptr = q
    end

    return ei, ej, w
end

# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

# Immutable: all modifications are in-place on the Vector fields (e.g.
# E.sq[k] = val, fill!(E.prec, mu)).  No field is ever rebound, so a mutable
# struct would only add indirection for no benefit.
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
    return Edges{T}(n, s, d, copy(w), zeros(T, ne), zeros(T, n), zeros(T, ne))
end

# Immutable: only alpha_dir[p] = ... in-place writes; no field rebinding.
struct PCGRowGraph{T<:AbstractFloat}
    n::Int
    row_ptr::Vector{Int}
    col::Vector{Int}
    eidx::Vector{Int}
    alpha_dir::Vector{T}
end

# Immutable: r/z/p/Ap are mutated in-place; no field rebinding.
struct EdgePCGState{T<:AbstractFloat}
    r::Vector{T}
    z::Vector{T}
    p::Vector{T}
    Ap::Vector{T}
end

function EdgePCGState(::Type{T}, n2::Int) where {T<:AbstractFloat}
    EdgePCGState(
        zeros(T, n2),
        zeros(T, n2),
        zeros(T, n2),
        zeros(T, n2),
    )
end

function build_pcg_rowgraph(E::Edges{T}) where {T<:AbstractFloat}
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
    col      = Vector{Int}(undef, m)
    eidx     = Vector{Int}(undef, m)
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

    return PCGRowGraph{T}(n, row_ptr, col, eidx, alpha_dir)
end

function fill_alpha_dir!(
    G::PCGRowGraph{T},
    E::Edges{T};
) where {T<:AbstractFloat}
    @inbounds @simd for p in eachindex(G.eidx)
        G.alpha_dir[p] = E.alpha_cache[G.eidx[p]]
    end
    return G
end

struct AssembleWS{T<:AbstractFloat}
    prec_tls::Matrix{T}
    tls_qs::Vector{T}
    sort_buf::Vector{T}
end

function AssembleWS(::Type{T}, n::Int) where {T<:AbstractFloat}
    nt = Threads.nthreads()
    return AssembleWS{T}(zeros(T, nt, n), zeros(T, nt), Vector{T}(undef, n))
end

function update_sq_build_prec_and_alpha_parallel!(
    E::Edges{T},
    Y::Matrix{T},
    a::T,
    b::T,
    gamma::T,
    ws::AssembleWS{T};
    mu_rel::T = T(1e-2),
    mu_min::T = T(1e-10),
    mu_max::T = T(1e2),
    eps0::T = T(1e-4),
    d2_floor::T = T(1e-12),
) where {T<:AbstractFloat}

    Y1 = @view Y[:, 1]
    Y2 = @view Y[:, 2]

    n  = E.n
    ne = length(E.src)
    nt = Threads.nthreads()

    size(ws.prec_tls, 1) >= nt || error("ws.prec_tls has fewer rows than Threads.nthreads()")
    size(ws.prec_tls, 2) == n  || error("ws.prec_tls has wrong n")

    fill!(ws.prec_tls, zero(T))

    prec_tls = ws.prec_tls
    src = E.src
    dst = E.dst
    wt  = E.wt
    sq  = E.sq
    alpha_cache = E.alpha_cache

    Threads.@threads for cid in 1:nt
        lo, hi = _chunkbounds(ne, nt, cid)

        @inbounds for k in lo:hi
            i = src[k]
            j = dst[k]

            dx = Y1[i] - Y1[j]
            dy = Y2[i] - Y2[j]

            d_raw = dx * dx + dy * dy
            d = ifelse(d_raw < d2_floor, d2_floor, d_raw)
            tilded = d + eps0

            q = inv(one(T) + a * exp(b * log(d)))

            ak = T(2) * b * wt[k] * (one(T) - q + gamma * q) / tilded

            sq[k] = d_raw
            alpha_cache[k] = ak

            prec_tls[cid, i] += ak
            prec_tls[cid, j] += ak
        end
    end

    
    Threads.@threads for i in 1:n
        acc = zero(T)
        @inbounds for cid in 1:nt
            acc += prec_tls[cid, i]
        end
        E.prec[i] = acc
    end

    tmp = ws.sort_buf
    copyto!(tmp, E.prec)
    k = (n + 1) >>> 1
    medD = partialsort!(tmp, k)
    mu = clamp(mu_rel * medD, mu_min, mu_max)

    @inbounds @simd for i in 1:n
        E.prec[i] += mu
    end

    return E, mu, medD
end

@inline _edgekey_u64(i, j) = (UInt64(ifelse(i < j, i, j)) << 32) | UInt64(ifelse(i < j, j, i))

function _edges_from_exe_umap_graph(
    X::AbstractMatrix{T},
    k::Int,
    lc::Real;
    nthreads::Integer=0,
) where {T<:AbstractFloat}
    GraphBuilderRunner = _graphbuilder_module()

    g = GraphBuilderRunner.build_umap_graph_hnsw_exe(
        X;
        n_neighbors = k,
        nthreads = nthreads,
        local_connectivity = lc,
        set_op_mix_ratio = 1.0,
    )
    n       = g.n
    row_ptr = g.row_ptr
    col_ind = g.col_ind
    values  = g.values
    src = Int[]
    dst = Int[]
    wt  = T[]
    sizehint!(src, length(col_ind) >>> 1)
    sizehint!(dst, length(col_ind) >>> 1)
    sizehint!(wt,  length(values)  >>> 1)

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

    return Edges(n, src, dst, wt)
end

function _build_umap_edges(
    Xf::Matrix{T},
    k::Int,
    lc::Real,
    graph_backend::Symbol;
    graph_lib::Union{Nothing,AbstractString}=nothing,
    nthreads::Integer=0,
) where {T<:AbstractFloat}
    if graph_backend === :julia
        ei, ej, w = fuzzy_graph(Xf, k; local_connectivity=lc)
        return Edges(size(Xf, 1), ei, ej, w)
    elseif graph_backend === :exe_hnsw
        return _edges_from_exe_umap_graph(Xf, k, lc; nthreads=nthreads)
    else
        error("unsupported graph_backend: $graph_backend")
    end
end

function build_cg_edges_topk(E::Edges{T}, Kcg::Int; combine::Symbol=:max) where {T<:AbstractFloat}
    n  = E.n
    ne = length(E.src)
    Kcg > 0 || error("Kcg > 0")

    deg = zeros(Int, n)
    @inbounds for k in 1:ne
        deg[E.src[k]] += 1
        deg[E.dst[k]] += 1
    end

    ptr = Vector{Int}(undef, n + 1)
    ptr[1] = 1
    @inbounds for i in 1:n
        ptr[i + 1] = ptr[i] + deg[i]
    end

    m   = ptr[end] - 1
    nbr  = Vector{Int}(undef, m)
    wdir = Vector{T}(undef, m)
    cur  = copy(ptr[1:n])

    @inbounds for k in 1:ne
        i = E.src[k]
        j = E.dst[k]
        w = E.wt[k]
        p = cur[i]
        nbr[p]  = j
        wdir[p] = w
        cur[i]  = p + 1
        p = cur[j]
        nbr[p]  = i
        wdir[p] = w
        cur[j]  = p + 1
    end

    keys = UInt64[]
    vals = T[]
    sizehint!(keys, n * min(Kcg, 64))
    sizehint!(vals, n * min(Kcg, 64))
    tmp_j = Vector{Int}(undef, Kcg)
    tmp_w = Vector{T}(undef, Kcg)

    @inbounds for i in 1:n
        a = ptr[i]
        b = ptr[i + 1] - 1
        di = b - a + 1
        di <= 0 && continue
        kk = min(Kcg, di)
        for t in 1:kk
            tmp_j[t] = 0
            tmp_w[t] = -typemax(T)
        end
        minpos = 1
        minval = -typemax(T)
        for p in a:b
            j = nbr[p]
            w = wdir[p]
            if tmp_j[minpos] == 0
                tmp_j[minpos] = j
                tmp_w[minpos] = w
            elseif w > minval
                tmp_j[minpos] = j
                tmp_w[minpos] = w
            else
                continue
            end
            minpos = 1
            minval = tmp_w[1]
            for t in 2:kk
                if tmp_j[t] == 0
                    minpos = t
                    minval = -typemax(T)
                    break
                end
                wt = tmp_w[t]
                wt < minval && ((minval = wt); (minpos = t))
            end
        end
        for t in 1:kk
            j = tmp_j[t]
            j == 0 && continue
            push!(keys, _edgekey_u64(i, j))
            push!(vals, tmp_w[t])
        end
    end
    isempty(keys) && return Int[], Int[], T[]
    perm = sortperm(keys)
    keys = keys[perm]
    vals = vals[perm]
    ei = Int[]
    ej = Int[]
    w  = T[]
    @inbounds begin
        k0  = keys[1]
        acc = vals[1]
        cnt = 1
        for t in 2:length(keys)
            kt = keys[t]
            vt = vals[t]
            if kt == k0
                combine === :max && (acc = max(acc, vt))
                combine === :avg && ((acc += vt); (cnt += 1))
                combine === :sum && (acc = acc + vt - acc * vt)
            else
                push!(ei, Int(k0 >> 32))
                push!(ej, Int(k0 & 0xffffffff))
                push!(w, combine === :avg ? acc / T(cnt) : acc)
                k0  = kt
                acc = vt
                cnt = 1
            end
        end
        push!(ei, Int(k0 >> 32))
        push!(ej, Int(k0 & 0xffffffff))
        push!(w, combine === :avg ? acc / T(cnt) : acc)
    end

    return ei, ej, w
end

# =========================
# persistent row graph for attractive / q_att
# =========================
struct RowGraph{T}
    row_ptr::Vector{Int}
    col::Vector{Int}
    eidx::Vector{Int}     # directed entry -> undirected edge index
    wt_adj::Vector{T}
    cdir::Vector{T}       # directed coefficient cache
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
    m      = row_ptr[end] - 1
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
        col[p]    = j
        eidx[p]   = k
        wt_adj[p] = w
        cur[i]    = p + 1
        p = cur[j]
        col[p]    = i
        eidx[p]   = k
        wt_adj[p] = w
        cur[j]    = p + 1
    end
    return RowGraph{T}(row_ptr, col, eidx, wt_adj, cdir)
end

function attractive_grad_rowwise!(
    grad::Matrix{T},
    RG::RowGraph{T},
    E::Edges{T},
    Y::Matrix{T},
    a::T,
    b::T,
    gamma::T;
    eps0::T = T(1e-3),
    d2_floor::T = T(1e-12),
) where {T<:AbstractFloat}

    n      = size(Y, 1)
    row_ptr = RG.row_ptr
    col     = RG.col
    eidx    = RG.eidx
    wt_adj  = RG.wt_adj
    cdir    = RG.cdir
    Y1 = @view Y[:, 1]
    Y2 = @view Y[:, 2]
    G1 = @view grad[:, 1]
    G2 = @view grad[:, 2]
    cscale = T(2) * b
    bm1    = b - one(T)

    # let block: the closure captures fresh stack-local bindings rather than
    # boxing the outer-scope variables it would otherwise close over.
    let row_ptr=row_ptr, col=col, eidx=eidx, wt_adj=wt_adj, cdir=cdir,
            Y1=Y1, Y2=Y2, G1=G1, G2=G2,
            cscale=cscale, bm1=bm1,
            a=a, b=b, gamma=gamma, eps0=eps0, d2_floor=d2_floor, E=E
        Threads.@threads for i in 1:n
            @inbounds begin
                yi0 = Y1[i]
                yi1 = Y2[i]
                gi0 = zero(T)
                gi1 = zero(T)
                for pp in row_ptr[i]:(row_ptr[i + 1] - 1)
                    j = col[pp]
                    k = eidx[pp]
                    dx = yi0 - Y1[j]
                    dy = yi1 - Y2[j]
                    s_raw = dx * dx + dy * dy
                    if i < j
                        E.sq[k] = s_raw
                    end
                    sf = ifelse(s_raw < d2_floor, d2_floor, s_raw)
                    sf_bm1 = exp(bm1 * log(sf))
                    sf_b   = sf_bm1 * sf
                    q = inv(one(T) + a * sf_b)
                    c = cscale * wt_adj[pp] * q * (a * sf_bm1 + gamma / (s_raw + eps0))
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
    @inbounds @simd for i in 1:n
        v[2i - 1] -= mx
        v[2i]     -= my
    end
    return v
end

function apply_diag_prec!(
    z::Vector{T},
    r::Vector{T},
    E::Edges{T};
    to::Union{Nothing,TimerOutput}=nothing,
) where {T<:AbstractFloat}
    prec = E.prec
    tiny = T(1e-30)
    n    = E.n
    @_timeit to "iter:PCG:apply_prec" begin
        @inbounds @simd for i in 1:n
            invp = inv(max(prec[i], tiny))
            z[2i - 1] = invp * r[2i - 1]
            z[2i]     = invp * r[2i]
        end
    end
    return z
end

@inline function update_p_vec!(
    p::Vector{T},
    z::Vector{T},
    β::T,
) where {T<:AbstractFloat}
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

function spmv_csr!(
    y::Vector{T},
    x::Vector{T},
    G::PCGRowGraph{T},
    prec::Vector{T},
) where {T<:AbstractFloat}
    n         = G.n
    row_ptr   = G.row_ptr
    col       = G.col
    alpha_dir = G.alpha_dir

    # let block: fresh bindings prevent boxing in the threaded closure.
    let n=n, row_ptr=row_ptr, col=col, alpha_dir=alpha_dir, x=x, y=y, prec=prec
        Threads.@threads for i in 1:n
            @inbounds begin
                xi0 = x[2i - 1]
                xi1 = x[2i]
                yi0 = prec[i] * xi0
                yi1 = prec[i] * xi1
                for p in row_ptr[i]:(row_ptr[i + 1] - 1)
                    j = col[p]
                    ak = alpha_dir[p]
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


function pcg_solve!(
    x::Vector{T},
    G::PCGRowGraph{T},
    E::Edges{T},
    rhs::Vector{T},
    mu::T;
    state::EdgePCGState{T},
    reltol::T=T(1e-2),
    maxiter::Int=50,
    initially_zero::Bool=true,
) where {T<:AbstractFloat}

    r  = state.r
    z  = state.z
    p  = state.p
    Ap = state.Ap
    n2 = length(rhs)
    n  = n2 >>> 1
    prec = E.prec
    tiny = T(1e-30)
    if initially_zero
        fill!(x, zero(T))
        copy_vec!(r, rhs)
    else
        project_out_translation!(x)
        spmv_csr!(Ap, x, G, E.prec)
        @inbounds @simd for i in 1:n2
            r[i] = rhs[i] - Ap[i]
        end
    end
    project_out_translation!(r)
    rhsn2 = dot_vec(rhs, rhs)
    tol2  = (reltol * sqrt(max(rhsn2, tiny)))^2
    rn2   = dot_vec(r, r)
    if rn2 <= tol2
        project_out_translation!(x)
        return x
    end
    # apply_prec + dot(r,z) + copy p=z
    rz = _prec_dotrz_copyp!(z, p, r, prec, n, tiny)
    project_out_translation!(p)

    if !(isfinite(rz) && rz > zero(T))
        project_out_translation!(x)
        return x
    end
    for it in 1:maxiter
        spmv_csr!(Ap, p, G, E.prec)
        pAp = dot_vec(p, Ap)
        !(isfinite(pAp) && pAp > zero(T)) && break
        α   = rz / pAp
        rn2 = axpy_residual!(x, r, α, p, Ap)
        rn2 <= tol2 && break
        apply_diag_prec!(z, r, E; to=nothing)
        rz_new = dot_vec(r, z)
        !(isfinite(rz_new) && rz_new > zero(T)) && break
        β  = rz_new / max(rz, T(1e-30))
        rz = rz_new
        update_p_vec!(p, z, β)
        project_out_translation!(p)
    end
    project_out_translation!(x)
    return x
end


# apply_prec + dot(r,z) + copy p=z
@inline function _prec_dotrz_copyp!(
    z::Vector{T}, p::Vector{T}, r::Vector{T},
    prec::Vector{T}, n::Int, tiny::T,
) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds for i in 1:n
        invp = inv(max(prec[i], tiny))
        z1 = invp * r[2i - 1]
        z2 = invp * r[2i]
        z[2i - 1] = z1
        z[2i]     = z2
        p[2i - 1] = z1
        p[2i]     = z2
        s += r[2i - 1] * z1 + r[2i] * z2
    end
    return s
end

# ===== FFT / repulsive / clip =====

# Immutable: all Vector contents are mutated in-place (wc1[idx] += ...,
# mark[idx] = ..., touched[k] = ...).  The only scalar that changes is
# n_touched, which we wrap in a Ref{Int} so no field binding ever changes.
# When P2 changes, _resize_scratch! allocates a brand-new FFTScatterScratch and
# stores it in the parent Vector — that is an in-place write to the container,
# not a rebinding of this struct's fields.
mutable struct FFTScatterScratch{T<:AbstractFloat}
    wc1::Vector{T}
    wc2::Vector{T}
    wc3::Vector{T}
    touched::Vector{Int}
    n_touched::Int
    mark::Vector{UInt8}
    lw::Vector{T}
    lw2::Vector{T}
end

# FFTCache legitimately requires mutable struct: _fft_rebuild_buffers! rebinds
# many array and scalar fields (fi, fc, fr, pfwd, pinv, wc1…phi3, M, P, …)
# whenever the grid size changes.
mutable struct FFTCache{T<:AbstractFloat}
    n::Int
    n_interp::Int
    min_num_intervals::Int
    target_box_width::T
    M::Int
    P::Int
    lo::T
    hi::T
    box_width::T
    x_tilde::Vector{T}
    fft_kernel::Matrix{Complex{T}}
    wc1::Vector{T}
    wc2::Vector{T}
    wc3::Vector{T}
    phi1::Vector{T}
    phi2::Vector{T}
    phi3::Vector{T}
    fi::Matrix{T}
    fc::Matrix{Complex{T}}
    fr::Matrix{T}
    pfwd::Any
    pinv::Any
    spc::Vector{T}
    lag_denom_inv::Vector{T}
    cache_M::Int
    cache_lo::T
    cache_hi::T
    ka::T
    kb::T
    keps0::T
    kd2f::T
    scratch::Vector{FFTScatterScratch{T}}
end

# Helper so that scratch construction is not duplicated across callsites.
@inline function _make_scratch(::Type{T}, P2::Int, nip::Int) where {T<:AbstractFloat}
    FFTScatterScratch{T}(
        zeros(T, P2),
        zeros(T, P2),
        zeros(T, P2),
        Vector{Int}(undef, P2),
        0,
        zeros(UInt8, P2),
        zeros(T, nip),
        zeros(T, nip),
    )
end

function FFTCache(
    ::Type{T},
    n::Int;
    nip::Int = 3,
    target_box_width::Real = 0.05,
    min_num_intervals::Int = 50,
    a::Real = 1.577,
    b::Real = 0.895,
    eps0::Real = 1e-3,
    d2_floor::Real = 1e-12,
) where {T<:AbstractFloat}
    M0  = Int(min_num_intervals)
    P0  = nip * M0
    nf0 = 2 * P0
    nc0 = (nf0 >>> 1) + 1

    fi0 = zeros(T, nf0, nf0)
    fc0 = zeros(Complex{T}, nc0, nf0)

    spc  = [T((k - 0.5) / nip) for k in 1:nip]
    dinv = zeros(T, nip)
    @inbounds for i in 1:nip
        d  = one(T)
        si = spc[i]
        for j in 1:nip
            j == i && continue
            d *= (si - spc[j])
        end
        dinv[i] = inv(d)
    end

    P2 = P0 * P0
    # Use Threads.nthreads() so scratch slots align 1-to-1 with the contiguous
    # chunk indices produced by ChunkSplitters — threadid() is unsafe when
    # interactive threads are present and may not start at 1.
    nt      = Threads.nthreads()
    scratch = [_make_scratch(T, P2, nip) for _ in 1:nt]

    return FFTCache{T}(
        n, nip, min_num_intervals, T(target_box_width),
        M0, P0, zero(T), one(T), inv(T(M0)), zeros(T, P0),
        zeros(Complex{T}, nc0, nf0),
        zeros(T, P2), zeros(T, P2), zeros(T, P2),
        zeros(T, P2), zeros(T, P2), zeros(T, P2),
        fi0, fc0, zeros(T, nf0, nf0),
        plan_rfft(fi0),
        plan_irfft(fc0, nf0),
        spc, dinv,
        -1, T(NaN), T(NaN),
        T(a), T(b), T(eps0), T(d2_floor),
        scratch,
    )
end

# function _fft_compute_M(lo::T, hi::T, ipi::T, min_M::Int) where {T<:AbstractFloat}
#     M_raw = max(min_M, floor(Int, (hi - lo) / max(ipi, T(1e-12))))
#     for a in (25, 36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96, 100, 110, 120, 130, 140, 150, 175, 200, 225, 250, 275, 300, 350, 400, 450, 500)
#         a >= M_raw && return a
#     end
#     return M_raw
# end

const _FFT_M_CANDIDATES = (
    25, 36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96,
    100, 110, 120, 130, 140, 150, 175, 200,
    225, 250, 275, 300, 350, 400, 450, 500,
    600, 700, 800, 900, 1000, 1200, 1400, 1600,
    1800, 2000, 2400, 2800, 3200
)

@inline function _pick_fft_M(Mraw::Int)
    for M in _FFT_M_CANDIDATES
        M >= Mraw && return M
    end
    return Mraw
end

function _fft_compute_M(lo::T, hi::T, target_box_width::T, min_M::Int) where {T<:AbstractFloat}
    width = max(hi - lo, T(1e-6))
    Mraw = ceil(Int, width / max(target_box_width, T(1e-12)))
    return _pick_fft_M(max(min_M, Mraw))
end

function _resize_scratch!(fc::FFTCache{T}, P2::Int) where {T<:AbstractFloat}
    nt  = Threads.nthreads()
    nip = fc.n_interp

    # Grow the scratch vector if more threads have appeared.
    if length(fc.scratch) < nt
        append!(fc.scratch, [_make_scratch(T, P2, nip) for _ in (length(fc.scratch) + 1):nt])
    end

    # Replace any scratch whose buffer size no longer matches.
    # FFTScatterScratch is immutable, so we allocate a new object rather than
    # rebinding its fields.  The old object is reclaimed by GC.
    # nip is fixed at construction, so lw / lw2 never need resizing.
    for t in 1:nt
        if length(fc.scratch[t].wc1) != P2
            fc.scratch[t] = _make_scratch(T, P2, nip)
        end
    end
end

function _fft_rebuild_buffers!(fc::FFTCache{T}, M::Int) where {T<:AbstractFloat}
    nip = fc.n_interp
    P   = nip * M
    P2  = P * P
    nf  = 2 * P
    nc  = (nf >>> 1) + 1

    fc.M = M
    fc.P = P

    fc.wc1  = zeros(T, P2)
    fc.wc2  = zeros(T, P2)
    fc.wc3  = zeros(T, P2)
    fc.phi1 = zeros(T, P2)
    fc.phi2 = zeros(T, P2)
    fc.phi3 = zeros(T, P2)

    fc.fi = zeros(T, nf, nf)
    fc.fc = zeros(Complex{T}, nc, nf)
    fc.fr = zeros(T, nf, nf)
    fc.pfwd = plan_rfft(fc.fi)
    fc.pinv = plan_irfft(fc.fc, nf)
    fc.x_tilde = zeros(T, P)

    fc.spc = [T((k - 0.5) / nip) for k in 1:nip]
    resize!(fc.lag_denom_inv, nip)
    @inbounds for i in 1:nip
        d  = one(T)
        si = fc.spc[i]
        for j in 1:nip
            j == i && continue
            d *= (si - fc.spc[j])
        end
        fc.lag_denom_inv[i] = inv(d)
    end

    fc.fft_kernel = zeros(Complex{T}, nc, nf)
    fc.cache_M    = M
    fc.cache_lo   = T(NaN)
    fc.cache_hi   = T(NaN)

    _resize_scratch!(fc, P2)
    return fc
end

@inline function _lagrange_w3!(
    out::Vector{T},
    x::T,
    spc::Vector{T},
    dinv::Vector{T},
) where {T<:AbstractFloat}
    s1 = spc[1]
    s2 = spc[2]
    s3 = spc[3]
    out[1] = (x - s2) * (x - s3) * dinv[1]
    out[2] = (x - s1) * (x - s3) * dinv[2]
    out[3] = (x - s1) * (x - s2) * dinv[3]
    return out
end

@inline function _lagrange_w_generic!(
    out::Vector{T},
    x::T,
    spc::Vector{T},
    dinv::Vector{T},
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

@inline function _lagrange_w!(
    out::Vector{T},
    x::T,
    spc::Vector{T},
    dinv::Vector{T},
    nip::Int,
) where {T<:AbstractFloat}
    if nip == 3
        return _lagrange_w3!(out, x, spc, dinv)
    else
        return _lagrange_w_generic!(out, x, spc, dinv, nip)
    end
end

@inline _flat_idx(r::Int, c::Int, P::Int) = r + (c - 1) * P

function _fft_update_bounds!(fc::FFTCache{T}, lo::T, hi::T) where {T<:AbstractFloat}
    M   = fc.M
    nip = fc.n_interp
    P   = fc.P
    bw  = (hi - lo) / T(M)
    hr  = bw / T(nip)

    @inbounds for k in 1:P
        fc.x_tilde[k] = lo + hr / T(2) + T(k - 1) * hr
    end

    fill!(fc.fi, zero(T))
    xt  = fc.x_tilde
    aa  = fc.ka
    bb  = fc.kb
    e0  = fc.keps0
    d2f = fc.kd2f

    @inbounds for i in 0:(P - 1)
        di  = xt[1] - xt[i + 1]
        di2 = di * di
        for j in 0:(P - 1)
            dj = xt[1] - xt[j + 1]
            r2 = di2 + dj * dj
            K  = umap_rep_kernel(r2, aa, bb, e0, d2f)
            fc.fi[P + i + 1, P + j + 1] = K
            i > 0 && (fc.fi[P - i + 1, P + j + 1] = K)
            j > 0 && (fc.fi[P + i + 1, P - j + 1] = K)
            (i > 0 && j > 0) && (fc.fi[P - i + 1, P - j + 1] = K)
        end
    end
    FFTW.mul!(fc.fc, fc.pfwd, fc.fi)
    copyto!(fc.fft_kernel, fc.fc)
    fc.box_width = bw
    fc.lo        = lo
    fc.hi        = hi
    fc.cache_lo  = lo
    fc.cache_hi  = hi
    return fc
end

function _reduce_thread_buffers!(fc::FFTCache{T}) where {T<:AbstractFloat}
    fill!(fc.wc1, zero(T))
    fill!(fc.wc2, zero(T))
    fill!(fc.wc3, zero(T))

    @inbounds for s in fc.scratch
        ntouch = s.n_touched

        for t in 1:ntouch
            idx = s.touched[t]
            fc.wc1[idx] += s.wc1[idx]
            fc.wc2[idx] += s.wc2[idx]
            fc.wc3[idx] += s.wc3[idx]
            s.wc1[idx] = zero(T)
            s.wc2[idx] = zero(T)
            s.wc3[idx] = zero(T)
            s.mark[idx] = 0x00
        end
        s.n_touched = 0
    end

    return fc
end

# Each task owns an exclusive scratch slot indexed by ichunk (1-based,
# contiguous — guaranteed by ChunkSplitters, unlike threadid()).
# The let block gives the closure fresh, non-boxed bindings for the scalar and
# array fields extracted from the mutable FFTCache before the loop.
function _fft_scatter!(fc::FFTCache{T}, xs, ys) where {T<:AbstractFloat}
    N       = length(xs)
    M       = fc.M
    P       = fc.P
    nip     = fc.n_interp
    bw      = fc.box_width
    lo      = fc.lo
    spc     = fc.spc
    dinv    = fc.lag_denom_inv
    nt      = Threads.nthreads()
    scratch = fc.scratch

    let M=M, P=P, nip=nip, bw=bw, lo=lo, spc=spc, dinv=dinv,
        scratch=scratch, xs=xs, ys=ys, N=N, nt=nt
        Threads.@threads for cid in 1:nt
            s = scratch[cid]
            lo_i, hi_i = _chunkbounds(N, nt, cid)
            @inbounds for i in lo_i:hi_i
                xi = xs[i]
                yi = ys[i]
                (!isfinite(xi) || !isfinite(yi)) && continue
                bxi = clamp(floor(Int, (xi - lo) / bw), 0, M - 1)
                byi = clamp(floor(Int, (yi - lo) / bw), 0, M - 1)
                xib = clamp((xi - (lo + T(bxi) * bw)) / bw, zero(T), one(T))
                yib = clamp((yi - (lo + T(byi) * bw)) / bw, zero(T), one(T))
                _lagrange_w!(s.lw,  xib, spc, dinv, nip)
                _lagrange_w!(s.lw2, yib, spc, dinv, nip)
                @inbounds for ii in 1:nip
                    r = bxi * nip + ii
                    lwii = s.lw[ii]
                    for jj in 1:nip
                        c = byi * nip + jj
                        idx = _flat_idx(r, c, P)
                        if s.mark[idx] == 0x00
                            s.mark[idx] = 0x01
                            ntouch = s.n_touched + 1
                            s.n_touched = ntouch
                            s.touched[ntouch] = idx
                        end
                        w = lwii * s.lw2[jj]
                        s.wc1[idx] += w * xi
                        s.wc2[idx] += w * yi
                        s.wc3[idx] += w
                    end
                end
            end
        end
    end
    _reduce_thread_buffers!(fc)
    return fc
end

function _fft_copy_channel_to_fi!(fi::Matrix{T}, buf::Vector{T}, P::Int) where {T<:AbstractFloat}
    fill!(fi, zero(T))
    @inbounds for c in 1:P, r in 1:P
        fi[r, c] = buf[_flat_idx(r, c, P)]
    end
    return fi
end

function _fft_copy_fr_to_channel!(buf::Vector{T}, fr::Matrix{T}, P::Int) where {T<:AbstractFloat}
    @inbounds for c in 1:P, r in 1:P
        buf[_flat_idx(r, c, P)] = fr[P + r, P + c]
    end
    return buf
end

function _fft_convolve_one!(fc::FFTCache{T}, wc::Vector{T}, phi::Vector{T}) where {T<:AbstractFloat}
    P = fc.P
    _fft_copy_channel_to_fi!(fc.fi, wc, P)
    FFTW.mul!(fc.fc, fc.pfwd, fc.fi)
    @inbounds @simd for k in eachindex(fc.fc)
        fc.fc[k] *= fc.fft_kernel[k]
    end
    FFTW.mul!(fc.fr, fc.pinv, fc.fc)
    _fft_copy_fr_to_channel!(phi, fc.fr, P)
    return phi
end

function _fft_convolve!(fc::FFTCache{T}) where {T<:AbstractFloat}
    _fft_convolve_one!(fc, fc.wc1, fc.phi1)
    _fft_convolve_one!(fc, fc.wc2, fc.phi2)
    _fft_convolve_one!(fc, fc.wc3, fc.phi3)
    return fc
end

# phi1/phi2/phi3 are read-only here.  G[i,:] writes are non-overlapping across
# chunks (each point index i belongs to exactly one chunk).
# let block prevents boxing of mutable FFTCache field extractions.
function _fft_gather!(G::Matrix{T}, fc::FFTCache{T}, xs, ys, gamma::T, b::T) where {T<:AbstractFloat}
    N       = length(xs)
    M       = fc.M
    P       = fc.P
    nip     = fc.n_interp
    bw      = fc.box_width
    lo      = fc.lo
    coeff   = -T(2) * b * gamma
    spc     = fc.spc
    dinv    = fc.lag_denom_inv
    phi1    = fc.phi1
    phi2    = fc.phi2
    phi3    = fc.phi3
    nt      = Threads.nthreads()
    scratch = fc.scratch
    fill!(G, zero(T))

    let M=M, P=P, nip=nip, bw=bw, lo=lo, coeff=coeff,
        spc=spc, dinv=dinv, phi1=phi1, phi2=phi2, phi3=phi3,
        scratch=scratch, xs=xs, ys=ys, G=G, N=N, nt=nt
        Threads.@threads for cid in 1:nt
            s = scratch[cid]
            lo_i, hi_i = _chunkbounds(N, nt, cid)
            @inbounds for i in lo_i:hi_i
                xi = xs[i]
                yi = ys[i]
                (!isfinite(xi) || !isfinite(yi)) && continue
                bxi = clamp(floor(Int, (xi - lo) / bw), 0, M - 1)
                byi = clamp(floor(Int, (yi - lo) / bw), 0, M - 1)
                xib = clamp((xi - (lo + T(bxi) * bw)) / bw, zero(T), one(T))
                yib = clamp((yi - (lo + T(byi) * bw)) / bw, zero(T), one(T))
                _lagrange_w!(s.lw,  xib, spc, dinv, nip)
                _lagrange_w!(s.lw2, yib, spc, dinv, nip)
                p1 = zero(T)
                p2 = zero(T)
                p3 = zero(T)
                @inbounds for ii in 1:nip
                    r = bxi * nip + ii
                    lwii = s.lw[ii]
                    for jj in 1:nip
                        c = byi * nip + jj
                        idx = _flat_idx(r, c, P)
                        w = lwii * s.lw2[jj]
                        p1 += w * phi1[idx]
                        p2 += w * phi2[idx]
                        p3 += w * phi3[idx]
                    end
                end
                G[i, 1] = coeff * (xi * p3 - p1)
                G[i, 2] = coeff * (yi * p3 - p2)
            end
        end
    end
    return G
end

function _fft_expand_bounds!(
    fc::FFTCache{T},
    Y::Matrix{T};
    pad_frac::T = T(0.10),
    min_width::T = T(1e-4),
) where {T<:AbstractFloat}

    xs = @view Y[:, 1]
    ys = @view Y[:, 2]

    xmin, xmax = extrema(xs)
    ymin, ymax = extrema(ys)

    mn_new = min(xmin, ymin)
    mx_new = max(xmax, ymax)

    if !isfinite(mn_new) || !isfinite(mx_new)
        mn_new = -one(T)
        mx_new =  one(T)
    end

    width_new = max(mx_new - mn_new, min_width)

    if !isfinite(fc.cache_lo) || !isfinite(fc.cache_hi)
        pad = pad_frac * width_new
        return mn_new - pad, mx_new + pad, true
    end

    if mn_new >= fc.cache_lo && mx_new <= fc.cache_hi
        return fc.cache_lo, fc.cache_hi, false
    end

    lo0 = min(fc.cache_lo, mn_new)
    hi0 = max(fc.cache_hi, mx_new)

    width = max(hi0 - lo0, min_width)
    pad = pad_frac * width

    return lo0 - pad, hi0 + pad, true
end

function repulsive_fft!(
    fc::FFTCache{T},
    G::Matrix{T},
    Y::Matrix{T},
    a::T,
    b::T,
    gamma::T;
    eps0::T = T(1e-3),
    d2_floor::T = T(1e-12),
    pad_frac::T = T(0.10),
) where {T<:AbstractFloat}

    xs = @view Y[:, 1]
    ys = @view Y[:, 2]

    fc.ka    = a
    fc.kb    = b
    fc.keps0 = eps0
    fc.kd2f  = d2_floor

    lo_new, hi_new, need_expand = _fft_expand_bounds!(
        fc,
        Y;
        pad_frac = pad_frac,
    )

    if !isfinite(fc.cache_lo) || !isfinite(fc.cache_hi) || need_expand
        M_needed = _fft_compute_M(
            lo_new,
            hi_new,
            fc.target_box_width,
            fc.min_num_intervals,
        )

        fc.cache_M > 0 && (M_needed = max(M_needed, fc.cache_M))

        if fc.cache_M != M_needed
            _fft_rebuild_buffers!(fc, M_needed)
        end

        _fft_update_bounds!(fc, lo_new, hi_new)
        fc.cache_M = M_needed
    end

    _fft_scatter!(fc, xs, ys)
    _fft_convolve!(fc)
    _fft_gather!(G, fc, xs, ys, gamma, b)

    return G
end


function repulsive_fft_fixedgrid!(
    fc::FFTCache{T},
    G::Matrix{T},
    Y::Matrix{T},
    gamma::T,
    b::T,
) where {T<:AbstractFloat}
    xs = view(Y, :, 1)
    ys = view(Y, :, 2)
    _fft_scatter!(fc, xs, ys)
    _fft_convolve!(fc)
    _fft_gather!(G, fc, xs, ys, gamma, b)
    return G
end

# Immutable: norms and work are only ever mutated in-place; no field rebinding.
struct ClipWS{T<:AbstractFloat}
    norms::Vector{T}
    work::Vector{T}
end

ClipWS(::Type{T}, n::Int) where {T<:AbstractFloat} = ClipWS(Vector{T}(undef, n), Vector{T}(undef, n))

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
    q::T=T(0.99),
    mult::T=T(1.5),
    cap::T=T(Inf),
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

function linesearch!(
    gvec::Vector{T},
    delta::Vector{T},
    E::Edges{T},
    Y::Matrix{T},
    Grep0::Matrix{T},
    Grep1::Matrix{T},
    Ytmp::Matrix{T},
    a::T,
    b::T,
    gamma::T,
    mu::T,
    fft::FFTCache{T},
    tls_qs::Vector{T};
    amax::T = T(10),
    eps0::T = T(1e-3),
    d2_floor::T = T(1e-12),
) where {T<:AbstractFloat}
    n   = size(Y, 1)
    ne  = length(E.src)
    gTd = dot(gvec, delta)
    Y1  = @view Y[:, 1]
    Y2  = @view Y[:, 2]

    # tls_qs indexed by ichunk (1-based, contiguous from ChunkSplitters).
    nt     = Threads.nthreads()
    fill!(tls_qs, zero(T))

    # let block: fresh bindings so the closure does not box outer-scope locals.
    let a=a, b=b, eps0=eps0, d2_floor=d2_floor,
        Y1=Y1, Y2=Y2, delta=delta, E=E, tls_qs=tls_qs, gamma=gamma,
        ne=ne, nt=nt

        Threads.@threads for cid in 1:nt
            local_qs = zero(T)

            lo_k, hi_k = _chunkbounds(ne, nt, cid)
            
            @inbounds for k in lo_k:hi_k
                i = E.src[k]
                j = E.dst[k]
                w = E.wt[k]
                s = max(E.sq[k], d2_floor)          # d_ij
                q = inv(one(T) + a * exp(b * log(s)))
                td = s + eps0                       # \tilde d_ij
                inv_s  = inv(s)
                inv_td = inv(td)
                dx = Y1[i] - Y1[j]
                dy = Y2[i] - Y2[j]
                d1 = delta[2i - 1] - delta[2j - 1]
                d2 = delta[2i]     - delta[2j]
                normd2 = d1 * d1 + d2 * d2
                inner  = dx * d1 + dy * d2
                omq = (one(T) - q)
                omq1 = omq + gamma*q
                local_qs +=
                    (T(2) * b * w * omq1 * inv_td) * normd2 +
                    (T(4) * b * b * q * w * omq * inv_s * inv_td) * inner * inner
            end
            
            tls_qs[cid] = local_qs
        end
    end

    qs    = sum(tls_qs)
    q_mu  = mu * dot(delta, delta)
    q_rep = zero(T)
    h     = zero(T)
    if abs(gamma) > T(1e-30)
        maxd = zero(T)
        @inbounds for i in 1:n
            r    = hypot(delta[2i - 1], delta[2i])
            maxd = max(maxd, r)
        end
        maxd = max(maxd, eps(T))
        xr   = extrema(@view Y[:, 1])
        yr   = extrema(@view Y[:, 2])
        bbox = max(max(xr[2] - xr[1], yr[2] - yr[1]), T(1e-6))
        h    = max(T(1e-3) * bbox / maxd, T(1e-5))
        @inbounds for i in 1:n
            Ytmp[i, 1] = Y[i, 1] + h * delta[2i - 1]
            Ytmp[i, 2] = Y[i, 2] + h * delta[2i]
        end
        repulsive_fft_fixedgrid!(fft, Grep1, Ytmp, gamma, b)
        ih = inv(h)
        @inbounds for i in 1:n
            q_rep += delta[2i - 1] * (Grep1[i, 1] - Grep0[i, 1]) * ih +
                     delta[2i]     * (Grep1[i, 2] - Grep0[i, 2]) * ih
        end
    end
    
    dTHd_raw = qs + q_rep + q_mu
    base = qs + q_mu
    qrep_pos = isfinite(q_rep) ? max(q_rep, zero(T)) : zero(T)
    dTHd_step = base + qrep_pos
    
    
    α = if isfinite(gTd) && gTd < zero(T) &&
           isfinite(dTHd_step) && dTHd_step > zero(T)
        clamp(-gTd / dTHd_step, zero(T), amax)
    else
        zero(T)
    end

    # final geometric trust-region cap
    maxd2 = zero(T)
    @inbounds for i in 1:n
        r = hypot(delta[2i - 1], delta[2i])
        maxd2 = max(maxd2, r)
    end

    xr2 = extrema(@view Y[:, 1])
    yr2 = extrema(@view Y[:, 2])
    bbox2 = max(max(xr2[2] - xr2[1], yr2[2] - yr2[1]), T(1e-6))

    alpha_geom = T(2) * bbox2 / max(maxd2, eps(T))
    α = min(α, alpha_geom)

    return α, (
        gTd       = gTd,
        dTHd      = dTHd_raw,
        dTHd_step = dTHd_step,
        qs        = qs,
        qd        = q_rep,
        h         = h,
    )
end

function build_umap_graph(
    X::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat}=Float32,
    k::Int=15,
    lc::Real=1.0,
    graph_backend::Symbol=:julia,
    graph_lib::Union{Nothing,AbstractString}=nothing,
    graph_nthreads::Integer=0,
    verbose::Bool=true,
)
    Xf = Matrix{T}(X)
    n, d = size(Xf)
    verbose && @printf(
        "Building UMAP graph: n=%d d=%d k=%d T=%s backend=%s\n",
        n, d, k, string(T), String(graph_backend),
    )
    E = _build_umap_edges(
        Xf,
        k,
        lc,
        graph_backend;
        graph_lib=graph_lib,
        nthreads=graph_nthreads,
    )
    verbose && @printf("Graph built: edges=%d\n", length(E.src))
    return E
end

function spectral_embedding(
    E::Edges{T};
    ndim::Int = 2,
    scale::Real = 10.0,
    noise::Real = 1e-4,
    seed::Union{Nothing,Int} = nothing,
    eig_tol::Real = sqrt(eps(T)),
    eig_maxiter::Int = 3000,
) where {T<:AbstractFloat}

    ndim == 2 || throw(
        ArgumentError("UMAPNewton currently supports only ndim=2.")
    )

    n = E.n

    n > ndim || throw(
        ArgumentError("spectral initialization requires n > ndim")
    )

    ne = length(E.src)

    ne > 0 || throw(
        ArgumentError("spectral initialization requires at least one edge")
    )

    I = Vector{Int}(undef, 2ne)
    J = Vector{Int}(undef, 2ne)
    V = Vector{T}(undef, 2ne)

    @inbounds for k in 1:ne
        i = E.src[k]
        j = E.dst[k]
        w = E.wt[k]

        I[2k - 1] = i
        J[2k - 1] = j
        V[2k - 1] = w

        I[2k] = j
        J[2k] = i
        V[2k] = w
    end

    W = sparse(I, J, V, n, n)

    degree = vec(sum(W; dims=2))
    dinvsqrt = similar(degree)

    @inbounds for i in 1:n
        di = degree[i]

        dinvsqrt[i] =
            isfinite(di) && di > zero(T) ?
            inv(sqrt(di)) :
            zero(T)
    end

    rows  = rowvals(W)
    valsW = nonzeros(W)

    @inbounds for j in 1:n
        dj = dinvsqrt[j]

        for p in nzrange(W, j)
            i = rows[p]
            valsW[p] *= dinvsqrt[i] * dj
        end
    end

    vals, vecs, nconv, _, _, _ = Arpack.eigs(
        Symmetric(W);
        nev = ndim + 1,
        which = :LR,
        tol = T(eig_tol),
        maxiter = eig_maxiter,
    )

    nconv >= ndim + 1 || error(
        "Spectral eigensolver converged only $nconv eigenpairs"
    )

    perm = sortperm(real.(vals); rev=true)
    Y = Matrix{T}(real.(vecs[:, perm[2:(ndim + 1)]]))

    @inbounds for j in 1:ndim
        _, idx = findmax(abs, view(Y, :, j))

        if Y[idx, j] < zero(T)
            @views Y[:, j] .*= -one(T)
        end
    end

    center!(Y)

    ymax = maximum(abs, Y)

    if isfinite(ymax) && ymax > zero(T)
        Y .*= T(scale) / ymax
    end

    noisef = T(noise)

    if noisef > zero(T)
        rng = seed === nothing ?
              Random.default_rng() :
              Random.MersenneTwister(seed)

        Y .+= noisef .* randn(rng, T, n, ndim)
        center!(Y)
    end

    all(isfinite, Y) || error(
        "Spectral initialization produced NaN or Inf"
    )

    return Y
end

function initialize_embedding(
    Xf::Matrix{T},
    E::Edges{T};
    init::Symbol = :spectral,
    init_scale::Real = 1e-4,
    pca_scale::Real = 1e-2,
    spectral_scale::Real = 10.0,
    spectral_noise::Real = 1e-4,
    seed::Union{Nothing,Int} = nothing,
    Y0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
) where {T<:AbstractFloat}

    n, d = size(Xf)

    if init === :spectral
        spectral_scale > 0 || throw(
            ArgumentError(
                "spectral_scale must be positive when init=:spectral."
            )
        )

        spectral_noise >= 0 || throw(
            ArgumentError(
                "spectral_noise must be nonnegative."
            )
        )

        return spectral_embedding(
            E;
            ndim = 2,
            scale = spectral_scale,
            noise = spectral_noise,
            seed = seed,
        )

    elseif init === :pca
        d >= 2 || throw(
            ArgumentError(
                "PCA initialization requires at least two input dimensions."
            )
        )

        pca_scalef = T(pca_scale)

        pca_scalef > zero(T) || throw(
            ArgumentError(
                "pca_scale must be positive when init=:pca."
            )
        )

        Y = Matrix{T}(pca(Xf, 2))
        center!(Y)
        Y .*= pca_scalef

        return Y

    elseif init === :random
        init_scalef = T(init_scale)

        init_scalef > zero(T) || throw(
            ArgumentError(
                "init_scale must be positive when init=:random."
            )
        )

        rng = seed === nothing ?
              Random.default_rng() :
              Random.MersenneTwister(seed)

        Y = init_scalef .* randn(rng, T, n, 2)
        center!(Y)

        return Y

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
            ArgumentError(
                "Y0 contains NaN or Inf."
            )
        )

        center!(Y)

        return Y

    else
        throw(
            ArgumentError(
                "Unsupported init=$(repr(init)). " *
                "Use :spectral, :pca, :random, or :provided."
            )
        )
    end
end


function sparse_newton_optimize(
    X::AbstractMatrix{<:Real},
    E::Edges;
    T::Type{<:AbstractFloat} = Float32,
    device::Symbol = :cpu,

    init::Symbol = :pca,
    init_scale::Real = 1e-4,
    pca_scale::Real = 1e-2,
    spectral_scale::Real = 10.0,
    spectral_noise::Real = 1e-4,
    Y0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,

    min_dist::Real = 0.1,
    spread::Real = 1.0,
    a::Union{Nothing,Real} = nothing,
    b::Union{Nothing,Real} = nothing,

    # User-facing unscaled parameters:
    # internal gamma = gamma / n
    # internal mu    = mu / n
    gamma::Real = 5.0,
    mu::Real = 0.0,

    maxiter::Int = 50,
    amax::Real = 10.0,
    step_cap::Real = Inf,
    cg_tol::Real = 1e-2,
    cg_maxit::Int = 50,
    warm::Bool = true,
    gtol::Real = 1e-6,
    eps0::Real = 1e-3,
    mu_rel::Real = 1e-4,
    mu_min::Real = 1e-10,
    mu_max::Real = 1e2,
    d2_floor::Real = 1e-12,
    Kcg::Int = 10,
    pcg_graph::Symbol = :full,
    seed::Union{Nothing,Int} = nothing,
    verbose::Bool = true,
    log_every::Int = 10,
    save_history::Bool = false,
    fft_nip::Int = 3,
    fft_target_box_width::Real = 0.2,
    fft_min_num_intervals::Int = 50,
    fftw_threads::Union{Nothing,Int} = 1,
    timeoutput::Bool = true,
    to::Union{Nothing,TimerOutput} = nothing,
    show_timer::Bool = true,
    reset_timer::Bool = false,
)
    Xf = Matrix{T}(X)
    n, d = size(Xf)

    n > 0 || throw(ArgumentError("X must contain at least one sample."))

    E.n == n || throw(
        ArgumentError(
            "Graph size E.n=$(E.n) does not match size(X, 1)=$n."
        )
    )

    gamma >= 0 || throw(ArgumentError("gamma must be nonnegative."))
    mu >= 0 || throw(ArgumentError("mu must be nonnegative."))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative."))
    cg_maxit > 0 || throw(ArgumentError("cg_maxit must be positive."))
    Kcg > 0 || throw(ArgumentError("Kcg must be positive."))
    log_every > 0 || throw(ArgumentError("log_every must be positive."))

    pcg_graph in (:topk, :full) || throw(
        ArgumentError(
            "Unsupported pcg_graph=$pcg_graph. Use :topk or :full."
        )
    )
    
    init in (:spectral, :pca, :random, :provided) || throw(
        ArgumentError(
            "Unsupported init=$(repr(init)). " *
            "Use :spectral, :pca, :random, or :provided."
        )
    )

    if init === :spectral
        spectral_scale > 0 || throw(
            ArgumentError(
                "spectral_scale must be positive when init=:spectral."
            )
        )

        spectral_noise >= 0 || throw(
            ArgumentError(
                "spectral_noise must be nonnegative when init=:spectral."
            )
        )

    elseif init === :random
        init_scale > 0 || throw(
            ArgumentError(
                "init_scale must be positive when init=:random."
            )
        )

    elseif init === :pca
        pca_scale > 0 || throw(
            ArgumentError(
                "pca_scale must be positive when init=:pca."
            )
        )

    elseif init === :provided
        Y0 === nothing && throw(
            ArgumentError(
                "Y0 must be supplied when init=:provided."
            )
        )
    end

    # Convert the graph weights to optimization precision T.
    ne = length(E.src)

    Eopt = Edges{T}(
        E.n,
        copy(E.src),
        copy(E.dst),
        Vector{T}(E.wt),
        zeros(T, ne),
        zeros(T, E.n),
        zeros(T, ne),
    )

    # Early exaggeration.
    exag_factor = T(12.0)

    @inbounds @simd for k in eachindex(Eopt.wt)
        Eopt.wt[k] *= exag_factor
    end

    _to = if ENABLE_TIMING && timeoutput
        to === nothing ? TimerOutput() : to
    else
        nothing
    end

    _to !== nothing && reset_timer && reset_timer!(_to)

    # User supplies unscaled coefficients. Scale them exactly once here.
    gf = T(gamma) / T(n)
    muf = T(mu) / T(n)

    nth_fft = fftw_threads === nothing ?
              Threads.nthreads() :
              Int(fftw_threads)

    nth_fft = max(1, nth_fft)
    FFTW.set_num_threads(nth_fft)

    verbose && @printf(
        "FFTW threads = %d\n",
        nth_fft,
    )

    local af::T
    local bf::T

    if a === nothing || b === nothing
        af, bf = fit_ab(T, spread, min_dist)
    else
        af, bf = T(a), T(b)
    end

    eps0f     = T(eps0)
    d2_floorf = T(d2_floor)
    amaxf     = T(amax)
    cg_tolf   = T(cg_tol)
    gtolf     = T(gtol)
    step_capf = T(step_cap)
    mu_relf   = T(mu_rel)
    mu_minf   = T(mu_min)
    mu_maxf   = T(mu_max)

    # ------------------------------------------------------------
    # Build optimization structures from the precomputed graph
    # ------------------------------------------------------------
    local RG::RowGraph{T}
    local Ecg::Edges{T}
    local Gcg::PCGRowGraph{T}
    local n_cg_edges::Int

    RG = build_rowgraph(Eopt)

    @_timeit _to "prep:pcg_graph" begin
        if pcg_graph === :topk
            ei_cg, ej_cg, w_cg = build_cg_edges_topk(
                Eopt,
                Kcg;
                combine = :max,
            )

            Ecg = Edges(n, ei_cg, ej_cg, w_cg)
            n_cg_edges = length(ei_cg)

        else  # pcg_graph === :full
            necg = length(Eopt.src)

            Ecg = Edges{T}(
                n,
                copy(Eopt.src),
                copy(Eopt.dst),
                copy(Eopt.wt),
                zeros(T, necg),
                zeros(T, n),
                zeros(T, necg),
            )

            n_cg_edges = necg
        end

        Gcg = build_pcg_rowgraph(Ecg)
    end

    assemble_ws = AssembleWS(T, n)

    # ------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------
    local Y::Matrix{T}
    
    @_timeit _to "prep:init" begin
        Y = initialize_embedding(
            Xf,
            Eopt;
            init = init,
            init_scale = init_scale,
            pca_scale = pca_scale,
            spectral_scale = spectral_scale,
            spectral_noise = spectral_noise,
            seed = seed,
            Y0 = Y0,
        )
    end

    fft_cache = FFTCache(
        T,
        n;
        nip = fft_nip,
        target_box_width = fft_target_box_width,
        min_num_intervals = fft_min_num_intervals,
        a = af,
        b = bf,
        eps0 = eps0f,
        d2_floor = d2_floorf,
    )
    
    verbose && @printf(
        "Optimization: n=%d d=%d T=%s device=%s init=%s init_scale=%.1e pca_scale=%.1e spectral_scale=%.1e spectral_noise=%.1e a=%.4f b=%.4f gamma_input=%.2e gamma_internal=%.2e mu_input=%.1e mu_internal=%.1e eps0=%.1e d2_floor=%.1e method=fft pcg=edge-csr-diag threads=%d\n",
        n,
        d,
        string(T),
        String(device),
        String(init),
        Float64(init_scale),
        Float64(pca_scale),
        Float64(spectral_scale),
        Float64(spectral_noise),
        af,
        bf,
        Float64(gamma),
        Float64(gf),
        Float64(mu),
        Float64(muf),
        Float64(eps0f),
        Float64(d2_floorf),
        Threads.nthreads(),
    )

    verbose && println(
        "edges=$(length(Eopt.src)), CG edges=$(n_cg_edges), pcg_graph=$pcg_graph"
    )

    nd = 2n

    grad  = zeros(T, n, 2)
    Grep  = zeros(T, n, 2)
    Grep1 = zeros(T, n, 2)
    Ytmp  = zeros(T, n, 2)

    gvec  = zeros(T, nd)
    bvec  = zeros(T, nd)
    delta = zeros(T, nd)

    pcg_state = EdgePCGState(T, nd)
    clip_ws   = ClipWS(T, n)

    hist = Matrix{T}[]

    local al = zero(T)

    local info = (
        gTd  = zero(T),
        dTHd = zero(T),
        qs   = zero(T),
        qd   = zero(T),
        h    = zero(T),
    )

    @_timeit _to "Optimization" begin
        for it in 1:maxiter

            # Turn early exaggeration off at iteration 5.
            if it == 5
                @inbounds @simd for k in eachindex(Eopt.wt)
                    Eopt.wt[k] /= exag_factor
                end

                # RG owns copied weights, so it must be rebuilt.
                RG = build_rowgraph(Eopt)

                # Ecg also owns copied weights, so rebuild it.
                if pcg_graph === :topk
                    ei_cg, ej_cg, w_cg = build_cg_edges_topk(
                        Eopt,
                        Kcg;
                        combine = :max,
                    )

                    Ecg = Edges(n, ei_cg, ej_cg, w_cg)
                    n_cg_edges = length(ei_cg)

                else  # pcg_graph === :full
                    necg = length(Eopt.src)

                    Ecg = Edges{T}(
                        n,
                        copy(Eopt.src),
                        copy(Eopt.dst),
                        copy(Eopt.wt),
                        zeros(T, necg),
                        zeros(T, n),
                        zeros(T, necg),
                    )

                    n_cg_edges = necg
                end

                Gcg = build_pcg_rowgraph(Ecg)

                verbose && @printf(
                    "    early exaggeration off at it=%d; rebuilt RG and PCG graph\n",
                    it,
                )
            end

            @_timeit _to "iter:att" begin
                attractive_grad_rowwise!(
                    grad,
                    RG,
                    Eopt,
                    Y,
                    af,
                    bf,
                    gf;
                    eps0 = eps0f,
                    d2_floor = d2_floorf,
                )
            end

            @_timeit _to "iter:rep" begin
                if abs(gf) > T(1e-30)
                    repulsive_fft!(
                        fft_cache,
                        Grep,
                        Y,
                        af,
                        bf,
                        gf;
                        eps0 = eps0f,
                        d2_floor = d2_floorf,
                    )

                    @inbounds for i in 1:n
                        grad[i, 1] += Grep[i, 1]
                        grad[i, 2] += Grep[i, 2]
                    end
                else
                    fill!(Grep, zero(T))
                end
            end

            @_timeit _to "iter:pack_rhs" begin
                mat2vec!(gvec, grad)
                remove_mean!(gvec)

                neg_copy_vec!(bvec, gvec)
                remove_mean!(bvec)
            end

            @_timeit _to "iter:PCG:assemble" begin
                Ecg, muf, medD = update_sq_build_prec_and_alpha_parallel!(
                    Ecg,
                    Y,
                    af,
                    bf,
                    gf,
                    assemble_ws;
                    mu_rel = mu_relf,
                    mu_min = mu_minf,
                    mu_max = mu_maxf,
                    eps0 = eps0f,
                    d2_floor = d2_floorf,
                )

                fill_alpha_dir!(Gcg, Ecg)
            end

            @_timeit _to "iter:PCG:solve" begin
                it == 1 && fill!(delta, zero(T))

                pcg_solve!(
                    delta,
                    Gcg,
                    Ecg,
                    bvec,
                    muf;
                    state = pcg_state,
                    reltol = cg_tolf,
                    maxiter = cg_maxit,
                    initially_zero = !(warm && it > 1),
                )
            end

            @_timeit _to "iter:clip_step" begin
                remove_mean!(delta)
                clip!(delta, n, clip_ws; cap = step_capf)
            end

            @_timeit _to "iter:linesearch_FD" begin
                al, info = linesearch!(
                    gvec,
                    delta,
                    Eopt,
                    Y,
                    Grep,
                    Grep1,
                    Ytmp,
                    af,
                    bf,
                    gf,
                    muf,
                    fft_cache,
                    assemble_ws.tls_qs;
                    amax = amaxf,
                    eps0 = eps0f,
                    d2_floor = d2_floorf,
                )
            end

            @_timeit _to "iter:update_Y" begin
                step!(Y, al, delta)
                center!(Y)

                mx = maximum(abs, Y)

                if mx > T(1e3)
                    Y .*= T(1e3) / mx
                end

                if !all(isfinite, Y)
                    @warn "iter=$it: NaN/Inf detected; resetting embedding."
                    fill!(Y, zero(T))
                end
            end

            ginf = maximum(abs, grad)

            if verbose &&
               (it % log_every == 0 || it == maxiter || it == 1)

                @_timeit _to "iter:monitor" begin
                    save_history && push!(hist, copy(Y))

                    @printf(
                        "it=%4d |g|=%.2e α=%.2e μ=%.2e gTd=%.2e dHd=%.2e (qs=%.1e qd=%.1e h=%.1e) M=%d P=%d\n",
                        it,
                        Float64(ginf),
                        Float64(al),
                        Float64(muf),
                        Float64(info.gTd),
                        Float64(info.dTHd),
                        Float64(info.qs),
                        Float64(info.qd),
                        Float64(info.h),
                        fft_cache.M,
                        fft_cache.P,
                    )
                end
            end

            ginf < gtolf && break
        end
    end

    _to !== nothing && show_timer && show(_to)

    Yout = _to_output_device(Y, device)

    return Yout, hist
end


function sparse_newton(
    X::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat} = Float32,
    device::Symbol = :cpu,

    init::Symbol = :pca,
    init_scale::Real = 1e-4,
    pca_scale::Real = 1e-2,
    spectral_scale::Real = 10.0,
    spectral_noise::Real = 1e-4,
    Y0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,

    k::Int = 15,
    min_dist::Real = 0.1,
    spread::Real = 1.0,
    a::Union{Nothing,Real} = nothing,
    b::Union{Nothing,Real} = nothing,

    # User-facing unscaled parameters.
    # sparse_newton_optimize divides both by n.
    gamma::Real = 5.0,
    mu::Real = 0.0,

    lc::Real = 1.0,
    maxiter::Int = 50,
    amax::Real = 10.0,
    step_cap::Real = Inf,
    cg_tol::Real = 1e-2,
    cg_maxit::Int = 50,
    warm::Bool = true,
    gtol::Real = 1e-6,
    eps0::Real = 1e-3,
    mu_rel::Real = 1e-4,
    mu_min::Real = 1e-10,
    mu_max::Real = 1e2,
    d2_floor::Real = 1e-12,
    Kcg::Int = 10,
    pcg_graph::Symbol = :full,
    seed::Union{Nothing,Int} = nothing,
    verbose::Bool = true,
    log_every::Int = 10,
    save_history::Bool = false,
    fft_nip::Int = 3,
    fft_target_box_width::Real = 0.2,
    fft_min_num_intervals::Int = 50,
    fftw_threads::Union{Nothing,Int} = 1,
    timeoutput::Bool = true,
    to::Union{Nothing,TimerOutput} = nothing,
    show_timer::Bool = true,
    reset_timer::Bool = false,
    graph_backend::Symbol = :julia,
    graph_lib::Union{Nothing,AbstractString} = nothing,
    graph_nthreads::Integer = 0,
)
    Xf = Matrix{T}(X)
    n = size(Xf, 1)

    n > 0 || throw(ArgumentError("X must contain at least one sample."))
    gamma >= 0 || throw(ArgumentError("gamma must be nonnegative."))
    mu >= 0 || throw(ArgumentError("mu must be nonnegative."))

    _to = if ENABLE_TIMING && timeoutput
        to === nothing ? TimerOutput() : to
    else
        nothing
    end

    _to !== nothing && reset_timer && reset_timer!(_to)

    local E::Edges{T}

    @_timeit _to "prep:graph" begin
        E = build_umap_graph(
            Xf;
            T = T,
            k = k,
            lc = lc,
            graph_backend = graph_backend,
            graph_lib = graph_lib,
            graph_nthreads = graph_nthreads,
            verbose = verbose,
        )
    end

    return sparse_newton_optimize(
        Xf,
        E;
        T = T,
        device = device,

        init = init,
        init_scale = init_scale,
        pca_scale = pca_scale,
        spectral_scale = spectral_scale,
        spectral_noise = spectral_noise,
        Y0 = Y0,

        min_dist = min_dist,
        spread = spread,
        a = a,
        b = b,
        gamma = gamma,
        mu = mu,
        maxiter = maxiter,
        amax = amax,
        step_cap = step_cap,
        cg_tol = cg_tol,
        cg_maxit = cg_maxit,
        warm = warm,
        gtol = gtol,
        eps0 = eps0,
        mu_rel = mu_rel,
        mu_min = mu_min,
        mu_max = mu_max,
        d2_floor = d2_floor,
        Kcg = Kcg,
        pcg_graph = pcg_graph,
        seed = seed,
        verbose = verbose,
        log_every = log_every,
        save_history = save_history,
        fft_nip = fft_nip,
        fft_target_box_width = fft_target_box_width,
        fft_min_num_intervals = fft_min_num_intervals,
        fftw_threads = fftw_threads,
        timeoutput = timeoutput,
        to = _to,
        show_timer = show_timer,
        reset_timer = false,
    )
end

end # module