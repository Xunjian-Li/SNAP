module SparseNewtonExactTSNE

using Random
using Statistics
using LinearAlgebra
using Printf
using TimerOutputs
using NearestNeighbors
using AppleAccelerate

# export sparse_newton_tsne
# export prepare_graph
# export optimize
# export kl_loss_edges
# export build_graph
# export build_dense_graph
# export Edges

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

function to_output_device(A, device::Symbol)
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
    n, d = size(Y)
    @inbounds for r in 1:d
        m = zero(T)
        for i in 1:n
            m += Y[i, r]
        end
        m /= T(n)
        for i in 1:n
            Y[i, r] -= m
        end
    end
    return Y
end

function pca_init(X::Matrix{T}, k::Int) where {T<:AbstractFloat}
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

function project_translation!(v::Vector{T}) where {T<:AbstractFloat}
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

@inline function update_p!(p::Vector{T}, z::Vector{T}, β::T) where {T<:AbstractFloat}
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

@inline function chunkbounds(N::Int, nt::Int, cid::Int)
    q, r = divrem(N, nt)
    len = q + ifelse(cid <= r, 1, 0)
    lo = (cid - 1) * q + min(cid - 1, r) + 1
    hi = lo + len - 1
    return lo, hi
end

struct Edges{T<:AbstractFloat}
    n::Int
    src::Vector{Int}
    dst::Vector{Int}
    wt::Vector{T}
    sq::Vector{T}
    prec::Vector{T}
    alpha_cache::Vector{T}
end

function make_edges(
    n::Int,
    s::Vector{Int},
    d::Vector{Int},
    w::Vector{T},
) where {T<:AbstractFloat}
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

function Hbeta!(
    P::AbstractVector{T},
    D::AbstractVector{T},
    beta::T,
) where {T<:AbstractFloat}
    @inbounds for i in eachindex(D)
        P[i] = exp(-beta * D[i])
    end

    sumP = sum(P)
    if !(isfinite(sumP) && sumP > zero(T))
        error("Degenerated P: sum=$sumP, beta=$beta")
    end

    H = log(sumP) + beta * dot(D, P) / sumP
    isfinite(H) || error("Degenerated entropy H")

    inv_sumP = inv(sumP)
    @inbounds for i in eachindex(P)
        P[i] *= inv_sumP
    end

    return H
end

function build_dense_graph(
    X::Matrix{T};
    perplexity::Real = 30.0,
    tol::Real = 1e-5,
    max_iter::Int = 50,
    verbose::Bool = true,
) where {T<:AbstractFloat}

    n, d = size(X)
    n > 1 || error("need at least 2 points")

    verbose && @printf(
        "Building dense graph: n=%d d=%d T=%s perplexity=%.1f\n",
        n, d, string(T), Float64(perplexity),
    )

    Htarget = log(T(perplexity))
    Pcond = zeros(T, n, n)

    Di   = Vector{T}(undef, n)
    Pcol = Vector{T}(undef, n)

    @inbounds for i in 1:n
        for j in 1:n
            s = zero(T)
            for r in 1:d
                diff = X[i, r] - X[j, r]
                s += diff * diff
            end
            Di[j] = s
        end

        Di[i] = prevfloat(T(Inf))

        minD = minimum(Di)
        for j in 1:n
            Di[j] -= minD
        end

        beta = one(T)
        betamin = zero(T)
        betamax = T(Inf)

        H = Hbeta!(Pcol, Di, beta)
        Hdiff = H - Htarget

        tries = 0
        while abs(Hdiff) > T(tol) && tries < max_iter
            if Hdiff > zero(T)
                betamin = beta
                beta = isfinite(betamax) ? (beta + betamax) / T(2) : beta * T(2)
            else
                betamax = beta
                beta = (beta + betamin) / T(2)
            end

            H = Hbeta!(Pcol, Di, beta)
            Hdiff = H - Htarget
            tries += 1
        end

        Pcol[i] = zero(T)
        for j in 1:n
            Pcond[j, i] = Pcol[j]
        end
    end

    ne = div(n * (n - 1), 2)

    src = Vector{Int}(undef, ne)
    dst = Vector{Int}(undef, ne)
    wt  = Vector{T}(undef, ne)

    inv2n = inv(T(2n))

    k = 0
    @inbounds for j in 2:n
        for i in 1:(j - 1)
            k += 1
            src[k] = i
            dst[k] = j
            wt[k]  = (Pcond[j, i] + Pcond[i, j]) * inv2n
        end
    end

    verbose && @printf(
        "Dense graph built: edges=%d, directed mass=%.6f\n",
        length(src), Float64(T(2) * sum(wt)),
    )

    return make_edges(n, src, dst, wt)
end

function perplexity_beta(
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

function build_sparse_graph(
    X::Matrix{T},
    k::Int;
    perplexity::Real = 30.0,
    verbose::Bool = true,
) where {T<:AbstractFloat}
    n, d = size(X)
    n > 1 || error("need at least 2 points")
    k = max(1, min(k, n - 1))

    verbose && @printf(
        "Building sparse graph: n=%d d=%d k=%d T=%s perplexity=%.1f\n",
        n, d, k, string(T), Float64(perplexity),
    )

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
        beta = perplexity_beta(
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

    E = make_edges(n, src, dst, wt)

    verbose && @printf("Sparse graph built: edges=%d\n", length(E.src))

    return E
end

function build_graph(
    X::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat} = Float64,
    k::Union{Nothing,Int} = nothing,
    perplexity::Real = 30.0,
    graph::Symbol = :dense,
    verbose::Bool = true,
)
    Xmat = Matrix{T}(X)

    if graph === :dense
        return build_dense_graph(
            Xmat;
            perplexity = perplexity,
            verbose = verbose,
        )
    elseif graph === :sparse || graph === :knn
        k_use = isnothing(k) ? Int(floor(3 * perplexity)) : k
        return build_sparse_graph(
            Xmat,
            k_use;
            perplexity = perplexity,
            verbose = verbose,
        )
    else
        error("unsupported graph=$graph. Use :dense, :sparse, or :knn.")
    end
end

@inline function kldiv_el(p::T, q::T) where {T<:AbstractFloat}
    return (p > zero(T) && q > zero(T)) ? p * log(p / q) : zero(T)
end

function kl_loss_edges(
    E,
    Y::AbstractMatrix{T},
) where {T<:AbstractFloat}
    n, d = size(Y)
    E.n == n || error("E.n=$(E.n) does not match size(Y,1)=$n.")

    src = E.src
    dst = E.dst
    wt  = E.wt

    sum_P = max(T(2) * sum(wt), T(1e-300))

    sum_Q = zero(T)

    @inbounds for j in 2:n
        for i in 1:(j - 1)
            d2 = zero(T)
            for r in 1:d
                diff = Y[i, r] - Y[j, r]
                d2 += diff * diff
            end
            sum_Q += T(2) * inv(one(T) + d2)
        end
    end

    sum_Q = max(sum_Q, T(1e-300))

    kldiv = zero(T)

    @inbounds for k in eachindex(wt)
        i = src[k]
        j = dst[k]
        p = wt[k]

        d2 = zero(T)
        for r in 1:d
            diff = Y[i, r] - Y[j, r]
            d2 += diff * diff
        end

        qtilde = inv(one(T) + d2)
        kldiv += T(2) * kldiv_el(p, qtilde)
    end

    return kldiv / sum_P + log(sum_Q / sum_P)
end

function attractive_grad!(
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
            lo, hi = chunkbounds(n, nt, cid)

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
            lo, hi = chunkbounds(n, nt, cid)

            acc = zero(T)

            @inbounds for i in lo:hi
                di0 = delta[2i - 1]
                di1 = delta[2i]

                for pp in row_ptr[i]:(row_ptr[i + 1] - 1)
                    j = col[pp]

                    dd0 = di0 - delta[2j - 1]
                    dd1 = di1 - delta[2j]

                    acc += cdir[pp] * (dd0 * dd0 + dd1 * dd1)
                end
            end

            tls[cid] = acc
        end
    end

    s = zero(T)
    @inbounds for cid in 1:nt
        s += tls[cid]
    end

    return T(0.5) * s
end

function repulsive_grad!(
    Gnum::Matrix{T},
    Y::Matrix{T},
) where {T<:AbstractFloat}
    n = size(Y, 1)
    fill!(Gnum, zero(T))

    nt = Threads.nthreads()
    Z_tls = zeros(T, nt)

    Y1 = @view Y[:, 1]
    Y2 = @view Y[:, 2]
    G1 = @view Gnum[:, 1]
    G2 = @view Gnum[:, 2]

    let n=n, nt=nt, Y1=Y1, Y2=Y2, G1=G1, G2=G2, Z_tls=Z_tls
        Threads.@threads for cid in 1:nt
            lo, hi = chunkbounds(n, nt, cid)

            Zloc = zero(T)

            @inbounds for i in lo:hi
                yi0 = Y1[i]
                yi1 = Y2[i]

                gi0 = zero(T)
                gi1 = zero(T)

                for j in 1:n
                    j == i && continue

                    dx = yi0 - Y1[j]
                    dy = yi1 - Y2[j]
                    d2 = dx * dx + dy * dy

                    q = inv(one(T) + d2)
                    q2 = q * q

                    Zloc += q
                    gi0 += q2 * dx
                    gi1 += q2 * dy
                end

                G1[i] = gi0
                G2[i] = gi1
            end

            Z_tls[cid] = Zloc
        end
    end

    Z = zero(T)
    @inbounds for cid in 1:nt
        Z += Z_tls[cid]
    end

    return Gnum, max(Z, T(1e-300))
end

function repulsive_dTHd(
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

            q = inv(one(T) + d2)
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

function build_cg_edges(E::Edges{T}, Kcg::Int) where {T<:AbstractFloat}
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
    eidx = Vector{Int}(undef, m)
    wdir = Vector{T}(undef, m)
    cur  = copy(ptr[1:n])

    @inbounds for k in 1:ne
        i = E.src[k]
        j = E.dst[k]
        w = E.wt[k]

        p = cur[i]
        eidx[p] = k
        wdir[p] = w
        cur[i] = p + 1

        p = cur[j]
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

struct DiagPCG{T<:AbstractFloat}
    n::Int
    row_ptr::Vector{Int}
    col::Vector{Int}
    eidx::Vector{Int}
    alpha_dir::Vector{T}
end

function build_diag_pcg(E::Edges{T}) where {T<:AbstractFloat}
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

    return DiagPCG{T}(n, row_ptr, col, eidx, alpha_dir)
end

struct AssembleWS{T<:AbstractFloat}
    prec_tls::Matrix{T}
end

function AssembleWS(::Type{T}, n::Int) where {T<:AbstractFloat}
    nt = Threads.nthreads()
    return AssembleWS{T}(zeros(T, n, nt))
end

function update_prec!(
    E::Edges{T},
    Y::Matrix{T},
    mu::T,
    ws::AssembleWS{T},
) where {T<:AbstractFloat}

    n  = E.n
    ne = length(E.src)
    nt = Threads.nthreads()

    size(ws.prec_tls, 1) == n || error("ws.prec_tls has wrong n")
    size(ws.prec_tls, 2) >= nt || error("ws.prec_tls has too few columns")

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
            lo, hi = chunkbounds(ne, nt, cid)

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
        lo, hi = chunkbounds(n, nt, cid)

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
    G::DiagPCG{T},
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

function spmv!(
    y::Vector{T},
    x::Vector{T},
    G::DiagPCG{T},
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
            lo, hi = chunkbounds(n, nt, cid)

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

@inline function prec_dotrz_copyp!(
    z::Vector{T},
    p::Vector{T},
    r::Vector{T},
    prec::Vector{T},
    n::Int,
    tiny::T,
) where {T<:AbstractFloat}

    s = zero(T)

    @inbounds for i in 1:n
        inv_p = inv(max(prec[i], tiny))

        z1 = inv_p * r[2i - 1]
        z2 = inv_p * r[2i]

        z[2i - 1] = z1
        z[2i]     = z2

        p[2i - 1] = z1
        p[2i]     = z2

        s += r[2i - 1] * z1 + r[2i] * z2
    end

    return s
end

function pcg_solve!(
    x::Vector{T},
    G::DiagPCG{T},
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
        project_translation!(x)
        spmv!(Ap, x, G, prec)

        @inbounds @simd for i in 1:n2
            r[i] = rhs[i] - Ap[i]
        end
    end

    project_translation!(r)

    tol2 = (reltol * sqrt(max(dot_vec(rhs, rhs), tiny)))^2

    if dot_vec(r, r) <= tol2
        project_translation!(x)
        return x, 0
    end

    rz = prec_dotrz_copyp!(z, p, r, prec, n, tiny)
    project_translation!(p)

    if !(isfinite(rz) && rz > zero(T))
        project_translation!(x)
        return x, 0
    end

    nit = 0

    for itcg in 1:maxiter
        nit = itcg

        spmv!(Ap, p, G, prec)
        project_translation!(Ap)

        pAp = dot_vec(p, Ap)
        !(isfinite(pAp) && pAp > zero(T)) && break

        α = rz / pAp

        rn2 = axpy_residual!(x, r, α, p, Ap)
        rn2 <= tol2 && break

        @inbounds @simd for i in 1:n
            invp = inv(max(prec[i], tiny))
            z[2i - 1] = invp * r[2i - 1]
            z[2i]     = invp * r[2i]
        end

        rz_new = dot_vec(r, z)
        !(isfinite(rz_new) && rz_new > zero(T)) && break

        β = rz_new / max(rz, tiny)
        rz = rz_new

        update_p!(p, z, β)
        project_translation!(p)
    end

    project_translation!(x)

    return x, nit
end

function quadratic_step!(
    gvec::Vector{T},
    delta::Vector{T},
    Y::Matrix{T},
    Gnum::Matrix{T},
    Z::T,
    mu::T,
    RG::RowGraph{T};
    amax::T = T(10),
) where {T<:AbstractFloat}

    gTd = dot_vec(gvec, delta)

    q_att = q_att_from_cdir(RG, delta)
    q_mu  = mu * dot_vec(delta, delta)
    q_rep = repulsive_dTHd(Y, delta, Z, Gnum)

    denom = q_att + q_mu + max(q_rep, zero(T))

    α = (isfinite(denom) && denom > zero(T) && isfinite(gTd)) ?
        clamp(-gTd / denom, zero(T), amax) : one(T)

    return α, (q_att=q_att, q_mu=q_mu, q_rep=q_rep)
end

function prepare_graph(
    X::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat} = Float64,
    k::Union{Nothing,Int} = nothing,
    perplexity::Real = 30.0,
    graph::Symbol = :dense,
    standardize::Bool = true,
    verbose::Bool = true,
    timeoutput::Bool = true,
    to::Union{Nothing,TimerOutput} = nothing,
    show_timer::Bool = false,
    reset_timer::Bool = false,
)
    _to = timeoutput ? (to === nothing ? TimerOutput() : to) : nothing
    _to !== nothing && reset_timer && reset_timer!(_to)

    Xf = Matrix{T}(X)

    if standardize
        s = std(Xf)
        if isfinite(s) && s > zero(T)
            Xf ./= s
        end
    end

    local E::Edges{T}

    @_timeit _to "prep:graph" begin
        E = build_graph(
            Xf;
            T = T,
            k = k,
            perplexity = perplexity,
            graph = graph,
            verbose = verbose,
        )
    end

    _to !== nothing && verbose && show_timer && show(_to)

    return Xf, E
end

function optimize(
    Xf_in::AbstractMatrix{<:Real},
    E_in::Edges;
    T::Type{<:AbstractFloat}          = Float64,
    device::Symbol                    = :cpu,
    maxiter::Int                      = 50,
    stop_lying_iter::Int              = 5,
    early_exag::Real                  = 12.0,
    mu::Real                          = 0.0,
    amax::Real                        = 10.0,
    cg_tol::Real                      = 1e-2,
    cg_maxit::Int                     = 30,
    warm::Bool                        = true,
    gtol::Real                        = 1e-10,
    Kcg::Int                          = 10,
    init::Symbol                      = :random,
    seed::Union{Nothing,Int}          = nothing,
    verbose::Bool                     = true,
    log_every::Int                    = 5,
    monitor_loss::Bool                = true,
    save_history::Bool                = false,
    timeoutput::Bool                  = true,
    to::Union{Nothing,TimerOutput}    = nothing,
    show_timer::Bool                  = true,
    reset_timer::Bool                 = false,
)
    Xf = Matrix{T}(Xf_in)
    n, d = size(Xf)

    E = make_edges(
        E_in.n,
        copy(E_in.src),
        copy(E_in.dst),
        Vector{T}(E_in.wt),
    )

    E.n == n || error("Graph size E.n=$(E.n) does not match size(Xf,1)=$n.")

    _to = timeoutput ? (to === nothing ? TimerOutput() : to) : nothing
    _to !== nothing && reset_timer && reset_timer!(_to)

    seed !== nothing && Random.seed!(seed)

    mu_init = mu > 0 ? T(mu) : T(1e-3) / T(n)
    mu_c    = mu_init

    amaxf   = T(amax)
    cg_tolf = T(cg_tol)
    gtolf   = T(gtol)

    RG = build_rowgraph(E)

    local ei_cg::Vector{Int}
    local ej_cg::Vector{Int}
    local w_cg::Vector{T}

    @_timeit _to "prep:cg_graph" begin
        ei_cg, ej_cg, w_cg = build_cg_edges(E, Kcg)
    end

    E_cg = make_edges(n, ei_cg, ej_cg, w_cg)
    Gcg  = build_diag_pcg(E_cg)
    assemble_ws = AssembleWS(T, n)

    exag_factor = T(early_exag)

    @inbounds for k in eachindex(E.wt)
        E.wt[k] *= exag_factor
    end
    @inbounds for pp in eachindex(RG.wt_adj)
        RG.wt_adj[pp] *= exag_factor
    end
    @inbounds for pp in eachindex(E_cg.wt)
        E_cg.wt[pp] *= exag_factor
    end

    p_unexaggerated = false

    local Y::Matrix{T}

    @_timeit _to "prep:init" begin
        if init === :random
            Y = randn(T, n, 2)
        elseif init === :pca
            Y = pca_init(Xf, 2)
        else
            error("unsupported init=$init. Use :random or :pca.")
        end
        center!(Y)
    end

    verbose && @printf(
        "Optimization: n=%d d=%d T=%s device=%s init=%s mu=%.1e early_exag=%.1f stop_lying=%d\n",
        n, d, string(T), String(device), String(init),
        Float64(mu_c), Float64(early_exag), stop_lying_iter,
    )

    verbose && @printf("edges(attr)=%d  edges(CG)=%d\n", length(E.src), length(E_cg.src))
    verbose && @printf("Repulsive gradient and loss are direct O(n^2).\n")

    nd     = 2n
    grad   = zeros(T, n, 2)
    Gnum   = zeros(T, n, 2)
    gvec   = zeros(T, nd)
    bvec   = zeros(T, nd)
    delta  = zeros(T, nd)
    pcg_r  = zeros(T, nd)
    pcg_z  = zeros(T, nd)
    pcg_p  = zeros(T, nd)
    pcg_Ap = zeros(T, nd)

    hist   = Matrix{T}[]
    losses = T[]

    local al   = zero(T)
    local info = (q_att=zero(T), q_mu=zero(T), q_rep=zero(T))
    local Z    = one(T)
    local pcg_it::Int = 0

    @_timeit _to "Optimization" begin
        for it in 1:maxiter
#             mu_c /= T(0.95)

            if !p_unexaggerated && stop_lying_iter >= 0 && it >= stop_lying_iter
                @_timeit _to "iter:unexag" begin
                    p_unexaggerated = true
                    inv_exag = inv(exag_factor)

                    @inbounds for k in eachindex(E.wt)
                        E.wt[k] *= inv_exag
                    end
                    @inbounds for pp in eachindex(RG.wt_adj)
                        RG.wt_adj[pp] *= inv_exag
                    end
                    @inbounds for pp in eachindex(E_cg.wt)
                        E_cg.wt[pp] *= inv_exag
                    end
                end
            end

            @_timeit _to "iter:repulsive" begin
                _, Z = repulsive_grad!(Gnum, Y)
            end

            @_timeit _to "iter:attractive" begin
                attractive_grad!(grad, RG, Y)
            end

            @_timeit _to "iter:grad" begin
                invZ4 = T(4) * inv(max(Z, T(1e-300)))
                @inbounds for i in 1:n
                    grad[i, 1] -= invZ4 * Gnum[i, 1]
                    grad[i, 2] -= invZ4 * Gnum[i, 2]
                end
            end

            @_timeit _to "iter:hessian" begin
                update_prec!(E_cg, Y, mu_c, assemble_ws)
                fill_alpha_dir!(Gcg, E_cg)
            end

            @_timeit _to "iter:rhs" begin
                mat2vec!(gvec, grad)
                remove_mean!(gvec)
                neg_copy_vec!(bvec, gvec)
                remove_mean!(bvec)
            end

            @_timeit _to "iter:pcg" begin
                it == 1 && fill!(delta, zero(T))
                delta, pcg_it = pcg_solve!(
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

            @_timeit _to "iter:step" begin
                al, info = quadratic_step!(
                    gvec,
                    delta,
                    Y,
                    Gnum,
                    Z,
                    mu_c,
                    RG;
                    amax = amaxf,
                )
            end

            @_timeit _to "iter:update" begin
                step!(Y, al, delta)
                center!(Y)
            end

            ginf = maximum(abs, grad)

            if verbose && (it % log_every == 0 || it == maxiter || it == 1)
                @_timeit _to "iter:monitor" begin
                    loss = monitor_loss ? kl_loss_edges(E, Y) : T(NaN)

                    monitor_loss && push!(losses, loss)
                    save_history && push!(hist, copy(Y))

                    @printf(
                        "it=%4d loss=%.6f |g|=%.2e  pcg=%d  α=%.2e\n",
                        it, loss, ginf, pcg_it, al,
                    )
                end
            end

            ginf < gtolf && break
        end
    end

    _to !== nothing && verbose && show_timer && show(_to)

    Yout = to_output_device(Y, device)

    return Yout, hist, losses
end

function sparse_newton_tsne(
    X::AbstractMatrix{<:Real};
    T::Type{<:AbstractFloat}          = Float64,
    device::Symbol                    = :cpu,
    k::Union{Nothing,Int}             = nothing,
    perplexity::Real                  = 30.0,
    graph::Symbol                     = :dense,
    standardize::Bool                 = true,
    maxiter::Int                      = 50,
    stop_lying_iter::Int              = 5,
    early_exag::Real                  = 12.0,
    mu::Real                          = 0.0,
    amax::Real                        = 10.0,
    cg_tol::Real                      = 1e-2,
    cg_maxit::Int                     = 30,
    warm::Bool                        = true,
    gtol::Real                        = 1e-10,
    Kcg::Int                          = 10,
    init::Symbol                      = :random,
    seed::Union{Nothing,Int}          = nothing,
    verbose::Bool                     = true,
    log_every::Int                    = 5,
    monitor_loss::Bool                = true,
    save_history::Bool                = false,
    timeoutput::Bool                  = true,
    to::Union{Nothing,TimerOutput}    = nothing,
    show_timer::Bool                  = true,
    reset_timer::Bool                 = false,
)
    _to = timeoutput ? (to === nothing ? TimerOutput() : to) : nothing
    _to !== nothing && reset_timer && reset_timer!(_to)

    Xf, E = prepare_graph(
        X;
        T = T,
        k = k,
        perplexity = perplexity,
        graph = graph,
        standardize = standardize,
        verbose = verbose,
        timeoutput = timeoutput,
        to = _to,
        show_timer = false,
        reset_timer = false,
    )

    return optimize(
        Xf,
        E;
        T = T,
        device = device,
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
        init = init,
        seed = seed,
        verbose = verbose,
        log_every = log_every,
        monitor_loss = monitor_loss,
        save_history = save_history,
        timeoutput = timeoutput,
        to = _to,
        show_timer = show_timer,
        reset_timer = false,
    )
end

end