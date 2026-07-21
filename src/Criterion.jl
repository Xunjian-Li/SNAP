# file: src/Criterion.jl

using Random
using Statistics
using LinearAlgebra
using Printf
using NearestNeighbors

export knn_preservation,
       neighborhood_recall,
       sampled_trustworthiness,
       sampled_continuity,
       sampled_distance_rank_correlation,
       evaluate_embedding_structure,
       expected_umap_loss,
       evaluate_umap_solution,
       evaluate_tsne_kl,
       evaluate_tsne_solution,
       benchmark_embedding_method,
       compare_embedding_solutions,
       benchmark_umap_method,
       compare_umap_solutions


# ============================================================
# Nearest-neighbor utilities
# ============================================================

function _evaluation_tree(
    X::AbstractMatrix{T},
) where {T<:AbstractFloat}
    data = permutedims(Matrix{T}(X))
    d = size(X, 2)

    if d <= 15
        return KDTree(data), data
    else
        return BallTree(data), data
    end
end


function _knn_excluding_self!(
    result::Vector{Int},
    tree,
    query::AbstractVector,
    self_index::Int,
    k::Int,
)
    idx, _ = knn(
        tree,
        query,
        k + 1,
        true,
    )

    count = 0

    @inbounds for j in idx
        j == self_index && continue

        count += 1
        result[count] = j

        count == k && break
    end

    count == k || error(
        "Nearest-neighbor search returned only $count " *
        "non-self neighbors; expected $k."
    )

    return result
end


function _make_anchor_indices(
    n::Int,
    sample_size::Union{Nothing,Int},
    seed::Union{Nothing,Int},
)
    if sample_size === nothing || sample_size >= n
        return collect(1:n)
    end

    sample_size > 0 || throw(
        ArgumentError(
            "sample_size must be positive."
        )
    )

    rng = seed === nothing ?
          Random.default_rng() :
          Random.MersenneTwister(seed)

    return randperm(rng, n)[1:sample_size]
end


function _squared_distances_from_anchor!(
    dist::Vector{Float32},
    X::Matrix{Float32},
    anchor::Int,
)
    n, d = size(X)

    @inbounds for j in 1:n
        s = 0.0f0

        for ell in 1:d
            z = X[anchor, ell] - X[j, ell]
            s = muladd(z, z, s)
        end

        dist[j] = s
    end

    # Rank 1 should refer to the closest non-self observation.
    dist[anchor] = -Inf32

    return dist
end


# ============================================================
# kNN preservation
# ============================================================

"""
    knn_preservation(
        X,
        Y;
        k=15,
        sample_size=nothing,
        seed=1,
    )

Compute

    P_k = 1 / (m*k) *
          sum_i |N_k^X(i) ∩ N_k^Y(i)|.

The result lies in `[0,1]`. Larger values are better.

When `sample_size=nothing`, all observations are used as anchors.
"""
function knn_preservation(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    k::Int = 15,
    sample_size::Union{Nothing,Int} = nothing,
    seed::Union{Nothing,Int} = 1,
)
    n = size(X, 1)

    size(Y, 1) == n || throw(
        ArgumentError(
            "X and Y must contain the same number of observations."
        )
    )

    size(Y, 2) == 2 || throw(
        ArgumentError(
            "Y must have exactly two columns."
        )
    )

    1 <= k < n || throw(
        ArgumentError(
            "k must satisfy 1 <= k < n."
        )
    )

    Xf = Matrix{Float32}(X)
    Yf = Matrix{Float32}(Y)

    tree_X, data_X = _evaluation_tree(Xf)
    tree_Y, data_Y = _evaluation_tree(Yf)

    anchors = _make_anchor_indices(
        n,
        sample_size,
        seed,
    )

    nx = Vector{Int}(undef, k)
    ny = Vector{Int}(undef, k)

    total_overlap = 0

    @inbounds for i in anchors
        _knn_excluding_self!(
            nx,
            tree_X,
            view(data_X, :, i),
            i,
            k,
        )

        _knn_excluding_self!(
            ny,
            tree_Y,
            view(data_Y, :, i),
            i,
            k,
        )

        overlap_i = 0

        for p in 1:k
            jp = ny[p]

            for q in 1:k
                if nx[q] == jp
                    overlap_i += 1
                    break
                end
            end
        end

        total_overlap += overlap_i
    end

    m = length(anchors)

    return (
        value = Float64(total_overlap) /
                Float64(m * k),

        k = k,
        n_anchors = m,
        total_overlap = total_overlap,
    )
end


# ============================================================
# Neighborhood recall
# ============================================================

"""
    neighborhood_recall(
        X,
        Y;
        high_k=15,
        low_k=50,
        sample_size=nothing,
        seed=1,
    )

Compute

    Recall(high_k @ low_k)
      = 1 / (m*high_k) *
        sum_i |N_high_k^X(i) ∩ N_low_k^Y(i)|.

When `high_k == low_k`, this is identical to kNN preservation.

The result lies in `[0,1]`. Larger values are better.
"""
function neighborhood_recall(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    high_k::Int = 15,
    low_k::Int = 50,
    sample_size::Union{Nothing,Int} = nothing,
    seed::Union{Nothing,Int} = 1,
)
    n = size(X, 1)

    size(Y) == (n, 2) || throw(
        ArgumentError(
            "Y must have size ($n, 2); received $(size(Y))."
        )
    )

    1 <= high_k < n || throw(
        ArgumentError(
            "high_k must satisfy 1 <= high_k < n."
        )
    )

    1 <= low_k < n || throw(
        ArgumentError(
            "low_k must satisfy 1 <= low_k < n."
        )
    )

    low_k >= high_k || throw(
        ArgumentError(
            "low_k must be at least high_k."
        )
    )

    Xf = Matrix{Float32}(X)
    Yf = Matrix{Float32}(Y)

    tree_X, data_X = _evaluation_tree(Xf)
    tree_Y, data_Y = _evaluation_tree(Yf)

    anchors = _make_anchor_indices(
        n,
        sample_size,
        seed,
    )

    nx = Vector{Int}(undef, high_k)
    ny = Vector{Int}(undef, low_k)

    total_overlap = 0

    @inbounds for i in anchors
        _knn_excluding_self!(
            nx,
            tree_X,
            view(data_X, :, i),
            i,
            high_k,
        )

        _knn_excluding_self!(
            ny,
            tree_Y,
            view(data_Y, :, i),
            i,
            low_k,
        )

        overlap_i = 0

        for p in 1:high_k
            jp = nx[p]

            for q in 1:low_k
                if ny[q] == jp
                    overlap_i += 1
                    break
                end
            end
        end

        total_overlap += overlap_i
    end

    m = length(anchors)

    return (
        value = Float64(total_overlap) /
                Float64(m * high_k),

        high_k = high_k,
        low_k = low_k,
        n_anchors = m,
        total_overlap = total_overlap,
    )
end


# ============================================================
# Trustworthiness
# ============================================================

"""
    sampled_trustworthiness(
        X,
        Y;
        k=15,
        sample_size=500,
        seed=1,
    )

Compute trustworthiness using sampled anchor observations.

For every low-dimensional top-k neighbor, its exact rank among all
high-dimensional observations is computed.

The result lies in `[0,1]`. Larger values are better.
"""
function sampled_trustworthiness(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    k::Int = 15,
    sample_size::Int = 500,
    seed::Union{Nothing,Int} = 1,
)
    n = size(X, 1)

    size(Y) == (n, 2) || throw(
        ArgumentError(
            "Y must have size ($n, 2); received $(size(Y))."
        )
    )

    1 <= k < n || throw(
        ArgumentError(
            "k must satisfy 1 <= k < n."
        )
    )

    2n - 3k - 1 > 0 || throw(
        ArgumentError(
            "Trustworthiness normalization requires " *
            "2n - 3k - 1 > 0."
        )
    )

    sample_size > 0 || throw(
        ArgumentError(
            "sample_size must be positive."
        )
    )

    Xf = Matrix{Float32}(X)
    Yf = Matrix{Float32}(Y)

    tree_Y, data_Y = _evaluation_tree(Yf)

    anchors = _make_anchor_indices(
        n,
        min(sample_size, n),
        seed,
    )

    low_neighbors = Vector{Int}(undef, k)
    dist_x = Vector{Float32}(undef, n)

    total_penalty = 0.0

    @inbounds for i in anchors
        _knn_excluding_self!(
            low_neighbors,
            tree_Y,
            view(data_Y, :, i),
            i,
            k,
        )

        _squared_distances_from_anchor!(
            dist_x,
            Xf,
            i,
        )

        for j in low_neighbors
            dij = dist_x[j]

            # Minimum rank under ties.
            rank_x = 1

            for ell in 1:n
                ell == i && continue

                if dist_x[ell] < dij
                    rank_x += 1
                end
            end

            if rank_x > k
                total_penalty += Float64(rank_x - k)
            end
        end
    end

    m = length(anchors)

    normalization =
        2.0 / (
            Float64(m) *
            Float64(k) *
            Float64(2n - 3k - 1)
        )

    value =
        1.0 -
        normalization * total_penalty

    return (
        value = clamp(value, 0.0, 1.0),
        k = k,
        n_anchors = m,
        penalty = total_penalty,
    )
end


# ============================================================
# Continuity
# ============================================================

"""
    sampled_continuity(
        X,
        Y;
        k=15,
        sample_size=500,
        seed=1,
    )

Compute continuity using sampled anchor observations.

For every high-dimensional top-k neighbor, its exact rank in the
low-dimensional embedding is computed.

The result lies in `[0,1]`. Larger values are better.
"""
function sampled_continuity(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    k::Int = 15,
    sample_size::Int = 500,
    seed::Union{Nothing,Int} = 1,
)
    n = size(X, 1)

    size(Y) == (n, 2) || throw(
        ArgumentError(
            "Y must have size ($n, 2); received $(size(Y))."
        )
    )

    1 <= k < n || throw(
        ArgumentError(
            "k must satisfy 1 <= k < n."
        )
    )

    2n - 3k - 1 > 0 || throw(
        ArgumentError(
            "Continuity normalization requires " *
            "2n - 3k - 1 > 0."
        )
    )

    sample_size > 0 || throw(
        ArgumentError(
            "sample_size must be positive."
        )
    )

    Xf = Matrix{Float32}(X)
    Yf = Matrix{Float32}(Y)

    tree_X, data_X = _evaluation_tree(Xf)

    anchors = _make_anchor_indices(
        n,
        min(sample_size, n),
        seed,
    )

    high_neighbors = Vector{Int}(undef, k)
    dist_y = Vector{Float32}(undef, n)

    total_penalty = 0.0

    @inbounds for i in anchors
        _knn_excluding_self!(
            high_neighbors,
            tree_X,
            view(data_X, :, i),
            i,
            k,
        )

        _squared_distances_from_anchor!(
            dist_y,
            Yf,
            i,
        )

        for j in high_neighbors
            dij = dist_y[j]

            # Minimum rank under ties.
            rank_y = 1

            for ell in 1:n
                ell == i && continue

                if dist_y[ell] < dij
                    rank_y += 1
                end
            end

            if rank_y > k
                total_penalty += Float64(rank_y - k)
            end
        end
    end

    m = length(anchors)

    normalization =
        2.0 / (
            Float64(m) *
            Float64(k) *
            Float64(2n - 3k - 1)
        )

    value =
        1.0 -
        normalization * total_penalty

    return (
        value = clamp(value, 0.0, 1.0),
        k = k,
        n_anchors = m,
        penalty = total_penalty,
    )
end


# ============================================================
# Rank utilities
# ============================================================

"""
Assign average ranks to a vector.

Tied values receive the average of their occupied rank positions.
"""
function _average_ranks(
    x::Vector{Float64},
)
    n = length(x)
    perm = sortperm(x)
    ranks = Vector{Float64}(undef, n)

    p = 1

    @inbounds while p <= n
        q = p
        xp = x[perm[p]]

        while q < n &&
              x[perm[q + 1]] == xp
            q += 1
        end

        average_rank =
            0.5 * Float64(p + q)

        for t in p:q
            ranks[perm[t]] = average_rank
        end

        p = q + 1
    end

    return ranks
end


# ============================================================
# Sampled distance rank correlation
# ============================================================

"""
    sampled_distance_rank_correlation(
        X,
        Y;
        n_pair_samples=100_000,
        seed=1,
    )

Uniformly sample non-self ordered point pairs and compute the Spearman
correlation between their high- and low-dimensional squared Euclidean
distances.

Squared distances have the same ranks as Euclidean distances and
avoid unnecessary square roots.

The result lies in `[-1,1]`. Larger values are better.
"""
function sampled_distance_rank_correlation(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    n_pair_samples::Int = 100_000,
    seed::Union{Nothing,Int} = 1,
)
    n, d = size(X)

    size(Y) == (n, 2) || throw(
        ArgumentError(
            "Y must have size ($n, 2); received $(size(Y))."
        )
    )

    n >= 2 || throw(
        ArgumentError(
            "At least two observations are required."
        )
    )

    n_pair_samples > 1 || throw(
        ArgumentError(
            "n_pair_samples must be greater than one."
        )
    )

    Xf = Matrix{Float32}(X)
    Yf = Matrix{Float32}(Y)

    rng = seed === nothing ?
          Random.default_rng() :
          Random.MersenneTwister(seed)

    dist_x = Vector{Float64}(
        undef,
        n_pair_samples,
    )

    dist_y = Vector{Float64}(
        undef,
        n_pair_samples,
    )

    @inbounds for s in 1:n_pair_samples
        i = rand(rng, 1:n)

        j = rand(
            rng,
            1:(n - 1),
        )

        j >= i && (j += 1)

        dx2 = 0.0

        for ell in 1:d
            z =
                Float64(Xf[i, ell]) -
                Float64(Xf[j, ell])

            dx2 = muladd(
                z,
                z,
                dx2,
            )
        end

        y1 =
            Float64(Yf[i, 1]) -
            Float64(Yf[j, 1])

        y2 =
            Float64(Yf[i, 2]) -
            Float64(Yf[j, 2])

        dist_x[s] = dx2

        dist_y[s] = muladd(
            y1,
            y1,
            y2 * y2,
        )
    end

    rank_x = _average_ranks(dist_x)
    rank_y = _average_ranks(dist_y)

    value = cor(rank_x, rank_y)

    return (
        value = Float64(value),
        n_pair_samples = n_pair_samples,
    )
end


# ============================================================
# Shared structural evaluation
# ============================================================

"""
    evaluate_embedding_structure(
        X,
        Y;
        k=15,
        recall_low_k=50,
        trust_sample_size=500,
        continuity_sample_size=500,
        preservation_sample_size=nothing,
        recall_sample_size=nothing,
        rank_pair_samples=100_000,
        metric_seed=1,
    )

Evaluate structural quality shared by UMAP, t-SNE, and other
dimensionality-reduction methods.
"""
function evaluate_embedding_structure(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    k::Int = 15,
    recall_low_k::Int = 50,

    trust_sample_size::Int = 500,
    continuity_sample_size::Int = 500,

    preservation_sample_size::Union{Nothing,Int} = nothing,
    recall_sample_size::Union{Nothing,Int} = nothing,

    rank_pair_samples::Int = 100_000,

    metric_seed::Union{Nothing,Int} = 1,
)
    n = size(X, 1)

    size(Y) == (n, 2) || throw(
        ArgumentError(
            "Y must have size ($n, 2); received $(size(Y))."
        )
    )

    1 <= k < n || throw(
        ArgumentError(
            "k must satisfy 1 <= k < n."
        )
    )

    recall_low_k >= k || throw(
        ArgumentError(
            "recall_low_k must be at least k."
        )
    )

    recall_low_k < n || throw(
        ArgumentError(
            "recall_low_k must be smaller than n."
        )
    )

    trust_sample_size > 0 || throw(
        ArgumentError(
            "trust_sample_size must be positive."
        )
    )

    continuity_sample_size > 0 || throw(
        ArgumentError(
            "continuity_sample_size must be positive."
        )
    )

    rank_pair_samples > 1 || throw(
        ArgumentError(
            "rank_pair_samples must be greater than one."
        )
    )

    trust = sampled_trustworthiness(
        X,
        Y;
        k = k,
        sample_size = trust_sample_size,
        seed = metric_seed,
    )

    continuity = sampled_continuity(
        X,
        Y;
        k = k,
        sample_size = continuity_sample_size,
        seed = metric_seed,
    )

    preservation = knn_preservation(
        X,
        Y;
        k = k,
        sample_size = preservation_sample_size,
        seed = metric_seed,
    )

    recall = neighborhood_recall(
        X,
        Y;
        high_k = k,
        low_k = recall_low_k,
        sample_size = recall_sample_size,
        seed = metric_seed,
    )

    rank_corr =
        sampled_distance_rank_correlation(
            X,
            Y;
            n_pair_samples = rank_pair_samples,
            seed = metric_seed,
        )

    random_overlap =
        Float64(k) /
        Float64(n - 1)

    lcmc =
        preservation.value -
        random_overlap

    return (
        trustworthiness = trust.value,
        continuity = continuity.value,

        knn_preservation = preservation.value,
        lcmc = lcmc,

        neighborhood_recall = recall.value,
        recall_high_k = recall.high_k,
        recall_low_k = recall.low_k,

        distance_rank_correlation =
            rank_corr.value,

        k = k,

        trust_anchors = trust.n_anchors,
        continuity_anchors =
            continuity.n_anchors,
        preservation_anchors =
            preservation.n_anchors,
        recall_anchors =
            recall.n_anchors,

        rank_pair_samples =
            rank_corr.n_pair_samples,
    )
end


# ============================================================
# UMAP solution evaluation
# ============================================================

@inline function _umap_objective_terms(
    s::Real,
    a::Real,
    b::Real,
    d2_floor::Real,
)
    sf = max(Float64(s), Float64(d2_floor))
    af = Float64(a)
    bf = Float64(b)

    z = af * exp(bf * log(sf))

    # q = 1 / (1 + a*s^b)
    #
    # -log(q) = log(1 + a*s^b)
    attractive = log1p(z)

    # -log(1-q)
    # = log(1 + 1/(a*s^b))
    repulsive = log1p(inv(max(z, eps(Float64))))

    return attractive, repulsive
end

function _validate_edge_graph(E, n::Int)
    for field in (:n, :src, :dst, :wt)
        hasproperty(E, field) || throw(
            ArgumentError(
                "E must contain a field named `$field`."
            )
        )
    end

    E.n == n || throw(
        ArgumentError(
            "Graph size E.n=$(E.n) does not match n=$n."
        )
    )

    ne = length(E.src)

    length(E.dst) == ne || throw(
        ArgumentError(
            "E.src and E.dst must have the same length."
        )
    )

    length(E.wt) == ne || throw(
        ArgumentError(
            "E.src and E.wt must have the same length."
        )
    )

    @inbounds for e in 1:ne
        i = E.src[e]
        j = E.dst[e]
        w = E.wt[e]

        1 <= i <= n || throw(
            ArgumentError(
                "E.src[$e]=$i lies outside 1:$n."
            )
        )

        1 <= j <= n || throw(
            ArgumentError(
                "E.dst[$e]=$j lies outside 1:$n."
            )
        )

        i != j || throw(
            ArgumentError(
                "Self-edge detected at edge $e."
            )
        )

        isfinite(w) || throw(
            ArgumentError(
                "E.wt[$e] is not finite."
            )
        )

        w >= 0 || throw(
            ArgumentError(
                "E.wt[$e] is negative."
            )
        )
    end

    return nothing
end

function _number_of_unordered_pairs_int(n::Int)
    if iseven(n)
        return div(n, 2) * (n - 1)
    else
        return n * div(n - 1, 2)
    end
end


"""
    expected_umap_loss(
        Y,
        E;
        a,
        b,
        gamma_input=5.0,
        n_pair_samples=1_000_000,
        seed=1,
        d2_floor=1e-12,
        exact_pairs=false,
    )

Evaluate the objective corresponding to the optimizer:

    gamma_internal = gamma_input / n

and

    Lγ(Y)
      = Σ_(i,j)∈E wᵢⱼ[-log(qᵢⱼ)]
        + gamma_internal *
          {Σ_(i<j)[-log(1-qᵢⱼ)]
           - Σ_(i,j)∈E wᵢⱼ[-log(1-qᵢⱼ)]}.

Equivalently,

    Lγ(Y)
      = Σ_E wᵢⱼ Aᵢⱼ
        + gamma_internal *
          [C(n,2) E_(i<j)(Rᵢⱼ)
           - Σ_E wᵢⱼ Rᵢⱼ].

The expectation is estimated by uniformly sampling pairs from all i != j.
Since the pair contribution is symmetric, this is equivalent to uniform
sampling over unordered pairs i < j.

When `exact_pairs=true`, all n(n-1)/2 pairs are evaluated exactly.
This should only be used for relatively small n.
"""
function expected_umap_loss(
    Y::AbstractMatrix{<:Real},
    E;
    a::Real,
    b::Real,
    gamma_input::Real = 5.0,
    n_pair_samples::Int = 1_000_000,
    seed::Union{Nothing,Int} = 1,
    d2_floor::Real = 1e-12,
    exact_pairs::Bool = false,
)
    n = size(Y, 1)

    size(Y, 2) == 2 || throw(
        ArgumentError(
            "Y must have exactly two columns."
        )
    )

    n >= 2 || throw(
        ArgumentError(
            "At least two observations are required."
        )
    )

    _validate_edge_graph(E, n)

    a > 0 || throw(ArgumentError("a must be positive."))
    b > 0 || throw(ArgumentError("b must be positive."))
    gamma_input >= 0 || throw(
        ArgumentError("gamma_input must be nonnegative.")
    )

    if !exact_pairs
        n_pair_samples > 0 || throw(
            ArgumentError("n_pair_samples must be positive.")
        )
    end

    gamma_internal = Float64(gamma_input) / Float64(n)

    # --------------------------------------------------------
    # Edge contribution
    #
    # attractive:
    #     Σ_E w_ij A_ij
    #
    # repulsive correction:
    #     Σ_E w_ij R_ij
    # --------------------------------------------------------
    edge_attractive = 0.0
    edge_repulsive_correction = 0.0

    @inbounds for k in eachindex(E.src)
        i = E.src[k]
        j = E.dst[k]
        w = Float64(E.wt[k])

        dx = Float64(Y[i, 1]) - Float64(Y[j, 1])
        dy = Float64(Y[i, 2]) - Float64(Y[j, 2])
        s = dx * dx + dy * dy

        Aij, Rij = _umap_objective_terms(
            s,
            a,
            b,
            d2_floor,
        )

        edge_attractive += w * Aij
        edge_repulsive_correction += w * Rij
    end

    total_pairs = _number_of_unordered_pairs_int(n)

    # --------------------------------------------------------
    # Compute or estimate:
    #
    #     E_{i<j}[R_ij]
    # --------------------------------------------------------
    pair_repulsive_sum = 0.0
    effective_samples = 0

    if exact_pairs
        @inbounds for i in 1:(n - 1)
            yi1 = Float64(Y[i, 1])
            yi2 = Float64(Y[i, 2])

            for j in (i + 1):n
                dx = yi1 - Float64(Y[j, 1])
                dy = yi2 - Float64(Y[j, 2])
                s = dx * dx + dy * dy

                _, Rij = _umap_objective_terms(
                    s,
                    a,
                    b,
                    d2_floor,
                )

                pair_repulsive_sum += Rij
            end
        end

        effective_samples = total_pairs
        mean_pair_repulsive =
            pair_repulsive_sum / Float64(total_pairs)

        all_pair_repulsive = pair_repulsive_sum
    else
        rng = seed === nothing ?
              Random.default_rng() :
              Random.MersenneTwister(seed)

        @inbounds for _ in 1:n_pair_samples
            # Uniformly sample i != j.
            i = rand(rng, 1:n)
            j = rand(rng, 1:(n - 1))

            # Map j from 1:(n-1) into {1,...,n} \ {i}.
            j >= i && (j += 1)

            dx = Float64(Y[i, 1]) - Float64(Y[j, 1])
            dy = Float64(Y[i, 2]) - Float64(Y[j, 2])
            s = dx * dx + dy * dy

            _, Rij = _umap_objective_terms(
                s,
                a,
                b,
                d2_floor,
            )

            pair_repulsive_sum += Rij
        end

        effective_samples = n_pair_samples
        mean_pair_repulsive =
            pair_repulsive_sum / Float64(n_pair_samples)

        all_pair_repulsive =
            Float64(total_pairs) * mean_pair_repulsive
    end

    repulsive_unscaled =
        all_pair_repulsive - edge_repulsive_correction

    repulsive_loss =
        gamma_internal * repulsive_unscaled

    total_loss =
        edge_attractive + repulsive_loss

    return (
        total = total_loss,

        # Convenient normalization for comparisons across n.
        per_point = total_loss / Float64(n),
        per_pair = total_loss / Float64(total_pairs),

        attractive = edge_attractive,
        repulsive = repulsive_loss,

        all_pair_repulsive = all_pair_repulsive,
        edge_repulsive_correction = edge_repulsive_correction,
        mean_pair_repulsive = mean_pair_repulsive,

        gamma_input = Float64(gamma_input),
        gamma_internal = gamma_internal,

        total_pairs = total_pairs,
        pair_samples = effective_samples,
        exact_pairs = exact_pairs,
    )
end

# ============================================================
# Unified UMAP evaluation
# ============================================================

"""
    evaluate_umap_solution(
        X,
        Y,
        E;
        a,
        b,
        gamma_input=5.0,
        runtime=NaN,
        k=15,
        recall_low_k=50,
        n_pair_samples=1_000_000,
        exact_loss_pairs=false,
        trust_sample_size=500,
        continuity_sample_size=500,
        preservation_sample_size=nothing,
        recall_sample_size=nothing,
        rank_pair_samples=100_000,
        metric_seed=1,
        d2_floor=1e-12,
    )

Evaluate UMAP objective quality, structural preservation, and runtime.
"""
function evaluate_umap_solution(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    E;
    a::Real,
    b::Real,
    gamma_input::Real = 5.0,
    runtime::Real = NaN,

    k::Int = 15,
    recall_low_k::Int = 50,

    n_pair_samples::Int = 1_000_000,
    exact_loss_pairs::Bool = false,

    trust_sample_size::Int = 500,
    continuity_sample_size::Int = 500,

    preservation_sample_size::Union{Nothing,Int} = nothing,
    recall_sample_size::Union{Nothing,Int} = nothing,

    rank_pair_samples::Int = 100_000,

    metric_seed::Union{Nothing,Int} = 1,
    d2_floor::Real = 1e-12,
)
    loss = expected_umap_loss(
        Y,
        E;
        a = a,
        b = b,
        gamma_input = gamma_input,
        n_pair_samples = n_pair_samples,
        seed = metric_seed,
        d2_floor = d2_floor,
        exact_pairs = exact_loss_pairs,
    )

    structure = evaluate_embedding_structure(
        X,
        Y;
        k = k,
        recall_low_k = recall_low_k,
        trust_sample_size =
            trust_sample_size,
        continuity_sample_size =
            continuity_sample_size,
        preservation_sample_size =
            preservation_sample_size,
        recall_sample_size =
            recall_sample_size,
        rank_pair_samples =
            rank_pair_samples,
        metric_seed = metric_seed,
    )

    return merge(
        (
            method = :umap,

            runtime_sec = Float64(runtime),

            a = Float64(a),
            b = Float64(b),

            loss = loss.total,
            loss_per_point = loss.per_point,
            loss_per_pair = loss.per_pair,
            loss_per_all_pair = loss.per_pair,

            attractive_loss = loss.attractive,
            repulsive_loss = loss.repulsive,
            mean_pair_repulsive = loss.mean_pair_repulsive,

            gamma_input = loss.gamma_input,
            gamma_internal = loss.gamma_internal,

            graph_edges = length(E.src),
            graph_weight_sum = Float64(sum(E.wt)),

            pair_samples = loss.pair_samples,
            exact_loss_pairs = loss.exact_pairs,
        ),
        structure,
    )
end


# ============================================================
# t-SNE KL divergence
# ============================================================


"""
    evaluate_tsne_kl(
        Y,
        E;
        normalization_constant=nothing,
        exact_normalization=false,
        n_pair_samples=1_000_000,
        seed=1,
        check_probability_mass=true,
        probability_mass_atol=1e-4,
        probability_mass_rtol=1e-4,
    )

Evaluate the standard t-SNE KL divergence

    KL(P || Q) = sum_{i != j} p_ij log(p_ij / q_ij).

The graph `E` must contain the fields

    E.n
    E.src
    E.dst
    E.wt

and must store each undirected edge once. The value `E.wt[e]`
must equal the symmetric probability `p_ij` for one ordered
direction. Edge contributions are consequently multiplied by two.

For large datasets, the normalization constant should be estimated
with sampled pairs by leaving `exact_normalization=false`.

A precomputed normalization constant, for example one produced by
the FFT backend, may be passed through `normalization_constant`.
"""
function evaluate_tsne_kl(
    Y::AbstractMatrix{<:Real},
    E;
    normalization_constant::Union{Nothing,Real} = nothing,
    exact_normalization::Bool = false,
    n_pair_samples::Int = 1_000_000,
    seed::Union{Nothing,Int} = 1,

    check_probability_mass::Bool = true,
    probability_mass_atol::Real = 1e-4,
    probability_mass_rtol::Real = 1e-4,
)
    n = size(Y, 1)

    size(Y, 2) == 2 || throw(
        ArgumentError(
            "Y must have exactly two columns."
        )
    )

    n >= 2 || throw(
        ArgumentError(
            "At least two observations are required."
        )
    )

    _validate_edge_graph(E, n)

    E.n == n || throw(
        ArgumentError(
            "Graph size E.n=$(E.n) does not match size(Y,1)=$n."
        )
    )

    n >= 2 || throw(
        ArgumentError(
            "At least two observations are required."
        )
    )

    probability_mass_atol >= 0 || throw(
        ArgumentError(
            "probability_mass_atol must be nonnegative."
        )
    )

    probability_mass_rtol >= 0 || throw(
        ArgumentError(
            "probability_mass_rtol must be nonnegative."
        )
    )

    Yf = Matrix{Float64}(Y)

    local Z::Float64
    local pair_samples
    local exact_Z::Bool
    local normalization_source::Symbol

    # --------------------------------------------------------
    # t-SNE normalization:
    #
    # Z = sum_{i != j} 1 / (1 + ||y_i-y_j||²).
    # --------------------------------------------------------

    if normalization_constant !== nothing
        Z = Float64(normalization_constant)

        isfinite(Z) && Z > 0 || throw(
            ArgumentError(
                "normalization_constant must be finite and positive."
            )
        )

        pair_samples = 0
        exact_Z = false
        normalization_source = :provided

    elseif exact_normalization
        Z_acc = 0.0

        @inbounds for j in 2:n
            yj1 = Yf[j, 1]
            yj2 = Yf[j, 2]

            for i in 1:(j - 1)
                dx = Yf[i, 1] - yj1
                dy = Yf[i, 2] - yj2

                d2 = muladd(
                    dx,
                    dx,
                    dy * dy,
                )

                # Both ordered pairs (i,j) and (j,i).
                Z_acc +=
                    2.0 /
                    (1.0 + d2)
            end
        end

        Z = max(
            Z_acc,
            floatmin(Float64),
        )

        pair_samples =
            _number_of_unordered_pairs_int(n)

        exact_Z = true
        normalization_source = :exact

    else
        n_pair_samples > 0 || throw(
            ArgumentError(
                "n_pair_samples must be positive."
            )
        )

        rng = seed === nothing ?
              Random.default_rng() :
              Random.MersenneTwister(seed)

        mean_kernel = 0.0

        @inbounds for s in 1:n_pair_samples
            i = rand(rng, 1:n)

            j = rand(
                rng,
                1:(n - 1),
            )

            j >= i && (j += 1)

            dx =
                Yf[i, 1] -
                Yf[j, 1]

            dy =
                Yf[i, 2] -
                Yf[j, 2]

            d2 = muladd(
                dx,
                dx,
                dy * dy,
            )

            mean_kernel +=
                1.0 /
                (1.0 + d2)
        end

        mean_kernel /=
            Float64(n_pair_samples)

        # Sampling is uniform over ordered non-self pairs.
        Z =
            Float64(n) *
            Float64(n - 1) *
            mean_kernel

        Z = max(
            Z,
            floatmin(Float64),
        )

        pair_samples =
            n_pair_samples

        exact_Z = false
        normalization_source = :sampled
    end

    logZ = log(Z)

    # --------------------------------------------------------
    # Sparse P contribution
    # --------------------------------------------------------

    entropy_term = 0.0
    distance_term = 0.0
    probability_mass = 0.0

    @inbounds for e in eachindex(E.src)
        i = E.src[e]
        j = E.dst[e]
        pij = Float64(E.wt[e])

        # Zero weights do not contribute to KL.
        pij > 0.0 || continue

        dx = Yf[i, 1] - Yf[j, 1]
        dy = Yf[i, 2] - Yf[j, 2]
        d2 = muladd(dx, dx, dy * dy)

        mass = 2.0 * pij

        probability_mass += mass
        entropy_term += mass * log(pij)
        distance_term += mass * log1p(d2)
    end

    if check_probability_mass &&
       !isapprox(
            probability_mass,
            1.0;
            atol = Float64(probability_mass_atol),
            rtol = Float64(probability_mass_rtol),
       )

        @warn(
            "The t-SNE probability mass is not approximately one. " *
            "Check whether E.wt stores symmetric p_ij values and " *
            "whether each undirected edge is stored exactly once.",
            probability_mass = probability_mass,
            expected_probability_mass = 1.0,
        )
    end

    normalization_term =
        probability_mass * logZ

    kl =
        entropy_term +
        distance_term +
        normalization_term

    return (
        total = kl,
        per_point = kl / Float64(n),

        entropy_term =
            entropy_term,

        attractive_distance_term =
            distance_term,

        normalization_term =
            normalization_term,

        normalization_constant =
            Z,

        log_normalization_constant =
            logZ,

        probability_mass =
            probability_mass,

        pair_samples =
            pair_samples,

        exact_normalization =
            exact_Z,

        normalization_source =
            normalization_source,
    )
end


# ============================================================
# Unified t-SNE evaluation
# ============================================================

"""
    evaluate_tsne_solution(
        X,
        Y,
        E;
        runtime=NaN,
        k=15,
        recall_low_k=50,
        exact_kl_normalization=false,
        kl_pair_samples=1_000_000,
        normalization_constant=nothing,
        trust_sample_size=500,
        continuity_sample_size=500,
        preservation_sample_size=nothing,
        recall_sample_size=nothing,
        rank_pair_samples=100_000,
        metric_seed=1,
    )

Evaluate t-SNE KL divergence, structural preservation, and runtime.

The same graph `E`, pair sample count, and metric seed should be used
when comparing different t-SNE embeddings.
"""
function evaluate_tsne_solution(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    E;
    runtime::Real = NaN,

    k::Int = 15,
    recall_low_k::Int = 50,

    exact_kl_normalization::Bool = false,
    kl_pair_samples::Int = 1_000_000,

    normalization_constant::Union{Nothing,Real} = nothing,

    trust_sample_size::Int = 500,
    continuity_sample_size::Int = 500,

    preservation_sample_size::Union{Nothing,Int} = nothing,
    recall_sample_size::Union{Nothing,Int} = nothing,

    rank_pair_samples::Int = 100_000,

    metric_seed::Union{Nothing,Int} = 1,

    check_probability_mass::Bool = true,
    probability_mass_atol::Real = 1e-4,
    probability_mass_rtol::Real = 1e-4,
)
    kl = evaluate_tsne_kl(
        Y,
        E;
        normalization_constant =
            normalization_constant,

        exact_normalization =
            exact_kl_normalization,

        n_pair_samples =
            kl_pair_samples,

        seed =
            metric_seed,

        check_probability_mass =
            check_probability_mass,

        probability_mass_atol =
            probability_mass_atol,

        probability_mass_rtol =
            probability_mass_rtol,
    )

    structure = evaluate_embedding_structure(
        X,
        Y;
        k = k,
        recall_low_k = recall_low_k,

        trust_sample_size =
            trust_sample_size,

        continuity_sample_size =
            continuity_sample_size,

        preservation_sample_size =
            preservation_sample_size,

        recall_sample_size =
            recall_sample_size,

        rank_pair_samples =
            rank_pair_samples,

        metric_seed =
            metric_seed,
    )

    return merge(
        (
            method = :tsne,

            runtime_sec =
                Float64(runtime),

            kl_divergence =
                kl.total,

            kl_per_point =
                kl.per_point,

            entropy_term =
                kl.entropy_term,

            attractive_distance_term =
                kl.attractive_distance_term,

            normalization_term =
                kl.normalization_term,

            normalization_constant =
                kl.normalization_constant,

            log_normalization_constant =
                kl.log_normalization_constant,

            probability_mass =
                kl.probability_mass,

            kl_pair_samples =
                kl.pair_samples,

            exact_kl_normalization =
                kl.exact_normalization,

            normalization_source =
                kl.normalization_source,
        ),
        structure,
    )
end


# ============================================================
# Runtime benchmark
# ============================================================

"""
    benchmark_embedding_method(
        f;
        warmup=true,
        repeats=5,
    )

Benchmark an embedding method and return its median and minimum
runtime.

The function `f()` may return either

    Y

or a tuple whose first element is the embedding, for example

    (Y, history)

or

    (Y, history, graph).
"""
function benchmark_embedding_method(
    f::F;
    warmup::Bool = true,
    repeats::Int = 5,
) where {F}
    repeats > 0 || throw(
        ArgumentError(
            "repeats must be positive."
        )
    )

    if warmup
        f()
        GC.gc()
    end

    runtimes =
        Vector{Float64}(
            undef,
            repeats,
        )

    final_result = nothing

    for r in 1:repeats
        GC.gc()

        elapsed = @elapsed begin
            final_result = f()
        end

        runtimes[r] = elapsed
    end

    embedding =
        if final_result isa Tuple
            final_result[1]
        else
            final_result
        end

    return (
        embedding = embedding,

        runtime_median =
            median(runtimes),

        runtime_minimum =
            minimum(runtimes),

        runtimes =
            runtimes,

        result =
            final_result,
    )
end


# ============================================================
# Objective helpers
# ============================================================

@inline function _objective_kind(
    metrics,
)
    if hasproperty(
        metrics,
        :kl_divergence,
    )
        return :tsne
    elseif hasproperty(
        metrics,
        :loss,
    )
        return :umap
    else
        return :unknown
    end
end


@inline function _objective_name(
    metrics,
)
    kind = _objective_kind(metrics)

    if kind === :tsne
        return "KL divergence"
    elseif kind === :umap
        return "UMAP loss"
    else
        return "Objective"
    end
end


@inline function _objective_value(
    metrics,
)
    kind = _objective_kind(metrics)

    if kind === :tsne
        return metrics.kl_divergence
    elseif kind === :umap
        return metrics.loss
    else
        throw(
            ArgumentError(
                "Metrics object does not contain a recognized objective."
            )
        )
    end
end


@inline function _objective_per_point(
    metrics,
)
    kind = _objective_kind(metrics)

    if kind === :tsne
        return metrics.kl_per_point
    elseif kind === :umap
        return metrics.loss_per_point
    else
        return NaN
    end
end


# ============================================================
# Compare two evaluated solutions
# ============================================================

"""
    compare_embedding_solutions(
        name1,
        metrics1,
        name2,
        metrics2,
    )

Compare two UMAP solutions or two t-SNE solutions.

UMAP loss and t-SNE KL divergence are different objectives and are
therefore not compared directly. Both inputs must correspond to the
same objective type.

For valid objective comparisons, the two solutions must also use the
same high-dimensional graph and the same objective parameters.
"""
function compare_embedding_solutions(
    name1::AbstractString,
    metrics1,
    name2::AbstractString,
    metrics2,
)
    kind1 = _objective_kind(metrics1)
    kind2 = _objective_kind(metrics2)

    kind1 !== :unknown || throw(
        ArgumentError(
            "metrics1 does not contain a recognized objective."
        )
    )

    kind2 !== :unknown || throw(
        ArgumentError(
            "metrics2 does not contain a recognized objective."
        )
    )

    kind1 == kind2 || throw(
        ArgumentError(
            "Objectives are not directly comparable: " *
            "$(_objective_name(metrics1)) versus " *
            "$(_objective_name(metrics2)). " *
            "Compare two UMAP solutions or two t-SNE solutions."
        )
    )
    
    if kind1 === :umap
        isapprox(
            metrics1.a,
            metrics2.a;
            atol = 0.0,
            rtol = 1e-12,
        ) || throw(
            ArgumentError(
                "The UMAP solutions use different a values: " *
                "$(metrics1.a) versus $(metrics2.a)."
            )
        )

        isapprox(
            metrics1.b,
            metrics2.b;
            atol = 0.0,
            rtol = 1e-12,
        ) || throw(
            ArgumentError(
                "The UMAP solutions use different b values: " *
                "$(metrics1.b) versus $(metrics2.b)."
            )
        )

        isapprox(
            metrics1.gamma_input,
            metrics2.gamma_input;
            atol = 0.0,
            rtol = 1e-12,
        ) || throw(
            ArgumentError(
                "The UMAP solutions use different gamma_input values: " *
                "$(metrics1.gamma_input) versus " *
                "$(metrics2.gamma_input)."
            )
        )
    end
    
    if kind1 === :tsne
        metrics1.graph_edges == metrics2.graph_edges || throw(
            ArgumentError(
                "The t-SNE evaluations use graphs with different " *
                "numbers of edges."
            )
        )

        isapprox(
            metrics1.graph_weight_sum,
            metrics2.graph_weight_sum;
            atol = 1e-10,
            rtol = 1e-8,
        ) || throw(
            ArgumentError(
                "The t-SNE evaluations use graphs with different " *
                "total probability weights."
            )
        )
    end

    if metrics1.recall_high_k !=
       metrics2.recall_high_k ||
       metrics1.recall_low_k !=
       metrics2.recall_low_k

        throw(
            ArgumentError(
                "Neighborhood recall settings differ: " *
                "$(metrics1.recall_high_k)@" *
                "$(metrics1.recall_low_k) versus " *
                "$(metrics2.recall_high_k)@" *
                "$(metrics2.recall_low_k)."
            )
        )
    end

    metrics1.k == metrics2.k || throw(
        ArgumentError(
            "The two solutions use different k values: " *
            "$(metrics1.k) versus $(metrics2.k)."
        )
    )

    objective_name =
        _objective_name(metrics1)

    obj1 =
        _objective_value(metrics1)

    obj2 =
        _objective_value(metrics2)

    objpp1 =
        _objective_per_point(metrics1)

    objpp2 =
        _objective_per_point(metrics2)

    @printf(
        "%-32s %14s %14s\n",
        "Metric",
        name1,
        name2,
    )

    println("-"^64)

    @printf(
        "%-32s %14.6e %14.6e\n",
        objective_name,
        obj1,
        obj2,
    )

    if kind1 === :umap &&
       isfinite(objpp1) &&
       isfinite(objpp2)

        @printf(
            "%-32s %14.6e %14.6e\n",
            objective_name * " per point",
            objpp1,
            objpp2,
        )
    end

    @printf(
        "%-32s %14.6f %14.6f\n",
        "Trustworthiness",
        metrics1.trustworthiness,
        metrics2.trustworthiness,
    )

    @printf(
        "%-32s %14.6f %14.6f\n",
        "Continuity",
        metrics1.continuity,
        metrics2.continuity,
    )

    @printf(
        "%-32s %14.6f %14.6f\n",
        "kNN preservation",
        metrics1.knn_preservation,
        metrics2.knn_preservation,
    )

    @printf(
        "%-32s %14.6f %14.6f\n",
        "LCMC",
        metrics1.lcmc,
        metrics2.lcmc,
    )

    recall_label = @sprintf(
        "Recall high-%d @ low-%d",
        metrics1.recall_high_k,
        metrics1.recall_low_k,
    )

    @printf(
        "%-32s %14.6f %14.6f\n",
        recall_label,
        metrics1.neighborhood_recall,
        metrics2.neighborhood_recall,
    )

    @printf(
        "%-32s %14.6f %14.6f\n",
        "Distance rank correlation",
        metrics1.distance_rank_correlation,
        metrics2.distance_rank_correlation,
    )

    @printf(
        "%-32s %14.6f %14.6f\n",
        "Runtime (seconds)",
        metrics1.runtime_sec,
        metrics2.runtime_sec,
    )

    println()

    objective_winner =
        obj1 <= obj2 ?
        name1 :
        name2

    trust_winner =
        metrics1.trustworthiness >=
        metrics2.trustworthiness ?
        name1 :
        name2

    continuity_winner =
        metrics1.continuity >=
        metrics2.continuity ?
        name1 :
        name2

    preservation_winner =
        metrics1.knn_preservation >=
        metrics2.knn_preservation ?
        name1 :
        name2

    recall_winner =
        metrics1.neighborhood_recall >=
        metrics2.neighborhood_recall ?
        name1 :
        name2

    rank_winner =
        metrics1.distance_rank_correlation >=
        metrics2.distance_rank_correlation ?
        name1 :
        name2

    runtime_winner =
        if isfinite(metrics1.runtime_sec) &&
           isfinite(metrics2.runtime_sec)

            metrics1.runtime_sec <=
            metrics2.runtime_sec ?
            name1 :
            name2
        else
            "not available"
        end

    println(
        "Lower objective:              ",
        objective_winner,
    )

    println(
        "Higher trustworthiness:       ",
        trust_winner,
    )

    println(
        "Higher continuity:            ",
        continuity_winner,
    )

    println(
        "Higher kNN preservation:      ",
        preservation_winner,
    )

    println(
        "Higher neighborhood recall:   ",
        recall_winner,
    )

    println(
        "Higher rank correlation:      ",
        rank_winner,
    )

    println(
        "Lower runtime:                ",
        runtime_winner,
    )

    return (
        lower_objective =
            objective_winner,

        higher_trustworthiness =
            trust_winner,

        higher_continuity =
            continuity_winner,

        higher_knn_preservation =
            preservation_winner,

        higher_neighborhood_recall =
            recall_winner,

        higher_rank_correlation =
            rank_winner,

        lower_runtime =
            runtime_winner,
    )
end


# ============================================================
# Backward-compatible UMAP aliases
# ============================================================

benchmark_umap_method(
    args...;
    kwargs...,
) = benchmark_embedding_method(
    args...;
    kwargs...,
)


compare_umap_solutions(
    args...;
    kwargs...,
) = compare_embedding_solutions(
    args...;
    kwargs...,
)