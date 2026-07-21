# t-SNE Example

SNAP separates graph construction from optimization. This allows multiple optimization algorithms to reuse the same nearest-neighbor graph.

## Build the Graph

Construct the symmetric t-SNE affinity graph.

```julia
using SNAP

E = SNAP.SparseNewtonTSNE.build_tsne_graph(
    X;
    T = Float32,
    perplexity = 50,
    k = 150,
    graph_backend = :hnsw,
    verbose = true,
)
```

The graph only needs to be constructed once and can be reused for multiple optimization runs.

---

## Optimize the Embedding

```julia
Y_snap, history = SNAP.SparseNewtonTSNE.sparse_newton_tsne_optimize(
    X,
    E;
    T = Float32,

    init = :pca,
    maxiter = 100,

    stop_lying_iter = 3,
    early_exag = 12.0,

    mu = 1e-3,

    Kcg = 10,
    cg_tol = 1e-2,
    cg_maxit = 30,
    warm = true,

    repulsive_method = :fft,

    fft_nip = 3,
    fft_intervals_per_integer = 1.0,
    fft_min_num_intervals = 50,

    verbose = true,
    log_every = 10,
)
```

The returned values are

```julia
Y_snap
history
```

where

- `Y_snap` is the final two-dimensional embedding;
- `history` stores intermediate embeddings recorded during optimization.

---

## One-Line Interface

For convenience, graph construction and optimization can be performed together.

```julia
Y_snap, history = SNAP.SparseNewtonTSNE.sparse_newton_tsne(
    X;
    T = Float32,

    perplexity = 50,
    k = 150,

    init = :pca,

    maxiter = 100,
    stop_lying_iter = 3,
    early_exag = 12.0,

    mu = 1e-3,

    Kcg = 10,
    cg_tol = 1e-2,
    cg_maxit = 30,

    repulsive_method = :fft,
)
```

Internally, this is equivalent to

```julia
E = SNAP.SparseNewtonTSNE.build_tsne_graph(...)

Y_snap, history = SNAP.SparseNewtonTSNE.sparse_newton_tsne_optimize(
    X,
    E;
    ...
)
```

---

# Evaluation Metrics

SNAP provides a unified framework for evaluating optimization quality, neighborhood preservation, geometric fidelity, and computational efficiency of low-dimensional embeddings.

```julia
metrics = SNAP.evaluate_tsne_solution(
    X,
    Y_snap;
    perplexity = 50,
    runtime = runtime,
    k = 15,
    recall_low_k = 50,
    trust_sample_size = 500,
    continuity_sample_size = 500,
    preservation_sample_size = 1000,
    recall_sample_size = 1000,
    rank_pair_samples = 100_000,
    metric_seed = 2026,
)
```

The returned object contains

```julia
metrics.loss
metrics.loss_per_point

metrics.trustworthiness
metrics.continuity
metrics.knn_preservation
metrics.neighborhood_recall
metrics.lcmc
metrics.distance_rank_correlation

metrics.runtime_sec
```

---

## KL Divergence

```julia
metrics.loss
```

returns the evaluated t-SNE objective

$begin:math:display$
\\mathrm\{KL\}\(P\\\|Q\)\.
$end:math:display$

Smaller values indicate better optimization.

---

## Trustworthiness

```julia
metrics.trustworthiness
```

Measures whether the embedding introduces false neighbors.

Values lie in **[0,1]**, with larger values indicating better local structure preservation.

---

## Continuity

```julia
metrics.continuity
```

Measures whether original neighbors remain close after embedding.

Higher values are better.

Trustworthiness and continuity are complementary:

- **Trustworthiness** penalizes false neighbors.
- **Continuity** penalizes missing true neighbors.

---

## kNN Preservation

```julia
metrics.knn_preservation
```

Measures the exact overlap between the original and embedded top-`k` neighborhoods.

For example,

```
k = 15
kNN preservation = 0.40
```

means that approximately

```
15 × 0.40 ≈ 6
```

original nearest neighbors remain among the first 15 embedded neighbors.

---

## Neighborhood Recall

```julia
metrics.neighborhood_recall
```

Measures whether the original top-`k` neighbors remain inside a larger embedded neighborhood.

For example,

```julia
k = 15
recall_low_k = 50
```

computes

```
Recall(15@50)
```

A high Recall(15@50) together with a lower kNN preservation indicates that neighbors have undergone only minor rank changes rather than being completely lost.

---

## LCMC

```julia
metrics.lcmc
```

The Local Continuity Meta-Criterion corrects kNN preservation by subtracting the overlap expected under a random embedding.

---

## Distance Rank Correlation

```julia
metrics.distance_rank_correlation
```

Measures the Spearman correlation between sampled pairwise distance rankings in the original and embedded spaces.

Values lie in **[-1,1]**, with larger values indicating better preservation of medium- and long-range geometry.

---

## Runtime

```julia
metrics.runtime_sec
```

Reports the optimization runtime.

Embedding quality should always be interpreted together with computational cost.

---

# Recommended Metrics

For comparing different t-SNE optimization algorithms (for example, SNAP versus FIt-SNE), we recommend reporting

```julia
metrics.loss
metrics.trustworthiness
metrics.continuity
metrics.knn_preservation
metrics.neighborhood_recall
metrics.distance_rank_correlation
metrics.runtime_sec
```

These metrics summarize

- optimization quality;
- local neighborhood preservation;
- global geometric fidelity;
- computational efficiency.

No single metric completely characterizes an embedding.

---

# Example Comparison Table

```julia
using DataFrames

metrics_table = DataFrame(
    Method = ["FIt-SNE", "SNAP"],
    Symbol("KL divergence") => [
        metrics_fit.loss,
        metrics_snap.loss,
    ],
    Trustworthiness = [
        metrics_fit.trustworthiness,
        metrics_snap.trustworthiness,
    ],
    Symbol("Recall (15@50)") => [
        metrics_fit.neighborhood_recall,
        metrics_snap.neighborhood_recall,
    ],
    Continuity = [
        metrics_fit.continuity,
        metrics_snap.continuity,
    ],
    Symbol("Rank Corr.") => [
        metrics_fit.distance_rank_correlation,
        metrics_snap.distance_rank_correlation,
    ],
    Symbol("kNN Pres.") => [
        metrics_fit.knn_preservation,
        metrics_snap.knn_preservation,
    ],
    Runtime = [
        metrics_fit.runtime_sec,
        metrics_snap.runtime_sec,
    ],
)

display(metrics_table)
```

---

# Benchmarking

Use `BenchmarkTools.jl` to benchmark the optimization routine while reusing the precomputed graph.

```julia
using BenchmarkTools

@btime SNAP.SparseNewtonTSNE.sparse_newton_tsne_optimize(
    $X,
    $E;
    T = Float32,

    init = :pca,

    maxiter = 100,

    stop_lying_iter = 3,
    early_exag = 12.0,

    mu = 1e-3,

    Kcg = 10,
    cg_tol = 1e-2,
    cg_maxit = 30,

    repulsive_method = :fft,

    fft_nip = 3,
    fft_intervals_per_integer = 1.0,
    fft_min_num_intervals = 50,

    verbose = false,
)
```
