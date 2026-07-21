# Evaluation Metrics

SNAP provides a unified framework for evaluating optimization quality, neighborhood preservation, geometric fidelity, and computational efficiency of two-dimensional embeddings.

The following example evaluates a t-SNE embedding.

```julia
metrics = SNAP.evaluate_tsne_solution(
    X,
    Y;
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

where

- `X` is the original high-dimensional dataset;
- `Y` is the two-dimensional embedding.

The returned object contains optimization statistics, neighborhood preservation metrics, geometric quality measures, and runtime information.

---

# Returned Metrics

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

# Optimization Objective

```julia
metrics.loss
```

returns the evaluated **t-SNE KL divergence**

$begin:math:display$
\\mathrm\{KL\}\(P\\\|Q\)\.
$end:math:display$

Lower values indicate better optimization of the t-SNE objective.

---

# Local Neighborhood Metrics

## Trustworthiness

```julia
metrics.trustworthiness
```

Measures whether the embedding introduces false neighbors.

Values lie in **[0,1]**, and larger values indicate fewer severe false neighbors.

---

## Continuity

```julia
metrics.continuity
```

Measures whether true high-dimensional neighbors remain close after embedding.

Values lie in **[0,1]**, and larger values indicate better preservation.

Trustworthiness and continuity are complementary:

- **Trustworthiness** penalizes false neighbors.
- **Continuity** penalizes missing true neighbors.

---

## kNN Preservation

```julia
metrics.knn_preservation
```

Measures the exact overlap between the original and embedded top-`k` neighborhoods.

Values lie in **[0,1]**.

For example,

```
k = 15
kNN preservation = 0.40
```

means that approximately

```
15 × 0.40 ≈ 6
```

original nearest neighbors remain in the embedded top-15 neighborhood.

This metric is stricter than trustworthiness and continuity.

---

## Neighborhood Recall

```julia
metrics.neighborhood_recall
```

Measures whether the original top-`k` neighbors remain inside a larger low-dimensional neighborhood.

For example,

```julia
k = 15
recall_low_k = 50
```

computes

```
Recall(15@50)
```

which measures the fraction of the original 15 nearest neighbors that remain within the first 50 neighbors in the embedding.

If kNN preservation decreases slightly while Recall(15@50) remains high, the neighbors are still nearby but have undergone minor rank rearrangements.

---

## LCMC

```julia
metrics.lcmc
```

The Local Continuity Meta-Criterion corrects kNN preservation by subtracting the overlap expected under a random embedding.

For the same dataset and neighborhood size, LCMC and kNN preservation induce the same ordering of embedding methods.

---

# Global Geometry

## Distance Rank Correlation

```julia
metrics.distance_rank_correlation
```

Measures the Spearman correlation between sampled pairwise distance rankings in the original and embedded spaces.

Values lie in **[-1,1]**.

Higher values indicate better preservation of medium- and long-range geometry.

---

# Runtime

```julia
metrics.runtime_sec
```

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

# Example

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

For fair comparisons, all methods should use the same

```julia
metric_seed
```

together with identical sampling parameters.
