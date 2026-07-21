## Evaluation Metrics

`UMAPNewton` provides several metrics for evaluating the optimization quality, local neighborhood preservation, broader geometric structure, and computational efficiency of a two-dimensional embedding.

Assume that

- \(X\in\mathbb{R}^{n\times p}\) is the original high-dimensional dataset;
- \(Y\in\mathbb{R}^{n\times 2}\) is the low-dimensional embedding;
- \(N_k^X(i)\) denotes the \(k\) nearest neighbors of observation \(i\) in \(X\);
- \(N_k^Y(i)\) denotes the \(k\) nearest neighbors of observation \(i\) in \(Y\);
- \(r_X(i,j)\) and \(r_Y(i,j)\) denote the distance ranks of observation \(j\) relative to observation \(i\) in the high- and low-dimensional spaces, respectively.

The main evaluation function is

```julia
metrics = UMAPNewton.evaluate_umap_solution(
    X,
    Y,
    E;
    a = a_eval,
    b = b_eval,
    gamma_input = 5.0,
    runtime = runtime,
    k = 15,
    recall_low_k = 50,
    n_pair_samples = 1_000_000,
    trust_sample_size = 500,
    continuity_sample_size = 500,
    preservation_sample_size = 1000,
    recall_sample_size = 1000,
    rank_pair_samples = 100_000,
    metric_seed = 2026,
)
```

The returned object contains the following criteria.

### UMAP Objective

The evaluated UMAP objective is

\[
L_\gamma(Y)
=
\sum_{(i,j)\in E}
w_{ij}\bigl[-\log q_{ij}\bigr]
+
\frac{\gamma}{n}
\left[
\sum_{i<j}-\log(1-q_{ij})
-
\sum_{(i,j)\in E}
w_{ij}\bigl[-\log(1-q_{ij})\bigr]
\right],
\]

where

\[
q_{ij}
=
\frac{1}
{1+a\lVert y_i-y_j\rVert^{2b}}.
\]

The reported fields are

```julia
metrics.loss
metrics.loss_per_point
metrics.loss_per_pair
metrics.attractive_loss
metrics.repulsive_loss
```

A lower objective value indicates that the embedding better minimizes the UMAP loss under the specified values of \(a\), \(b\), and \(\gamma\).

For large datasets, the all-pairs repulsive term is estimated using uniformly sampled point pairs. The number of sampled pairs is controlled by

```julia
n_pair_samples
```

and the same `metric_seed` should be used when comparing different embeddings.

### Trustworthiness

Trustworthiness measures whether the low-dimensional embedding introduces false neighbors that are far apart in the original space.

Define

\[
U_k(i)
=
N_k^Y(i)\setminus N_k^X(i).
\]

Then

\[
T(k)
=
1-
\frac{2}
{mk(2n-3k-1)}
\sum_{i\in A}
\sum_{j\in U_k(i)}
\left(r_X(i,j)-k\right),
\]

where \(A\) is the set of sampled anchor observations and \(m=|A|\).

The corresponding field is

```julia
metrics.trustworthiness
```

The value lies in \([0,1]\), and larger values are better.

A high trustworthiness score means that observations appearing close together in the embedding are generally also close in the original space. False neighbors that are extremely distant in the original space receive a larger penalty than observations lying just outside the original top-\(k\) neighborhood.

The number of sampled anchors is controlled by

```julia
trust_sample_size
```

### Continuity

Continuity measures whether true high-dimensional neighbors are separated in the low-dimensional embedding.

Define

\[
V_k(i)
=
N_k^X(i)\setminus N_k^Y(i).
\]

Then

\[
C(k)
=
1-
\frac{2}
{mk(2n-3k-1)}
\sum_{i\in A}
\sum_{j\in V_k(i)}
\left(r_Y(i,j)-k\right).
\]

The corresponding field is

```julia
metrics.continuity
```

The value lies in \([0,1]\), and larger values are better.

Trustworthiness and continuity are complementary:

- trustworthiness penalizes false neighbors introduced in the embedding;
- continuity penalizes true neighbors lost during dimensionality reduction.

The number of sampled anchors is controlled by

```julia
continuity_sample_size
```

### kNN Preservation

The \(k\)-nearest-neighbor preservation score measures the exact overlap between the high- and low-dimensional top-\(k\) neighborhoods:

\[
P_k
=
\frac{1}{mk}
\sum_{i\in A}
\left|
N_k^X(i)\cap N_k^Y(i)
\right|.
\]

The corresponding field is

```julia
metrics.knn_preservation
```

The value lies in \([0,1]\), and larger values are better.

For example, with \(k=15\),

\[
P_{15}=0.14
\]

means that approximately

\[
15\times0.14=2.1
\]

of the original 15 nearest neighbors are retained, on average, among the 15 nearest neighbors in the embedding.

This criterion is stricter than trustworthiness and continuity. If an original neighbor moves from low-dimensional rank 15 to rank 16, it is treated as completely missing even though its position has changed only slightly.

The number of sampled anchors is controlled by

```julia
preservation_sample_size
```

Set it to `nothing` to use all observations as anchors.

### Neighborhood Recall

Neighborhood recall measures whether the closest high-dimensional neighbors remain within a wider low-dimensional neighborhood:

\[
\operatorname{Recall}(k@K)
=
\frac{1}{mk}
\sum_{i\in A}
\left|
N_k^X(i)\cap N_K^Y(i)
\right|,
\qquad K\geq k.
\]

The corresponding field is

```julia
metrics.neighborhood_recall
```

The values of \(k\) and \(K\) are stored in

```julia
metrics.recall_high_k
metrics.recall_low_k
```

For example, with

```julia
k = 15
recall_low_k = 50
```

the metric is

\[
\operatorname{Recall}(15@50).
\]

It measures the fraction of the original 15 nearest neighbors that remain among the first 50 neighbors in the embedding.

This metric helps distinguish two situations:

1. an original neighbor is still nearby but has moved slightly outside the low-dimensional top 15;
2. an original neighbor has been pushed far away in the embedding.

If `kNN preservation` is slightly lower but `Recall(15@50)` remains high, the difference is mainly caused by local rank rearrangement rather than severe neighborhood loss.

The number of sampled anchors is controlled by

```julia
recall_sample_size
```

### LCMC

The Local Continuity Meta-Criterion subtracts the expected overlap of random neighborhoods from the observed kNN preservation:

\[
\operatorname{LCMC}(k)
=
P_k-\frac{k}{n-1}.
\]

The corresponding field is

```julia
metrics.lcmc
```

The term

\[
\frac{k}{n-1}
\]

is the expected neighborhood overlap under a random embedding.

LCMC is particularly useful when comparing results across datasets with different sample sizes or when studying neighborhood quality as a function of \(k\). For the same dataset and the same \(k\), LCMC and kNN preservation always induce the same ordering of methods.

### Distance Rank Correlation

The sampled distance rank correlation measures the agreement between high- and low-dimensional pairwise distance orderings.

A set of point pairs is sampled uniformly. Their high-dimensional and low-dimensional distances are ranked, and the Spearman correlation between the two rank vectors is computed:

\[
\rho_{\mathrm{rank}}
=
\operatorname{corr}_{\mathrm{Spearman}}
\left(
\operatorname{rank}\{d_X(i,j)\},
\operatorname{rank}\{d_Y(i,j)\}
\right).
\]

The corresponding field is

```julia
metrics.distance_rank_correlation
```

The value lies in \([-1,1]\):

- values near \(1\) indicate strong preservation of global distance ordering;
- values near \(0\) indicate little monotone association;
- negative values indicate reversed distance ordering.

Unlike trustworthiness, continuity, and neighborhood recall, this criterion is more sensitive to medium- and global-scale geometry.

Because UMAP primarily targets local structure, distance rank correlation should be interpreted as a complementary metric rather than the sole measure of embedding quality.

The number of sampled pairs is controlled by

```julia
rank_pair_samples
```

### Runtime

The runtime supplied to `evaluate_umap_solution` is returned as

```julia
metrics.runtime_sec
```

When comparing optimization algorithms, embedding quality should be considered together with runtime. A useful comparison therefore includes both structural metrics and computational cost.

### Recommended Comparison

For comparing SNAP with stochastic UMAP, the following fields provide a balanced summary:

```julia
metrics.loss
metrics.trustworthiness
metrics.continuity
metrics.knn_preservation
metrics.neighborhood_recall
metrics.distance_rank_correlation
metrics.runtime_sec
```

A typical interpretation is:

- lower `loss` indicates better optimization of the evaluated UMAP objective;
- higher `trustworthiness` indicates fewer severe false neighbors;
- higher `continuity` indicates better retention of true neighbors;
- higher `knn_preservation` indicates stronger exact top-\(k\) neighborhood overlap;
- higher `neighborhood_recall` indicates better preservation at a wider neighborhood scale;
- higher `distance_rank_correlation` indicates better preservation of broader distance ordering;
- lower `runtime_sec` indicates greater computational efficiency.

No single metric fully characterizes an embedding. In particular, a method may obtain slightly lower strict top-\(k\) preservation while achieving comparable trustworthiness and continuity, higher wider-neighborhood recall, and better distance rank correlation.

For fair comparisons, all methods should use the same

```julia
metric_seed
```

and the same anchor and pair sample sizes.

### Creating a Comparison Table

```julia
using DataFrames

metrics_table = DataFrame(
    Method = ["SGD", "SNAP"],
    Loss = [
        metrics_sgd.loss,
        metrics_snap.loss,
    ],
    Trustworthiness = [
        metrics_sgd.trustworthiness,
        metrics_snap.trustworthiness,
    ],
    Symbol("Recall (15@50)") => [
        metrics_sgd.neighborhood_recall,
        metrics_snap.neighborhood_recall,
    ],
    Continuity = [
        metrics_sgd.continuity,
        metrics_snap.continuity,
    ],
    Symbol("Rank Corr.") => [
        metrics_sgd.distance_rank_correlation,
        metrics_snap.distance_rank_correlation,
    ],
    Symbol("kNN Pres.") => [
        metrics_sgd.knn_preservation,
        metrics_snap.knn_preservation,
    ],
    Runtime = [
        metrics_sgd.runtime_sec,
        metrics_snap.runtime_sec,
    ],
)

display(metrics_table)
```