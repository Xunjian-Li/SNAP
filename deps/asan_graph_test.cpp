// file: deps/asan_graph_test.cpp
#include "graph_api.h"
#include <vector>
#include <random>
#include <cstdio>

int main() {
    const int N = 60000;
    const int D = 25;

    std::vector<double> X((size_t)N * D);
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (auto& v : X) v = dist(rng);

    UMAPGraphParamsC p{};
    p.n_neighbors = 15;
    p.nthreads = 12;
    p.rand_seed = 42;
    p.local_connectivity = 1.0;
    p.set_op_mix_ratio = 1.0;

    GraphResultC out{};
    int rc = build_umap_graph_hnsw(X.data(), N, D, &p, &out);
    std::printf("rc=%d n=%d nnz=%d\n", rc, out.n, out.nnz);

    graph_free(&out);
    return rc;
}