// file: deps/graph_api.h
#pragma once

#include <cstdint>

extern "C" {

struct GraphResultC {
    int n;
    int nnz;
    unsigned int* row_ptr;
    unsigned int* col_ind;
    double* values;
};

struct UMAPGraphParamsC {
    int n_neighbors;
    unsigned int nthreads;
    int rand_seed;
    double local_connectivity;
    double set_op_mix_ratio;
};

struct TSNEGraphParamsC {
    double perplexity;
    int K;
    double sigma;
    int knn_algo;
    int n_trees;
    int search_k;
    unsigned int nthreads;
    int rand_seed;
    int perplexity_list_length;
    double* perplexity_list;
};

int build_umap_graph_hnsw(
    const double* X,
    int N,
    int D,
    const UMAPGraphParamsC* params,
    GraphResultC* out
);

int build_tsne_graph(
    const double* X,
    int N,
    int D,
    const TSNEGraphParamsC* params,
    GraphResultC* out
);

void graph_free(GraphResultC* g);

}