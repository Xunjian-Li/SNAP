// // file: deps/graph_builder.cpp
// #include "graph_api.h"

// #include <cstdio>
// #include <cstdlib>
// #include <cstring>
// #include <string>
// #include <vector>
// #include <stdexcept>

// struct InputHeader {
//     int32_t mode;
//     int32_t N;
//     int32_t D;
//     int32_t n_neighbors;
//     uint32_t nthreads;
//     int32_t rand_seed;
//     double local_connectivity;
//     double set_op_mix_ratio;
// };

// struct OutputHeader {
//     int32_t rc;
//     int32_t n;
//     int32_t nnz;
// };

// static void fail(const char* msg) {
//     std::fprintf(stderr, "%s\n", msg);
//     std::fflush(stderr);
//     std::exit(1);
// }

// static std::vector<double> read_input(const char* path, InputHeader& h) {
//     FILE* f = std::fopen(path, "rb");
//     if (!f) fail("failed to open input file");

//     if (std::fread(&h, sizeof(InputHeader), 1, f) != 1) {
//         std::fclose(f);
//         fail("failed to read input header");
//     }

//     if (h.N <= 0 || h.D <= 0) {
//         std::fclose(f);
//         fail("invalid N or D in input");
//     }

//     std::vector<double> X((size_t)h.N * (size_t)h.D);
//     if (std::fread(X.data(), sizeof(double), X.size(), f) != X.size()) {
//         std::fclose(f);
//         fail("failed to read matrix payload");
//     }

//     std::fclose(f);
//     return X;
// }

// static void write_output_success(const char* path, const GraphResultC& g) {
//     FILE* f = std::fopen(path, "wb");
//     if (!f) fail("failed to open output file");

//     OutputHeader h;
//     h.rc = 0;
//     h.n = g.n;
//     h.nnz = g.nnz;

//     if (std::fwrite(&h, sizeof(OutputHeader), 1, f) != 1) {
//         std::fclose(f);
//         fail("failed to write output header");
//     }

//     if (std::fwrite(g.row_ptr, sizeof(unsigned int), (size_t)g.n + 1, f) != (size_t)g.n + 1) {
//         std::fclose(f);
//         fail("failed to write row_ptr");
//     }

//     if (std::fwrite(g.col_ind, sizeof(unsigned int), (size_t)g.nnz, f) != (size_t)g.nnz) {
//         std::fclose(f);
//         fail("failed to write col_ind");
//     }

//     if (std::fwrite(g.values, sizeof(double), (size_t)g.nnz, f) != (size_t)g.nnz) {
//         std::fclose(f);
//         fail("failed to write values");
//     }

//     std::fclose(f);
// }

// static void write_output_error(const char* path, int rc) {
//     FILE* f = std::fopen(path, "wb");
//     if (!f) fail("failed to open output file");

//     OutputHeader h;
//     h.rc = rc;
//     h.n = 0;
//     h.nnz = 0;

//     if (std::fwrite(&h, sizeof(OutputHeader), 1, f) != 1) {
//         std::fclose(f);
//         fail("failed to write error header");
//     }

//     std::fclose(f);
// }

// int main(int argc, char** argv) {
//     if (argc != 3) {
//         std::fprintf(stderr, "usage: %s <input.bin> <output.bin>\n", argv[0]);
//         return 2;
//     }

//     const char* input_path = argv[1];
//     const char* output_path = argv[2];

//     InputHeader ih{};
//     std::vector<double> X = read_input(input_path, ih);

//     if (ih.mode != 1) {
//         write_output_error(output_path, -100);
//         return 1;
//     }

//     UMAPGraphParamsC p{};
//     p.n_neighbors = ih.n_neighbors;
//     p.nthreads = ih.nthreads;
//     p.rand_seed = ih.rand_seed;
//     p.local_connectivity = ih.local_connectivity;
//     p.set_op_mix_ratio = ih.set_op_mix_ratio;

//     GraphResultC g{};
//     const int rc = build_umap_graph_hnsw(
//         X.data(),
//         ih.N,
//         ih.D,
//         &p,
//         &g
//     );

//     if (rc != 0) {
//         write_output_error(output_path, rc);
//         return 1;
//     }

//     write_output_success(output_path, g);
//     graph_free(&g);
//     return 0;
// }



#include "graph_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <cstdint>

static bool read_i32(FILE* f, int32_t& x) {
    return std::fread(&x, sizeof(int32_t), 1, f) == 1;
}

static bool read_u32(FILE* f, uint32_t& x) {
    return std::fread(&x, sizeof(uint32_t), 1, f) == 1;
}

static bool read_f64(FILE* f, double& x) {
    return std::fread(&x, sizeof(double), 1, f) == 1;
}

struct InputHeaderUMAP {
    int32_t mode;                  // = 1
    int32_t N;
    int32_t D;
    int32_t n_neighbors;
    uint32_t nthreads;
    int32_t rand_seed;
    double local_connectivity;
    double set_op_mix_ratio;
};

struct InputHeaderTSNE {
    int32_t mode;                  // = 2
    int32_t N;
    int32_t D;
    double perplexity;
    int32_t K;
    double sigma;
    int32_t knn_algo;
    int32_t n_trees;
    int32_t search_k;
    uint32_t nthreads;
    int32_t rand_seed;
};

struct OutputHeader {
    int32_t rc;
    int32_t n;
    int32_t nnz;
};

static void fail(const char* msg) {
    std::fprintf(stderr, "%s\n", msg);
    std::fflush(stderr);
    std::exit(1);
}

static void read_umap_header(FILE* f, InputHeaderUMAP& h) {
    if (!read_i32(f, h.mode) ||
        !read_i32(f, h.N) ||
        !read_i32(f, h.D) ||
        !read_i32(f, h.n_neighbors) ||
        !read_u32(f, h.nthreads) ||
        !read_i32(f, h.rand_seed) ||
        !read_f64(f, h.local_connectivity) ||
        !read_f64(f, h.set_op_mix_ratio)) {
        std::fclose(f);
        fail("failed to read UMAP input header");
    }
}

static void read_tsne_header(FILE* f, InputHeaderTSNE& h) {
    if (!read_i32(f, h.mode) ||
        !read_i32(f, h.N) ||
        !read_i32(f, h.D) ||
        !read_f64(f, h.perplexity) ||
        !read_i32(f, h.K) ||
        !read_f64(f, h.sigma) ||
        !read_i32(f, h.knn_algo) ||
        !read_i32(f, h.n_trees) ||
        !read_i32(f, h.search_k) ||
        !read_u32(f, h.nthreads) ||
        !read_i32(f, h.rand_seed)) {
        std::fclose(f);
        fail("failed to read t-SNE input header");
    }
}

static std::vector<double> read_matrix_payload(FILE* f, int N, int D) {
    if (N <= 0 || D <= 0) {
        std::fclose(f);
        fail("invalid N or D in input");
    }

    std::vector<double> X((size_t)N * (size_t)D);
    if (std::fread(X.data(), sizeof(double), X.size(), f) != X.size()) {
        std::fclose(f);
        fail("failed to read matrix payload");
    }
    return X;
}

static void write_output_success(const char* path, const GraphResultC& g) {
    FILE* f = std::fopen(path, "wb");
    if (!f) fail("failed to open output file");

    OutputHeader h;
    h.rc = 0;
    h.n = g.n;
    h.nnz = g.nnz;

    if (std::fwrite(&h, sizeof(OutputHeader), 1, f) != 1) {
        std::fclose(f);
        fail("failed to write output header");
    }

    if (std::fwrite(g.row_ptr, sizeof(unsigned int), (size_t)g.n + 1, f) != (size_t)g.n + 1) {
        std::fclose(f);
        fail("failed to write row_ptr");
    }

    if (std::fwrite(g.col_ind, sizeof(unsigned int), (size_t)g.nnz, f) != (size_t)g.nnz) {
        std::fclose(f);
        fail("failed to write col_ind");
    }

    if (std::fwrite(g.values, sizeof(double), (size_t)g.nnz, f) != (size_t)g.nnz) {
        std::fclose(f);
        fail("failed to write values");
    }

    std::fclose(f);
}

static void write_output_error(const char* path, int rc) {
    FILE* f = std::fopen(path, "wb");
    if (!f) fail("failed to open output file");

    OutputHeader h;
    h.rc = rc;
    h.n = 0;
    h.nnz = 0;

    if (std::fwrite(&h, sizeof(OutputHeader), 1, f) != 1) {
        std::fclose(f);
        fail("failed to write error header");
    }

    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 2;
    }

    const char* input_path = argv[1];
    const char* output_path = argv[2];

    FILE* f = std::fopen(input_path, "rb");
    if (!f) fail("failed to open input file");

    int32_t mode = 0;
    if (!read_i32(f, mode)) {
        std::fclose(f);
        fail("failed to read input mode");
    }
    std::rewind(f);

    GraphResultC g{};

    if (mode == 1) {
        InputHeaderUMAP ih{};
        read_umap_header(f, ih);

        std::vector<double> X = read_matrix_payload(f, ih.N, ih.D);
        std::fclose(f);

        UMAPGraphParamsC p{};
        p.n_neighbors = ih.n_neighbors;
        p.nthreads = ih.nthreads;
        p.rand_seed = ih.rand_seed;
        p.local_connectivity = ih.local_connectivity;
        p.set_op_mix_ratio = ih.set_op_mix_ratio;

        const int rc = build_umap_graph_hnsw(
            X.data(),
            ih.N,
            ih.D,
            &p,
            &g
        );

        if (rc != 0) {
            write_output_error(output_path, rc);
            return 1;
        }

        write_output_success(output_path, g);
        graph_free(&g);
        return 0;
    }
    else if (mode == 2) {
        InputHeaderTSNE ih{};
        read_tsne_header(f, ih);

        std::vector<double> X = read_matrix_payload(f, ih.N, ih.D);
        std::fclose(f);

        TSNEGraphParamsC p{};
        p.perplexity = ih.perplexity;
        p.K = ih.K;
        p.sigma = ih.sigma;
        p.knn_algo = ih.knn_algo;
        p.n_trees = ih.n_trees;
        p.search_k = ih.search_k;
        p.nthreads = ih.nthreads;
        p.rand_seed = ih.rand_seed;
        p.perplexity_list_length = 0;
        p.perplexity_list = nullptr;

        const int rc = build_tsne_graph(
            X.data(),
            ih.N,
            ih.D,
            &p,
            &g
        );

        if (rc != 0) {
            write_output_error(output_path, rc);
            return 1;
        }

        write_output_success(output_path, g);
        graph_free(&g);
        return 0;
    }
    else {
        std::fclose(f);
        write_output_error(output_path, -100);
        return 1;
    }
}