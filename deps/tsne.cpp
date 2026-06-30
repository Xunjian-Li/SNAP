#ifdef _WIN32
#include "winlibs/stdafx.h"
#endif

// #include "winlibs/stdafx.h"
#ifdef _WIN32
#define _CRT_SECURE_NO_DEPRECATE
#endif

#include "sparse_newton.h"
#include "sparse_newton_umap.h"
#include <cstdlib>   // getenv

#include <iostream>
#include <fstream>
#include "nbodyfft.h"
#include <math.h>
#include "annoylib.h"
#include "kissrandom.h"
#include <thread>
#include <float.h>
#include <cstring>
#include "vptree.h"
#include "sptree.h"
#include "tsne.h"
#include "progress_bar/ProgressBar.hpp"
#include "parallel_for.h"
#include "time_code.h"
#include <ips4o/ips4o.hpp>

#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <queue>

#include "hnswlib/hnswlib/hnswlib.h"

#include <chrono>
double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// ---- helpers for symmetrize ----
static inline uint64_t edgekey_u64(uint32_t i, uint32_t j) {
    uint32_t a = (i < j) ? i : j;
    uint32_t b = (i < j) ? j : i;
    return (uint64_t(a) << 32) | uint64_t(b);
}
static inline void unpack_edgekey_u64(uint64_t k, uint32_t& a, uint32_t& b) {
    a = uint32_t(k >> 32);
    b = uint32_t(k & 0xffffffffu);
}


// --- helper: warm-started beta search (only used in ANNoy path) ---
static inline double distances2similarities_warm_beta_single(
    const double* dist,   // length K
    double* P,            // length K
    int K,
    double perplexity,
    double sigma,
    bool ifSquared,
    double beta_init
) {
    double beta = beta_init;

    if (perplexity > 0) {
        const double logU = std::log(perplexity);
        double min_beta = -DBL_MAX;
        double max_beta =  DBL_MAX;
        const double tol = 1e-5;
        const int max_iter = 200;

        for (int iter = 0; iter < max_iter; ++iter) {
            double sumP = DBL_MIN;

            for (int m = 0; m < K; ++m) {
                const double d = ifSquared ? dist[m] : dist[m] * dist[m];
                const double v = std::exp(-beta * d);
                P[m] = v;
                sumP += v;
            }

            double H = 0.0;
            for (int m = 0; m < K; ++m) {
                const double d = ifSquared ? dist[m] : dist[m] * dist[m];
                H += beta * d * P[m];
            }
            H = (H / sumP) + std::log(sumP);

            const double Hdiff = H - logU;
            if (std::fabs(Hdiff) < tol) break;

            if (Hdiff > 0) {
                min_beta = beta;
                if (max_beta == DBL_MAX || max_beta == -DBL_MAX) beta *= 2.0;
                else beta = 0.5 * (beta + max_beta);
            } else {
                max_beta = beta;
                if (min_beta == -DBL_MAX || min_beta == DBL_MAX) beta *= 0.5;
                else beta = 0.5 * (beta + min_beta);
            }
        }

        double sumP = DBL_MIN;
        for (int m = 0; m < K; ++m) sumP += P[m];
        const double inv = 1.0 / sumP;
        for (int m = 0; m < K; ++m) P[m] *= inv;

        return beta;
    } else {
        // fixed sigma mode
        beta = 1.0 / (2.0 * sigma * sigma);
        double sumP = DBL_MIN;
        for (int m = 0; m < K; ++m) {
            const double d = ifSquared ? dist[m] : dist[m] * dist[m];
            const double v = std::exp(-beta * d);
            P[m] = v;
            sumP += v;
        }
        const double inv = 1.0 / sumP;
        for (int m = 0; m < K; ++m) P[m] *= inv;
        return beta;
    }
}



using namespace std::chrono;
#ifdef _WIN32
#include "winlibs/unistd.h"
#else
#include <unistd.h>
#endif
#include <functional>

#define _CRT_SECURE_NO_WARNINGS



int itTest = 0;
bool measure_accuracy = false;


double squared_cauchy(double x, double y, double df) {
    return pow(1.0 + pow(x - y, 2), -2);
}

double general_kernel(double x,  double y, double df) {
    return pow(1.0 + ((x - y)*(x-y) )/df, -(df));
}

double squared_general_kernel(double x,  double y, double df) {
    return pow(1.0 + ((x - y)*(x-y) )/df, -(df+1.0));
}




double squared_cauchy_2d(double x1, double x2, double y1, double y2,double df) {
    return pow(1.0 + pow(x1 - y1, 2) + pow(x2 - y2, 2), -2);
}

double general_kernel_2d(double x1, double x2, double y1, double y2, double df) {
    return pow(1.0 + ((x1 - y1)*(x1-y1) + (x2 - y2)*(x2-y2))/df, -(df));
}

double squared_general_kernel_2d(double x1, double x2, double y1, double y2, double df) {
    return pow(1.0 + ((x1 - y1)*(x1-y1) + (x2 - y2)*(x2-y2))/df, -(df+1.0));
}


using namespace std;

static double getenv_double(const char* k, double def) {
    const char* s = std::getenv(k);
    if (!s || !*s) return def;
    char* end = nullptr;
    double v = std::strtod(s, &end);
    return (end && end != s) ? v : def;
}
static int getenv_int(const char* k, int def) {
    const char* s = std::getenv(k);
    if (!s || !*s) return def;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    return (end && end != s) ? (int)v : def;
}
static bool getenv_bool(const char* k, bool def) {
    const char* s = std::getenv(k);
    if (!s || !*s) return def;
    if (!std::strcmp(s,"1")||!std::strcmp(s,"true")||!std::strcmp(s,"TRUE"))  return true;
    if (!std::strcmp(s,"0")||!std::strcmp(s,"false")||!std::strcmp(s,"FALSE")) return false;
    return def;
}


//Helper function for printing Y at each iteration. Useful for debugging
void print_progress(int iter, double *Y, int N, int no_dims) {

    ofstream myfile;
    std::ostringstream stringStream;
    stringStream << "dat/intermediate" << iter << ".txt";
    std::string copyOfStr = stringStream.str();
    myfile.open(stringStream.str().c_str());
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < no_dims; i++) {
            myfile << Y[j * no_dims + i] << " ";
        }
        myfile << "\n";
    }
    myfile.close();
}

static void denseP_to_full_csr(
    const double* P,
    int N,
    unsigned int** _row_P,
    unsigned int** _col_P,
    double** _val_P
) {
    if (N <= 0) {
        *_row_P = nullptr;
        *_col_P = nullptr;
        *_val_P = nullptr;
        return;
    }

    const int nnz_per_row = N - 1;
    const int nnz = N * nnz_per_row;

    unsigned int* row_P = (unsigned int*) std::malloc((size_t)(N + 1) * sizeof(unsigned int));
    unsigned int* col_P = (unsigned int*) std::malloc((size_t)nnz * sizeof(unsigned int));
    double*       val_P = (double*)       std::malloc((size_t)nnz * sizeof(double));

    if (!row_P || !col_P || !val_P) {
        std::printf("Memory allocation failed in denseP_to_full_csr!\n");
        std::exit(1);
    }

    row_P[0] = 0;
    for (int i = 0; i < N; i++) {
        row_P[i + 1] = row_P[i] + (unsigned int)nnz_per_row;
    }

    for (int i = 0; i < N; i++) {
        unsigned int writep = row_P[i];
        const int base = i * N;

        for (int j = 0; j < N; j++) {
            if (j == i) continue;
            col_P[writep] = (unsigned int)j;
            val_P[writep] = P[base + j];
            writep++;
        }
    }

    *_row_P = row_P;
    *_col_P = col_P;
    *_val_P = val_P;
}

// -----------------------------------------------------------------------------
// UMAP graph construction (HNSW only)
// -----------------------------------------------------------------------------
static double umap_compute_rho(
    const std::vector<double>& dists,
    double local_connectivity
) {
    if (dists.empty()) return 0.0;

    std::vector<double> pos;
    pos.reserve(dists.size());
    for (double d : dists) {
        if (d > 0.0) pos.push_back(d);
    }
    if (pos.empty()) return 0.0;

    if (local_connectivity <= 1.0) return pos[0];

    const int index = (int)std::floor(local_connectivity);
    const double frac = local_connectivity - (double)index;

    if (index <= 0) return pos[0];
    if ((size_t)index >= pos.size()) return pos.back();

    const double lo = pos[(size_t)index - 1];
    const double hi = pos[(size_t)index];
    return lo + frac * (hi - lo);
}

static double umap_eval_sigma_sum(
    const std::vector<double>& dists,
    double rho,
    double sigma
) {
    const double s = std::max(sigma, 1e-12);
    double acc = 0.0;
    for (double d : dists) {
        const double x = d - rho;
        if (x <= 0.0) acc += 1.0;
        else acc += std::exp(-x / s);
    }
    return acc;
}

static double umap_smooth_knn_sigma(
    const std::vector<double>& dists,
    double rho,
    int n_neighbors
) {
    if (dists.empty()) return 1.0;

    const double target = std::log2((double)std::max(2, n_neighbors));

    double lo = 0.0;
    double hi = 1.0;

    while (umap_eval_sigma_sum(dists, rho, hi) < target && hi < 1e6) {
        hi *= 2.0;
    }

    for (int it = 0; it < 64; it++) {
        const double mid = 0.5 * (lo + hi);
        const double val = umap_eval_sigma_sum(dists, rho, mid);
        if (val < target) lo = mid;
        else hi = mid;
    }

    return std::max(0.5 * (lo + hi), 1e-12);
}

static inline double umap_membership_strength(
    double dist,
    double rho,
    double sigma
) {
    if (dist <= rho) return 1.0;
    return std::exp(-(dist - rho) / std::max(sigma, 1e-12));
}

static int fuzzy_symmetric_union_from_directed_csr(
    const unsigned int* row_in,
    const unsigned int* col_in,
    const double* val_in,
    int N,
    unsigned int** row_out,
    unsigned int** col_out,
    double** val_out,
    double set_op_mix_ratio
) {
    if (!row_in || !col_in || !val_in || N <= 0) return -1;

    std::vector<uint64_t> keys;
    std::vector<int>      srcs;
    std::vector<double>   vals;

    keys.reserve((size_t)row_in[N]);
    srcs.reserve((size_t)row_in[N]);
    vals.reserve((size_t)row_in[N]);

    for (int i = 0; i < N; i++) {
        for (unsigned int p = row_in[i]; p < row_in[i + 1]; p++) {
            const int j = (int)col_in[p];
            if (i == j) continue;
            keys.push_back(edgekey_u64((uint32_t)i, (uint32_t)j));
            srcs.push_back(i);
            vals.push_back(val_in[p]);
        }
    }

    if (keys.empty()) {
        *row_out = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
        *col_out = nullptr;
        *val_out = nullptr;
        if (!*row_out) return -1;
        for (int i = 0; i <= N; i++) (*row_out)[i] = 0;
        return 0;
    }

    std::vector<int> perm(keys.size());
    for (size_t i = 0; i < perm.size(); i++) perm[i] = (int)i;

    ips4o::sort(
        perm.begin(), perm.end(),
        [&](int a, int b) { return keys[(size_t)a] < keys[(size_t)b]; }
    );

    std::vector<uint32_t> ei;
    std::vector<uint32_t> ej;
    std::vector<double> ew;
    ei.reserve(keys.size());
    ej.reserve(keys.size());
    ew.reserve(keys.size());

    size_t t = 0;
    while (t < perm.size()) {
        const uint64_t k0 = keys[(size_t)perm[t]];
        uint32_t a, b;
        unpack_edgekey_u64(k0, a, b);

        double pab = 0.0;
        double pba = 0.0;

        size_t t1 = t;
        while (t1 < perm.size() && keys[(size_t)perm[t1]] == k0) {
            const int idx = perm[t1];
            const int src = srcs[(size_t)idx];
            const double v = vals[(size_t)idx];

            if ((uint32_t)src == a) pab = std::max(pab, v);
            else pba = std::max(pba, v);

            t1++;
        }

        const double prod = pab * pba;
        const double sum  = pab + pba - prod;
        const double w    = set_op_mix_ratio * sum + (1.0 - set_op_mix_ratio) * prod;

        if (a != b && w > 0.0) {
            ei.push_back(a);
            ej.push_back(b);
            ew.push_back(w);
        }

        t = t1;
    }

    const int E = (int)ei.size();
    std::vector<int> deg((size_t)N, 0);
    for (int k = 0; k < E; k++) {
        deg[(size_t)ei[k]]++;
        deg[(size_t)ej[k]]++;
    }

    unsigned int* row = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
    if (!row) return -1;

    row[0] = 0;
    for (int i = 0; i < N; i++) row[i + 1] = row[i] + (unsigned int)deg[(size_t)i];

    const int M = (int)row[N];
    unsigned int* col = (unsigned int*)std::malloc((size_t)M * sizeof(unsigned int));
    double*       val = (double*)std::malloc((size_t)M * sizeof(double));

    if (!col || !val) {
        std::free(row);
        if (col) std::free(col);
        if (val) std::free(val);
        return -1;
    }

    std::vector<unsigned int> cur((size_t)N);
    for (int i = 0; i < N; i++) cur[(size_t)i] = row[i];

    for (int k = 0; k < E; k++) {
        const unsigned int u = ei[(size_t)k];
        const unsigned int v = ej[(size_t)k];
        const double w = ew[(size_t)k];

        unsigned int pu = cur[(size_t)u]++;
        col[pu] = v;
        val[pu] = w;

        unsigned int pv = cur[(size_t)v]++;
        col[pv] = u;
        val[pv] = w;
    }

    *row_out = row;
    *col_out = col;
    *val_out = val;
    return 0;
}

static int computeUMAPGraph_HNSW(
    double* X, int N, int D,
    unsigned int** _row_W,
    unsigned int** _col_W,
    double** _val_W,
    int n_neighbors,
    unsigned int nthreads,
    int rand_seed,
    double local_connectivity,
    double set_op_mix_ratio
) {
    if (N <= 0 || D <= 0) return -1;
    if (nthreads == 0) nthreads = std::thread::hardware_concurrency();
    n_neighbors = std::max(1, std::min(n_neighbors, N - 1));

    const int M               = 16;
    const int ef_construction = 200;
    const int ef_search       = std::max(200, n_neighbors);

    printf("[UMAP-W] HNSW graph build: N=%d D=%d k=%d threads=%u\n",
           N, D, n_neighbors, nthreads);

    std::vector<float> X_f((size_t)N * D);
    for (size_t i = 0; i < (size_t)N * D; i++) X_f[i] = (float)X[i];

    hnswlib::L2Space space(D);
    hnswlib::HierarchicalNSW<float> hnsw(
        &space, (size_t)N, M, ef_construction,
        (rand_seed > 0) ? (size_t)rand_seed : 100
    );
    hnsw.setEf(ef_search);

    PARALLEL_FOR(nthreads, N, {
        hnsw.addPoint(X_f.data() + (size_t)loop_i * D, (hnswlib::labeltype)loop_i);
    });

    unsigned int* row_dir = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
    unsigned int* col_dir = (unsigned int*)std::malloc((size_t)N * (size_t)n_neighbors * sizeof(unsigned int));
    double*       val_dir = (double*)std::malloc((size_t)N * (size_t)n_neighbors * sizeof(double));

    if (!row_dir || !col_dir || !val_dir) {
        if (row_dir) std::free(row_dir);
        if (col_dir) std::free(col_dir);
        if (val_dir) std::free(val_dir);
        printf("Memory allocation failed in computeUMAPGraph_HNSW!\n");
        return -1;
    }

    row_dir[0] = 0;
    for (int i = 0; i < N; i++) row_dir[i + 1] = row_dir[i] + (unsigned int)n_neighbors;

    std::atomic<bool> any_error{false};

    PARALLEL_FOR(nthreads, N, {
        if (!any_error.load(std::memory_order_relaxed)) {
            std::vector<std::pair<double, unsigned int>> nn;
            nn.reserve((size_t)n_neighbors + 1);

            auto result = hnsw.searchKnn(
                X_f.data() + (size_t)loop_i * D,
                (size_t)(n_neighbors + 1)
            );

            while (!result.empty()) {
                auto top = result.top();
                result.pop();
                const int lbl = (int)top.second;
                if (lbl != loop_i) {
                    nn.emplace_back((double)top.first, (unsigned int)lbl);
                }
            }

            if ((int)nn.size() < n_neighbors) {
                any_error.store(true, std::memory_order_relaxed);
            } else {
                if ((int)nn.size() > n_neighbors) {
                    nn.resize((size_t)n_neighbors);
                }

                std::sort(
                    nn.begin(),
                    nn.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; }
                );

                std::vector<double> dists((size_t)n_neighbors);
                for (int m = 0; m < n_neighbors; m++) {
                    dists[(size_t)m] = std::sqrt(std::max(nn[(size_t)m].first, 0.0));
                }

                const double rho = umap_compute_rho(dists, local_connectivity);
                const double sigma = umap_smooth_knn_sigma(dists, rho, n_neighbors);

                const unsigned int base = row_dir[loop_i];
                for (int m = 0; m < n_neighbors; m++) {
                    col_dir[base + (unsigned int)m] = nn[(size_t)m].second;
                    val_dir[base + (unsigned int)m] =
                        umap_membership_strength(dists[(size_t)m], rho, sigma);
                }
            }
        }
    });

    if (any_error.load(std::memory_order_relaxed)) {
        std::free(row_dir);
        std::free(col_dir);
        std::free(val_dir);
        printf("[UMAP-W] HNSW query failed.\n");
        return -1;
    }

    const int sym_err = fuzzy_symmetric_union_from_directed_csr(
        row_dir, col_dir, val_dir, N,
        _row_W, _col_W, _val_W,
        set_op_mix_ratio
    );

    std::free(row_dir);
    std::free(col_dir);
    std::free(val_dir);

    if (sym_err < 0) {
        printf("[UMAP-W] fuzzy_symmetric_union_from_directed_csr failed.\n");
        return -1;
    }

    printf("[UMAP-W] fuzzy graph built: nnz=%u\n", (*_row_W)[N]);
    return 0;
}

static void csr_to_undirected_edges(
    const unsigned int* row_P,
    const unsigned int* col_P,
    const double* val_P,
    int N,
    std::vector<int>& ei,
    std::vector<int>& ej,
    std::vector<double>& wt
) {
    ei.clear();
    ej.clear();
    wt.clear();

    if (!row_P || !col_P || !val_P || N <= 0) return;

    std::vector<uint64_t> keys;
    std::vector<double> vals;
    keys.reserve((size_t)row_P[N]);
    vals.reserve((size_t)row_P[N]);

    for (int i = 0; i < N; i++) {
        for (unsigned int p = row_P[i]; p < row_P[i + 1]; p++) {
            const int j = (int)col_P[p];
            if (j == i) continue;
            keys.push_back(edgekey_u64((uint32_t)i, (uint32_t)j));
            vals.push_back(val_P[p]);
        }
    }

    if (keys.empty()) return;

    std::vector<int> perm(keys.size());
    for (size_t t = 0; t < perm.size(); t++) perm[t] = (int)t;

    ips4o::sort(
        perm.begin(),
        perm.end(),
        [&](int a, int b) { return keys[(size_t)a] < keys[(size_t)b]; }
    );

    uint64_t k0 = keys[(size_t)perm[0]];
    double acc = vals[(size_t)perm[0]];

    for (size_t t = 1; t < perm.size(); t++) {
        const uint64_t kt = keys[(size_t)perm[t]];
        const double   vt = vals[(size_t)perm[t]];

        if (kt == k0) {
            acc += vt;
        } else {
            uint32_t a, b;
            unpack_edgekey_u64(k0, a, b);
            if (a != b) {
                ei.push_back((int)a);
                ej.push_back((int)b);
                wt.push_back(0.5 * acc);
            }
            k0 = kt;
            acc = vt;
        }
    }

    {
        uint32_t a, b;
        unpack_edgekey_u64(k0, a, b);
        if (a != b) {
            ei.push_back((int)a);
            ej.push_back((int)b);
            wt.push_back(0.5 * acc);
        }
    }
}




// Perform t-SNE
int TSNE::run(double *X, int N, int D, double *Y, int no_dims, double perplexity, double theta, int rand_seed,
              bool skip_random_init, int max_iter, int stop_lying_iter, int mom_switch_iter, 
              double momentum, double final_momentum, double learning_rate, int K, double sigma,
              int nbody_algorithm, int knn_algo, double early_exag_coeff, double *costs,
              bool no_momentum_during_exag, int start_late_exag_iter, double late_exag_coeff, int n_trees, int search_k,
              int nterms, double intervals_per_integer, int min_num_intervals, unsigned int nthreads, 
              int load_affinities, int perplexity_list_length, double *perplexity_list, double df,
              double max_step_norm) {

    
    double t0, t1;
    
    // Some logging messages
    if (N - 1 < 3 * perplexity) {
        printf("Perplexity too large for the number of data points!\n");
        exit(1);
    }
    
    // Determine whether we are using an exact algorithm
    bool exact = theta == .0;
    
    const char* solver_env = std::getenv("FASTTSNE_SOLVER");
    printf("[Solver] FASTTSNE_SOLVER=%s\n", solver_env ? solver_env : "(null)");
    printf("[Solver] exact=%d nbody_algorithm=%d no_dims=%d df=%.17g\n",
           (int)exact, nbody_algorithm, no_dims, df);

    const bool want_sn =
        (solver_env &&
         (std::strcmp(solver_env, "sn") == 0 ||
          std::strcmp(solver_env, "SN") == 0));

    const bool want_umap_sn =
        (solver_env &&
         (std::strcmp(solver_env, "umap_sn") == 0 ||
          std::strcmp(solver_env, "UMAP_SN") == 0 ||
          std::strcmp(solver_env, "umap-sn") == 0));

    if (want_umap_sn) {
        double t_umap0 = now_ms();

        if (no_dims != 2) {
            printf("[Solver] FASTTSNE_SOLVER=umap_sn requested, but no_dims != 2.\n");
            return -1;
        }
        if (nbody_algorithm != 1 && nbody_algorithm != 2 && nbody_algorithm != 3) {
            printf("[Solver] FASTTSNE_SOLVER=umap_sn requested, but nbody_algorithm=%d unsupported.\n",
                   nbody_algorithm);
            return -1;
        }
        if (knn_algo != 2) {
            printf("[Solver] FASTTSNE_SOLVER=umap_sn currently supports only knn_algo=2 (HNSW).\n");
            return -1;
        }

        double t0, t1;

        t0 = now_ms();
        if (!skip_random_init) {
            if (rand_seed >= 0) {
                printf("Using random seed: %d\n", rand_seed);
                srand((unsigned int)rand_seed);
            } else {
                printf("Using current time as random seed...\n");
                srand((unsigned int)time(NULL));
            }
            printf("Randomly initializing the solution.\n");
            for (int i = 0; i < N * no_dims; i++) Y[i] = randn() * .0001;
            printf("Y[0] = %lf\n", Y[0]);
        } else {
            printf("Using the given initialization.\n");
        }
        t1 = now_ms();
        printf("[T][UMAP] initY: %.3f ms\n", t1 - t0);

        unsigned int* row_W = nullptr;
        unsigned int* col_W = nullptr;
        double*       val_W = nullptr;

        int n_neighbors = getenv_int("FASTUMAP_N_NEIGHBORS", 15);
        n_neighbors = std::max(2, std::min(n_neighbors, N - 1));

        const double local_connectivity =
            getenv_double("FASTUMAP_LOCAL_CONNECTIVITY", 1.0);
        const double set_op_mix_ratio =
            getenv_double("FASTUMAP_SET_OP_MIX_RATIO", 1.0);

        printf("[Solver] Building UMAP fuzzy graph with HNSW: n_neighbors=%d local_connectivity=%.3f set_op_mix_ratio=%.3f\n",
               n_neighbors, local_connectivity, set_op_mix_ratio);

        t0 = now_ms();
        const int w_err = computeUMAPGraph_HNSW(
            X, N, D,
            &row_W, &col_W, &val_W,
            n_neighbors,
            nthreads,
            rand_seed,
            local_connectivity,
            set_op_mix_ratio
        );
        t1 = now_ms();
        printf("[T][UMAP] computeUMAPGraph_HNSW: %.3f ms\n", t1 - t0);

        if (w_err < 0) {
            printf("[Solver] computeUMAPGraph_HNSW failed (code=%d).\n", w_err);
            return w_err;
        }

        std::vector<int> ei;
        std::vector<int> ej;
        std::vector<double> wt;

        t0 = now_ms();
        csr_to_undirected_edges(row_W, col_W, val_W, N, ei, ej, wt);
        t1 = now_ms();
        printf("[T][UMAP] csr_to_undirected_edges: %.3f ms\n", t1 - t0);

        printf("[Solver] UMAP graph: undirected edges=%d\n", (int)ei.size());

        double spread   = getenv_double("FASTUMAP_SPREAD", 1.0);
        double min_dist = getenv_double("FASTUMAP_MIN_DIST", 0.1);

        double a_umap = getenv_double("FASTUMAP_A", -1.0);
        double b_umap = getenv_double("FASTUMAP_B", -1.0);

        t0 = now_ms();
        if (!(a_umap > 0.0) || !(b_umap > 0.0)) {
            umap_fit_ab(spread, min_dist, a_umap, b_umap);
        }
        t1 = now_ms();
        printf("[T][UMAP] fit_ab: %.3f ms\n", t1 - t0);

        UMAPParams up;
        up.a          = a_umap;
        up.b          = b_umap;
        up.gamma      = getenv_double("FASTUMAP_GAMMA", 5.0 / std::max(1, N));
        up.mu         = getenv_double("FASTUMAP_MU", 0.0);
        up.eps0       = getenv_double("FASTUMAP_EPS0", 1e-3);
        up.d2_floor   = getenv_double("FASTUMAP_D2_FLOOR", 1e-12);
        up.cg_reltol  = getenv_double("FASTUMAP_SN_LIN_RELTOL", 1e-2);
        up.cg_maxit   = getenv_int("FASTUMAP_SN_LIN_MAXIT", 50);
        up.warm_start = getenv_bool("FASTUMAP_SN_WARM_START", true);
        up.clip_q     = getenv_double("FASTUMAP_SN_CLIP_Q", 1.0 - 5.0 / std::max(1, N));
        up.clip_mult  = getenv_double("FASTUMAP_SN_CLIP_MULT", 1.0);
        up.alpha_max  = getenv_double("FASTUMAP_SN_ALPHA_MAX", 10.0);
        up.eps_fd     = getenv_double("FASTUMAP_SN_EPS_FD", 1e-4);
        up.frac_box   = getenv_double("FASTUMAP_SN_FRAC_BOX", 1e-3);
        up.Kcg        = getenv_int("FASTUMAP_SN_KCG", 10);
        up.print_freq = getenv_int("FASTUMAP_SN_PRINT_FREQ", 5);
        up.bh_theta   = getenv_double("FASTUMAP_BH_THETA", 0.5);

        const bool verbose_umap = getenv_bool("FASTUMAP_SN_VERBOSE", true);

        int repulsive_method = -1;
        if (exact || nbody_algorithm == 3) repulsive_method = 0;
        else if (nbody_algorithm == 1) repulsive_method = 1;
        else if (nbody_algorithm == 2) repulsive_method = 2;
        else {
            printf("[Solver] UMAP-SN: unsupported nbody_algorithm=%d\n", nbody_algorithm);
            std::free(row_W);
            std::free(col_W);
            std::free(val_W);
            return -1;
        }

        printf("[Solver] UMAP-SN backend select: exact=%d nbody_algorithm=%d -> repulsive_method=%d\n",
               (int)exact, nbody_algorithm, repulsive_method);

        t0 = now_ms();
        const int umap_err = umap_sparse_newton_2d(
            ei.data(),
            ej.data(),
            wt.data(),
            (int)ei.size(),
            N,
            Y,
            max_iter,
            up,
            repulsive_method,
            nthreads,
            nterms,
            intervals_per_integer,
            min_num_intervals,
            verbose_umap
        );
        t1 = now_ms();
        printf("[T][UMAP] umap_sparse_newton_2d(total): %.3f ms\n", t1 - t0);

        std::free(row_W);
        std::free(col_W);
        std::free(val_W);

        printf("[T][UMAP] whole want_umap_sn branch: %.3f ms\n", now_ms() - t_umap0);

        if (umap_err < 0) {
            printf("[Solver] UMAP Sparse Newton failed (code=%d).\n", umap_err);
            return umap_err;
        }

        return 0;
    }

    // Allocate some memory
    auto *dY = (double *) malloc(N * no_dims * sizeof(double));
    auto *uY = (double *) malloc(N * no_dims * sizeof(double));
    auto *gains = (double *) malloc(N * no_dims * sizeof(double));
    if (dY == nullptr || uY == nullptr || gains == nullptr) throw std::bad_alloc();

    // Initialize gradient to zeros and gains to ones.
    for (int i = 0; i < N * no_dims; i++) uY[i] = .0;
    for (int i = 0; i < N * no_dims; i++) gains[i] = 1.0;

    printf("Computing input similarities...\n");
    zeroMean(X, N, D);

    if (perplexity > 0 || perplexity_list_length > 0) {
        printf("Using perplexity, so normalizing input data (to prevent numerical problems)\n");
        double max_X = .0;
        for (unsigned long i = 0; i < N * D; i++) {
            if (fabs(X[i]) > max_X) max_X = fabs(X[i]);
        }
        for (unsigned long i = 0; i < N * D; i++) X[i] /= max_X;
    } else {
		printf("Not using perplexity, so data are left un-normalized.\n");
    }

    // Compute input similarities for exact t-SNE
    double *P = nullptr;
    unsigned int *row_P = nullptr;
    unsigned int *col_P = nullptr;
    double *val_P = nullptr;
    if (exact) {
		// Loading input similarities if load_affinities == 1
		if (load_affinities == 1) {
			printf("Loading exact input similarities from file...\n");

			P = (double *) malloc(N * N * sizeof(double));
			if (P == NULL) {
				printf("Memory allocation failed!\n");
				exit(1);
			}

			FILE *h;
			size_t result;
			if ((h = fopen("P.dat", "rb")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			result = fread(P, sizeof(double), N * N, h);
			fclose(h);
		} else {

			// Compute similarities
			printf("Theta set to 0, so running exact algorithm\n");
			P = (double *) malloc(N * N * sizeof(double));
			if (P == NULL) {
				printf("Memory allocation failed!\n");
				exit(1);
			}

			computeGaussianPerplexity(X, N, D, P, perplexity, sigma, perplexity_list_length, perplexity_list);

			// Symmetrize input similarities
			printf("Symmetrizing...\n");
			int nN = 0;
			for (int n = 0; n < N; n++) {
				int mN = (n + 1) * N;
				for (int m = n + 1; m < N; m++) {
					P[nN + m] += P[mN + n];
					P[mN + n] = P[nN + m];
					mN += N;
				}
				nN += N;
			}
			double sum_P = .0;
			for (int i = 0; i < N * N; i++) sum_P += P[i];
			for (int i = 0; i < N * N; i++) P[i] /= sum_P;
			//sum_P is just a cute way of writing 2N
			printf("Finished exact calculation of the P.  Sum_p: %lf \n", sum_P);
		}
		// Saving input similarities if load_affinities == 2
		if (load_affinities == 2) {
			printf("Saving exact input similarities to file...\n");
			FILE *h;
			if ((h = fopen("P.dat", "w+b")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			fwrite(P, sizeof(double), N * N, h);
			fclose(h);
		}
	}

	// Compute input similarities for approximate t-SNE
    else {
		// Loading input similarities if load_affinities == 1
		if (load_affinities == 1) {
			printf("Loading approximate input similarities from files...\n");

			row_P = (unsigned int *) malloc((N + 1) * sizeof(unsigned int));
			if (row_P == NULL) {
				printf("Memory allocation failed!\n");
				exit(1);
			}

			FILE *h;
			size_t result;
			if ((h = fopen("P_row.dat", "rb")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			result = fread(row_P, sizeof(unsigned int), N + 1, h);
			fclose(h);

			int numel = row_P[N];
			col_P = (unsigned int *) calloc(numel, sizeof(unsigned int));
			val_P = (double *) calloc(numel, sizeof(double));
			if (col_P == NULL || val_P == NULL) {
				printf("Memory allocation failed!\n");
				exit(1);
			}

			if ((h = fopen("P_val.dat", "rb")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			result = fread(val_P, sizeof(double), numel, h);
			fclose(h);

			if ((h = fopen("P_col.dat", "rb")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			result = fread(col_P, sizeof(unsigned int), numel, h);
			fclose(h);

			printf("   val_P: %f %f %f ... %f %f %f\n", val_P[0], val_P[1], val_P[2],
				   val_P[numel - 3], val_P[numel - 2], val_P[numel - 1]);
			printf("   col_P: %d %d %d ... %d %d %d\n", col_P[0], col_P[1], col_P[2],
				   col_P[numel - 3], col_P[numel - 2], col_P[numel - 1]);
			printf("   row_P: %d %d %d ... %d %d %d\n", row_P[0], row_P[1], row_P[2],
				   row_P[N - 2], row_P[N - 1], row_P[N]);
		} else {
			// Compute asymmetric pairwise input similarities
			int K_to_use;
			double sigma_to_use;

			if (perplexity < 0) {
				printf("Using manually set kernel width\n");
				K_to_use = K;
				sigma_to_use = sigma;
			} else {
                
				if (perplexity > 0) {
                    K_to_use = (int) 3 * perplexity;
                } else {
                    K_to_use = (int) 3 * perplexity_list[0];
                    for (int pp = 1; pp < perplexity_list_length; pp++) {
                        if ((int) 3* perplexity_list[pp] > K_to_use) {
                            K_to_use = (int) 3 * perplexity_list[pp];
						}
                    }
                }                         
				sigma_to_use = -1;
			}

            t0 = now_ms();
            
            printf("Using knn_algo: knn_algo %d\n", knn_algo);
            
            if (knn_algo == 1) {
                printf("Using ANNOY for knn search, with parameters: n_trees %d and search_k %d\n", n_trees, search_k);
                int error_code = computeGaussianPerplexity(X, N, D, &row_P, &col_P, &val_P,
                                                           perplexity, K_to_use, sigma_to_use,
                                                           n_trees, search_k, nthreads,
                                                           perplexity_list_length, perplexity_list, rand_seed);
                if (error_code < 0) return error_code;

            } else if (knn_algo == 2) {
                printf("Using HNSW for knn search\n");
                int error_code = computeGaussianPerplexity(X, N, D, &row_P, &col_P, &val_P,
                                                           perplexity, K_to_use, sigma_to_use,
                                                           nthreads,
                                                           perplexity_list_length, perplexity_list, rand_seed);
                if (error_code < 0) return error_code;

            } else if (knn_algo == 3) {
                printf("Using VP trees for nearest neighbor search\n");
                computeGaussianPerplexity(X, N, D, &row_P, &col_P, &val_P,
                                          perplexity, K_to_use, sigma_to_use,
                                          nthreads, perplexity_list_length, perplexity_list);

            } else {
                printf("Invalid knn_algo param\n");
                free(dY);
                free(uY);
                free(gains);
                exit(1);
            }
            
            t1 = now_ms();
            printf("[T] computeGaussianPerplexity: %.3f ms\n", t1 - t0);

            
            t0 = now_ms();
			// Symmetrize input similarities
			printf("Symmetrizing...\n");
// 			symmetrizeMatrix(&row_P, &col_P, &val_P, N);
            symmetrizeMatrix_fast(&row_P, &col_P, &val_P, N);
            
			double sum_P = .0;
			for (int i = 0; i < row_P[N]; i++) sum_P += val_P[i];
			for (int i = 0; i < row_P[N]; i++) val_P[i] /= sum_P;
            
            
            t1 = now_ms();
            printf("[T] Symmetrizing: %.3f ms\n", t1 - t0);
		}

		// Saving input similarities if load_affinities == 2
		if (load_affinities == 2) {
			printf("Saving approximate input similarities to files...\n");
			int numel = row_P[N];

			FILE *h;
			if ((h = fopen("P_val.dat", "w+b")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			fwrite(val_P, sizeof(double), numel, h);
			fclose(h);

			if ((h = fopen("P_col.dat", "w+b")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			fwrite(col_P, sizeof(unsigned int), numel, h);
			fclose(h);

			if ((h = fopen("P_row.dat", "w+b")) == NULL) {
				printf("Error: could not open data file.\n");
				return -2;
			}
			fwrite(row_P, sizeof(unsigned int), N + 1, h);
			fclose(h);

			printf("   val_P: %f %f %f ... %f %f %f\n", val_P[0], val_P[1], val_P[2],
				   val_P[numel - 3], val_P[numel - 2], val_P[numel - 1]);
			printf("   col_P: %d %d %d ... %d %d %d\n", col_P[0], col_P[1], col_P[2],
				   col_P[numel - 3], col_P[numel - 2], col_P[numel - 1]);
			printf("   row_P: %d %d %d ... %d %d %d\n", row_P[0], row_P[1], row_P[2],
				   row_P[N - 2], row_P[N - 1], row_P[N]);
		}
	}

    // Set random seed
    if (skip_random_init != true) {
        if (rand_seed >= 0) {
            printf("Using random seed: %d\n", rand_seed);
            srand((unsigned int) rand_seed);
        } else {
            printf("Using current time as random seed...\n");
            srand(time(NULL));
        }
    }

    // Initialize solution (randomly)
    if (skip_random_init != true) {
		printf("Randomly initializing the solution.\n");
        for (int i = 0; i < N * no_dims; i++) Y[i] = randn() * .0001;
	printf("Y[0] = %lf\n", Y[0]);
    } else {
		printf("Using the given initialization.\n");
    }

    // If we are doing early exaggeration, we pre-multiply all the P by the coefficient of early exaggeration
    double max_sum_cols = 0;
    // Compute maximum possible exaggeration coefficient, if user requests
    if (early_exag_coeff == 0) {
        for (int n = 0; n < N; n++) {
            double running_sum = 0;
            for (int i = row_P[n]; i < row_P[n + 1]; i++) {
                running_sum += val_P[i];
            }
            if (running_sum > max_sum_cols) max_sum_cols = running_sum;
        }
        early_exag_coeff = (1.0 / (learning_rate * max_sum_cols));
        printf("Max of the val_Ps is: %lf\n", max_sum_cols);
    }

    printf("Exaggerating Ps by %f\n", early_exag_coeff);
    if (exact) {
        for (int i = 0; i < N * N; i++) {
            P[i] *= early_exag_coeff;
        }
    } else {
        for (int i = 0; i < row_P[N]; i++)
            val_P[i] *= early_exag_coeff;
    }

    print_progress(0, Y, N, no_dims);

    // Perform main training loop
    if (exact) {
        printf("Input similarities computed \nLearning embedding...\n");
    } else {
        printf("Input similarities computed (sparsity = %f)!\nLearning embedding...\n",
               (double) row_P[N] / ((double) N * (double) N));
    }

    std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
    
    if (!exact) {
        if (nbody_algorithm == 2) {
            printf("Using FFT approximation.\n");
        } else if (nbody_algorithm == 1) {
            printf("Using the Barnes-Hut approximation.\n");
        } else {
            printf("Error: Undefined algorithm");
            exit(2);
        }
    }
    
    
    if (exact && (want_sn || want_umap_sn)) {
        printf("[Solver] exact + sparse solver: converting dense exact P to full CSR directly.\n");

        denseP_to_full_csr(P, N, &row_P, &col_P, &val_P);

        double sum_P = 0.0;
        for (int i = 0; i < (int)row_P[N]; i++) sum_P += val_P[i];

        printf("[Solver] Sparse P built from dense exact P, nnz=%d, sum_P=%.12e\n",
               (int)row_P[N], sum_P);
    }
    
    
    if (want_sn) {
        if (no_dims != 2) {
            printf("[Solver] FASTTSNE_SOLVER=sn requested, but no_dims != 2. Falling back to GD.\n");
        } else if (df != 1.0) {
            printf("[Solver] FASTTSNE_SOLVER=sn requested, but df != 1.0. Falling back to GD.\n");
        } else if (nbody_algorithm != 2 && nbody_algorithm != 1 && nbody_algorithm != 3) {
            printf("[Solver] FASTTSNE_SOLVER=sn requested, but nbody_algorithm=%d unsupported. Falling back to GD.\n",
                   nbody_algorithm);
        } else {
            printf("[Solver] Using Sparse Newton (sn).\n");
            printf("[Solver] SN mode: %s\n",
                   (nbody_algorithm == 2 ? "FFT" :
                    (nbody_algorithm == 1 ? "BH" : "EXACT")));

            const double mu_auto    = 2e-4 / static_cast<double>(N);
            const double mu_sn      = getenv_double("FASTTSNE_SN_MU", mu_auto);
            const double lin_reltol = getenv_double("FASTTSNE_SN_LIN_RELTOL", 1e-2);
            const int    lin_maxit  = getenv_int("FASTTSNE_SN_LIN_MAXIT", 50);
            const bool   verbose_sn = getenv_bool("FASTTSNE_SN_VERBOSE", true);

            int repulsive_method = -1;
            if (exact || nbody_algorithm == 3) repulsive_method = 0;
            else if (nbody_algorithm == 1)     repulsive_method = 1;
            else if (nbody_algorithm == 2)     repulsive_method = 2;
            else {
                printf("[Solver] SN: unsupported nbody_algorithm=%d\n", nbody_algorithm);
                return -1;
            }

            printf("[Solver] SN params: mu=%.3e (auto=%.3e) lin_reltol=%.3e lin_maxit=%d verbose=%d\n",
                   mu_sn, mu_auto, lin_reltol, lin_maxit, (int)verbose_sn);

            printf("[Solver] SN backend select: exact=%d nbody_algorithm=%d -> repulsive_method=%d\n",
                   (int)exact, nbody_algorithm, repulsive_method);
            fflush(stdout);

//             int sn_err = SparseNewtonTSNE::run_fft_2d(
//                 row_P, col_P, val_P, N, no_dims, Y, max_iter, stop_lying_iter,
//                 mom_switch_iter, momentum, final_momentum, learning_rate, early_exag_coeff,
//                 nthreads, nterms, intervals_per_integer, min_num_intervals, max_step_norm,
//                 mu_sn, lin_reltol, lin_maxit, verbose_sn, repulsive_method, exact
//             );
            int sn_err = SparseNewtonTSNE::run_fft_2d(
                row_P, col_P, val_P, N, no_dims, Y, max_iter, stop_lying_iter,
                mom_switch_iter, momentum, final_momentum, learning_rate, early_exag_coeff,
                nthreads, nterms, intervals_per_integer, min_num_intervals, max_step_norm,
                mu_sn, lin_reltol, lin_maxit, verbose_sn, repulsive_method, exact
            );
            

            if (sn_err < 0) {
                printf("[Solver] Sparse Newton failed (code=%d). Falling back to GD.\n", sn_err);
            } else {
                return 0;
            }
        }
    }
    
    for (int iter = 0; iter < max_iter; iter++) {
        itTest = iter;

        if (exact) {
            // Compute the exact gradient using full P matrix
            computeExactGradient(P, Y, N, no_dims, dY,df);
        } else {
            if (nbody_algorithm == 2) {
                // Use FFT accelerated interpolation based negative gradients
                if (no_dims == 1) {
                    if (df ==1.0) {
                    computeFftGradientOneD(P, row_P, col_P, val_P, Y, N, no_dims, dY, nterms, intervals_per_integer,
                                           min_num_intervals, nthreads);
                    }else {
                        computeFftGradientOneDVariableDf(P, row_P, col_P, val_P, Y, N, no_dims, dY, nterms, intervals_per_integer,
                                           min_num_intervals, nthreads,df );

                    }
                } else {
                    if (df ==1.0) {
                        computeFftGradient(P, row_P, col_P, val_P, Y, N, no_dims, dY, nterms, intervals_per_integer,
                                           min_num_intervals, nthreads);
                    }else {
                        computeFftGradientVariableDf(P, row_P, col_P, val_P, Y, N, no_dims, dY, nterms, intervals_per_integer,
                                           min_num_intervals, nthreads,df );

                    }
                }
            } else if (nbody_algorithm == 1) {
                // Otherwise, compute the negative gradient using the Barnes-Hut approximation
                computeGradient(P, row_P, col_P, val_P, Y, N, no_dims, dY, theta, nthreads);
            }
        }

        if (measure_accuracy) {
            computeGradient(P, row_P, col_P, val_P, Y, N, no_dims, dY, theta, nthreads);
            computeFftGradient(P, row_P, col_P, val_P, Y, N, no_dims, dY, nterms, intervals_per_integer,
                               min_num_intervals, nthreads);
            computeExactGradientTest(Y, N, no_dims,df);
        }

        // We can turn off momentum/gains until after the early exaggeration phase is completed
        if (no_momentum_during_exag) {
            if (iter > stop_lying_iter) {
                for (int i = 0; i < N * no_dims; i++)
                    gains[i] = (sign(dY[i]) != sign(uY[i])) ? (gains[i] + .2) : (gains[i] * .8);
                for (int i = 0; i < N * no_dims; i++) if (gains[i] < .01) gains[i] = .01;
                for (int i = 0; i < N * no_dims; i++) uY[i] = momentum * uY[i] - learning_rate * gains[i] * dY[i];
                for (int i = 0; i < N * no_dims; i++) Y[i] = Y[i] + uY[i];
            } else {
                // During early exaggeration or compression, no trickery (i.e. no momentum, or gains). Just good old
                // fashion gradient descent
                for (int i = 0; i < N * no_dims; i++) Y[i] = Y[i] - dY[i];
            }
        } else {
            for (int i = 0; i < N * no_dims; i++)
                gains[i] = (sign(dY[i]) != sign(uY[i])) ? (gains[i] + .2) : (gains[i] * .8);
            for (int i = 0; i < N * no_dims; i++) if (gains[i] < .01) gains[i] = .01;
            for (int i = 0; i < N * no_dims; i++) uY[i] = momentum * uY[i] - learning_rate * gains[i] * dY[i];

	    // Clip the step sizes if max_step_norm is provided
            if (max_step_norm > 0) {
                for (int i=0; i<N; i++) {
                    double step = 0;
                    for (int j=0; j<no_dims; j++) {
                        step += uY[i*no_dims + j] * uY[i*no_dims + j];
                    }
                    step = sqrt(step);
                    if (step > max_step_norm) {
                        for (int j=0; j<no_dims; j++) {
                            uY[i*no_dims + j] *= (max_step_norm/step);
                        }
		    }
	        }
            }

            for (int i = 0; i < N * no_dims; i++) Y[i] = Y[i] + uY[i];
        }

        // Make solution zero-mean
        zeroMean(Y, N, no_dims);

        // Switch off early exaggeration
        if (iter == stop_lying_iter) {
            printf("Unexaggerating Ps by %f\n", early_exag_coeff);
            if (exact) { for (int i = 0; i < N * N; i++) P[i] /= early_exag_coeff; }
            else { for (int i = 0; i < row_P[N]; i++) val_P[i] /= early_exag_coeff; }
        }
        if (iter == start_late_exag_iter) {
            printf("Exaggerating Ps by %f\n", late_exag_coeff);
            if (exact) { for (int i = 0; i < N * N; i++) P[i] *= late_exag_coeff; }
            else { for (int i = 0; i < row_P[N]; i++) val_P[i] *= late_exag_coeff; }
        }
        if (iter == mom_switch_iter) momentum = final_momentum;

        // Print out progress
        if ((iter+1) % 50 == 0 || iter == max_iter - 1) {
	INITIALIZE_TIME;
        START_TIME;
            double C = .0;
            if (exact) {
                C = evaluateError(P, Y, N, no_dims,df);
            }else{
                if (nbody_algorithm == 2) {
                    C = evaluateErrorFft(row_P, col_P, val_P, Y, N, no_dims,nthreads,df);
                }else {
                    C = evaluateError(row_P, col_P, val_P, Y, N, no_dims,theta, nthreads);
                }
            }
            
            // Adjusting the KL divergence if exaggeration is currently turned on
            // See https://github.com/pavlin-policar/fastTSNE/blob/master/notes/notes.pdf, Section 3.2
            if (iter < stop_lying_iter && stop_lying_iter != -1) {
                C = C/early_exag_coeff - log(early_exag_coeff);
            }
            if (iter >= start_late_exag_iter && start_late_exag_iter != -1) {
                C = C/late_exag_coeff - log(late_exag_coeff);
            }     

            costs[iter] = C;       
    END_TIME("Computing Error");
            
            std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
            printf("Iteration %d (50 iterations in %.2f seconds), cost %f\n", iter+1, std::chrono::duration_cast<std::chrono::milliseconds>(now-start_time).count()/(float)1000.0, C);
            start_time = std::chrono::steady_clock::now();
        }
    }

    // Clean up memory
    free(dY);
    free(uY);
    free(gains);

    if (exact) {
        free(P);
    } else {
        free(row_P);
        free(col_P);
        free(val_P);
    }
    return 0;
}


// Compute gradient of the t-SNE cost function (using Barnes-Hut algorithm)
void TSNE::computeGradient(double *P, unsigned int *inp_row_P, unsigned int *inp_col_P, double *inp_val_P, double *Y,
                           int N, int D, double *dC, double theta, unsigned int nthreads) {
    // Construct space-partitioning tree on current map
    SPTree *tree = new SPTree(D, Y, N);

    // Compute all terms required for t-SNE gradient
    unsigned long SIZE = (unsigned long) N * (unsigned long) D;
    double sum_Q = .0;
    double *pos_f = (double *) calloc(SIZE, sizeof(double));
    double *neg_f = (double *) calloc(SIZE, sizeof(double));
    double *Q = (double *) calloc(N, sizeof(double));
    if (pos_f == NULL || neg_f == NULL || Q == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    tree->computeEdgeForces(inp_row_P, inp_col_P, inp_val_P, N, pos_f, nthreads);

    PARALLEL_FOR(nthreads, N, {
        tree->computeNonEdgeForces(loop_i, theta, neg_f + loop_i * D, Q + loop_i);
    });

    for (int i=0; i<N; i++) {
        sum_Q += Q[i];
    }

    // Compute final t-SNE gradient
    FILE *fp = nullptr;
    if (measure_accuracy) {
        char buffer[500];
        sprintf(buffer, "temp/bh_gradient%d.txt", itTest);
        fp = fopen(buffer, "w"); // Open file for writing
    }
    for (unsigned long i = 0; i < N * D; i++) {
        dC[i] = pos_f[i] - (neg_f[i] / sum_Q);
        if (measure_accuracy) {
            if (i < N) {
                fprintf(fp, "%d, %.12e, %.12e, %.12e,%.12e,%.12e  %.12e\n", i, dC[i * 2], dC[i * 2 + 1], pos_f[i * 2],
                        pos_f[i * 2 + 1], neg_f[i * 2] / sum_Q, neg_f[i * 2 + 1] / sum_Q);
            }
        }
    }
    if (measure_accuracy) {
        fclose(fp);
    }
    free(pos_f);
    free(neg_f);
    delete tree;
}

// Compute the gradient of the t-SNE cost function using the FFT interpolation based approximation for for one
// dimensional Ys
void TSNE::computeFftGradientOneDVariableDf(double *P, unsigned int *inp_row_P, unsigned int *inp_col_P, double *inp_val_P,
                                  double *Y, int N, int D, double *dC, int n_interpolation_points,
                                  double intervals_per_integer, int min_num_intervals, unsigned int nthreads, double df) {
    // Zero out the gradient
    for (unsigned long i = 0; i < N * D; i++) dC[i] = 0.0;

    // Push all the points at which we will evaluate
    // Y is stored row major, with a row corresponding to a single point
    // Find the min and max values of Ys
    double y_min = INFINITY;
    double y_max = -INFINITY;
    for (unsigned long i = 0; i < N; i++) {
        if (Y[i] < y_min) y_min = Y[i];
        if (Y[i] > y_max) y_max = Y[i];
    }

    auto n_boxes = static_cast<int>(fmax(min_num_intervals, (y_max - y_min) / intervals_per_integer));

    int squared_n_terms = 2;
    auto *SquaredChargesQij = new double[N * squared_n_terms];
    auto *SquaredPotentialsQij = new double[N * squared_n_terms]();


    for (unsigned long j = 0; j < N; j++) {
        SquaredChargesQij[j * squared_n_terms + 0] = Y[j];
        SquaredChargesQij[j * squared_n_terms + 1] = 1;
    }



    auto *box_lower_bounds = new double[n_boxes];
    auto *box_upper_bounds = new double[n_boxes];
    auto *y_tilde_spacings = new double[n_interpolation_points];
    auto *y_tilde = new double[n_interpolation_points * n_boxes]();
    auto *fft_kernel_vector = new complex<double>[2 * n_interpolation_points * n_boxes];

    precompute(y_min, y_max, n_boxes, n_interpolation_points, &squared_general_kernel, box_lower_bounds, box_upper_bounds,
               y_tilde_spacings, y_tilde, fft_kernel_vector, df);
    nbodyfft(N, squared_n_terms, Y, SquaredChargesQij, n_boxes, n_interpolation_points, box_lower_bounds, box_upper_bounds,
             y_tilde_spacings, y_tilde, fft_kernel_vector, SquaredPotentialsQij);


    int not_squared_n_terms = 1;
    auto *NotSquaredChargesQij = new double[N * not_squared_n_terms];
    auto *NotSquaredPotentialsQij = new double[N * not_squared_n_terms]();

    for (unsigned long j = 0; j < N; j++) {
        NotSquaredChargesQij[j * not_squared_n_terms + 0] = 1;
    }

    precompute(y_min, y_max, n_boxes, n_interpolation_points, &general_kernel, box_lower_bounds, box_upper_bounds,
               y_tilde_spacings, y_tilde, fft_kernel_vector, df);
    nbodyfft(N, not_squared_n_terms, Y, NotSquaredChargesQij, n_boxes, n_interpolation_points, box_lower_bounds, box_upper_bounds,
             y_tilde_spacings, y_tilde, fft_kernel_vector, NotSquaredPotentialsQij);

    // Compute the normalization constant Z or sum of q_{ij}.
    double sum_Q = 0;
    for (unsigned long i = 0; i < N; i++) {
        double h1 = NotSquaredPotentialsQij[i * not_squared_n_terms+ 0];
        sum_Q += h1;
    }
    sum_Q -= N;

    this->current_sum_Q = sum_Q;

    // Now, figure out the Gaussian component of the gradient. This corresponds to the "attraction" term of the
    // gradient. It was calculated using a fast KNN approach, so here we just use the results that were passed to this
    // function
//    unsigned int ind2 = 0;
  double *pos_f = new double[N];

        PARALLEL_FOR(nthreads, N, {
            double dim1 = 0;
            for (unsigned int i = inp_row_P[loop_i]; i < inp_row_P[loop_i + 1]; i++) {
                // Compute pairwise distance and Q-value
                unsigned int ind3 = inp_col_P[i];
                double d_ij = Y[loop_i] - Y[ind3];
                double q_ij = 1 / (1 + (d_ij * d_ij)/df);
                dim1 += inp_val_P[i] * q_ij * d_ij;
            }
                pos_f[loop_i] = dim1;

        });

    
        double *neg_f = new double[N * 2];
        for (unsigned int i = 0; i < N; i++) {
            double h2 = SquaredPotentialsQij[i * squared_n_terms];
            double h4 = SquaredPotentialsQij[i * squared_n_terms + 1];
            neg_f[i] = ( Y[i] *h4 - h2 ) / sum_Q;
            dC[i ] = (pos_f[i] - neg_f[i ]);
        }

    delete[] SquaredChargesQij;
    delete[] SquaredPotentialsQij;
    delete[] NotSquaredChargesQij;
    delete[] NotSquaredPotentialsQij;
    delete[] pos_f;
    delete[] neg_f;
    delete[] box_lower_bounds;
    delete[] box_upper_bounds;
    delete[] y_tilde_spacings;
    delete[] y_tilde;
    delete[] fft_kernel_vector;
}

// Compute the gradient of the t-SNE cost function using the FFT interpolation based approximation for for one
// dimensional Ys
void TSNE::computeFftGradientOneD(double *P, unsigned int *inp_row_P, unsigned int *inp_col_P, double *inp_val_P,
                                  double *Y, int N, int D, double *dC, int n_interpolation_points,
                                  double intervals_per_integer, int min_num_intervals, unsigned int nthreads) {
    // Zero out the gradient
    for (unsigned long i = 0; i < N * D; i++) dC[i] = 0.0;

    // Push all the points at which we will evaluate
    // Y is stored row major, with a row corresponding to a single point
    // Find the min and max values of Ys
    double y_min = INFINITY;
    double y_max = -INFINITY;
    for (unsigned long i = 0; i < N; i++) {
        if (Y[i] < y_min) y_min = Y[i];
        if (Y[i] > y_max) y_max = Y[i];
    }

    auto n_boxes = static_cast<int>(fmax(min_num_intervals, (y_max - y_min) / intervals_per_integer));

    // The number of "charges" or s+2 sums i.e. number of kernel sums
    int n_terms = 3;

    auto *chargesQij = new double[N * n_terms];
    auto *potentialsQij = new double[N * n_terms]();

    // Prepare the terms that we'll use to compute the sum i.e. the repulsive forces
    for (unsigned long j = 0; j < N; j++) {
        chargesQij[j * n_terms + 0] = 1;
        chargesQij[j * n_terms + 1] = Y[j];
        chargesQij[j * n_terms + 2] = Y[j] * Y[j];
    }

    auto *box_lower_bounds = new double[n_boxes];
    auto *box_upper_bounds = new double[n_boxes];
    auto *y_tilde_spacings = new double[n_interpolation_points];
    auto *y_tilde = new double[n_interpolation_points * n_boxes]();
    auto *fft_kernel_vector = new complex<double>[2 * n_interpolation_points * n_boxes];

    precompute(y_min, y_max, n_boxes, n_interpolation_points, &squared_cauchy, box_lower_bounds, box_upper_bounds,
               y_tilde_spacings, y_tilde, fft_kernel_vector, 1.0);
    nbodyfft(N, n_terms, Y, chargesQij, n_boxes, n_interpolation_points, box_lower_bounds, box_upper_bounds,
             y_tilde_spacings, y_tilde, fft_kernel_vector, potentialsQij);

    delete[] box_lower_bounds;
    delete[] box_upper_bounds;
    delete[] y_tilde_spacings;
    delete[] y_tilde;
    delete[] fft_kernel_vector;

    // Compute the normalization constant Z or sum of q_{ij}. This expression is different from the one in the original
    // paper, but equivalent. This is done so we need only use a single kernel (K_2 in the paper) instead of two
    // different ones. We subtract N at the end because the following sums over all i, j, whereas Z contains i \neq j
    double sum_Q = 0;
    for (unsigned long i = 0; i < N; i++) {
        double phi1 = potentialsQij[i * n_terms + 0];
        double phi2 = potentialsQij[i * n_terms + 1];
        double phi3 = potentialsQij[i * n_terms + 2];

        sum_Q += (1 + Y[i] * Y[i]) * phi1 - 2 * (Y[i] * phi2) + phi3;
    }
    sum_Q -= N;
    this->current_sum_Q = sum_Q;

    // Now, figure out the Gaussian component of the gradient. This corresponds to the "attraction" term of the
    // gradient. It was calculated using a fast KNN approach, so here we just use the results that were passed to this
    // function
//    unsigned int ind2 = 0;
  double *pos_f = new double[N];

        PARALLEL_FOR(nthreads, N, {
            double dim1 = 0;
            for (unsigned int i = inp_row_P[loop_i]; i < inp_row_P[loop_i + 1]; i++) {
                // Compute pairwise distance and Q-value
                unsigned int ind3 = inp_col_P[i];
                double d_ij = Y[loop_i] - Y[ind3];
                double q_ij = 1 / (1 + d_ij * d_ij);
                dim1 += inp_val_P[i] * q_ij * d_ij;
            }
                pos_f[loop_i] = dim1;

        });

    // Make the negative term, or F_rep in the equation 3 of the paper
    double *neg_f = new double[N];
    for (unsigned int n = 0; n < N; n++) {
        neg_f[n] = (Y[n] * potentialsQij[n * n_terms] - potentialsQij[n * n_terms + 1]) / sum_Q;

        dC[n] = pos_f[n] - neg_f[n];
    }

    delete[] chargesQij;
    delete[] potentialsQij;
    delete[] pos_f;
    delete[] neg_f;
}

// Compute the gradient of the t-SNE cost function using the FFT interpolation
// based approximation, with variable degree of freedom df 
void TSNE::computeFftGradientVariableDf(double *P, unsigned int *inp_row_P, unsigned int *inp_col_P, double *inp_val_P, double *Y,
                              int N, int D, double *dC, int n_interpolation_points, double intervals_per_integer,
                              int min_num_intervals, unsigned int nthreads, double df) {


    // Zero out the gradient
    for (unsigned long i = 0; i < N * D; i++) dC[i] = 0.0;

    // For convenience, split the x and y coordinate values
    auto *xs = new double[N];
    auto *ys = new double[N];

    double min_coord = INFINITY;
    double max_coord = -INFINITY;
    // Find the min/max values of the x and y coordinates
    for (unsigned long i = 0; i < N; i++) {
        xs[i] = Y[i * 2 + 0];
        ys[i] = Y[i * 2 + 1];
        if (xs[i] > max_coord) max_coord = xs[i];
        else if (xs[i] < min_coord) min_coord = xs[i];
        if (ys[i] > max_coord) max_coord = ys[i];
        else if (ys[i] < min_coord) min_coord = ys[i];
    }
    // Compute the number of boxes in a single dimension and the total number of boxes in 2d
    auto n_boxes_per_dim = static_cast<int>(fmax(min_num_intervals, (max_coord - min_coord) / intervals_per_integer));


    //printf("min_coord: %lf, max_coord: %lf, n_boxes_per_dim: %d, (max_coord - min_coord) / intervals_per_integer) %d\n", min_coord, max_coord, n_boxes_per_dim, static_cast<int>(  (max_coord - min_coord) / intervals_per_integer));
    // FFTW works faster on numbers that can be written as  2^a 3^b 5^c 7^d
    // 11^e 13^f, where e+f is either 0 or 1, and the other exponents are
    // arbitrary
    int allowed_n_boxes_per_dim[20] = {25,36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96, 100, 110, 120, 130, 140,150, 175, 200};
    if ( n_boxes_per_dim < allowed_n_boxes_per_dim[19] ) {
        //Round up to nearest grid point
        int chosen_i;
        for (chosen_i =0; allowed_n_boxes_per_dim[chosen_i]< n_boxes_per_dim; chosen_i++);
        n_boxes_per_dim = allowed_n_boxes_per_dim[chosen_i];
    }

    //printf(" n_boxes_per_dim: %d\n", n_boxes_per_dim );
    // The number of "charges" or s+2 sums i.e. number of kernel sums
    int squared_n_terms = 3;
    auto *SquaredChargesQij = new double[N * squared_n_terms];
    auto *SquaredPotentialsQij = new double[N * squared_n_terms]();

    // Prepare the terms that we'll use to compute the sum i.e. the repulsive forces
    for (unsigned long j = 0; j < N; j++) {
        SquaredChargesQij[j * squared_n_terms + 0] = xs[j];
        SquaredChargesQij[j * squared_n_terms + 1] = ys[j];
        SquaredChargesQij[j * squared_n_terms + 2] = 1;
    }

    // Compute the number of boxes in a single dimension and the total number of boxes in 2d
    int n_boxes = n_boxes_per_dim * n_boxes_per_dim;

    auto *box_lower_bounds = new double[2 * n_boxes];
    auto *box_upper_bounds = new double[2 * n_boxes];
    auto *y_tilde_spacings = new double[n_interpolation_points];
    int n_interpolation_points_1d = n_interpolation_points * n_boxes_per_dim;
    auto *x_tilde = new double[n_interpolation_points_1d]();
    auto *y_tilde = new double[n_interpolation_points_1d]();
    auto *fft_kernel_tilde = new complex<double>[2 * n_interpolation_points_1d * 2 * n_interpolation_points_1d];

    INITIALIZE_TIME;
    START_TIME;
    precompute_2d(max_coord, min_coord, max_coord, min_coord, n_boxes_per_dim, n_interpolation_points,
                  &squared_general_kernel_2d,
                  box_lower_bounds, box_upper_bounds, y_tilde_spacings, x_tilde, y_tilde, fft_kernel_tilde, df);
    n_body_fft_2d(N, squared_n_terms, xs, ys, SquaredChargesQij, n_boxes_per_dim, n_interpolation_points, box_lower_bounds,
                  box_upper_bounds, y_tilde_spacings, fft_kernel_tilde, SquaredPotentialsQij, nthreads);

    int not_squared_n_terms = 1;
    auto *NotSquaredChargesQij = new double[N * not_squared_n_terms];
    auto *NotSquaredPotentialsQij = new double[N * not_squared_n_terms]();

    // Prepare the terms that we'll use to compute the sum i.e. the repulsive forces
    for (unsigned long j = 0; j < N; j++) {
        NotSquaredChargesQij[j * not_squared_n_terms + 0] = 1;
    }

    precompute_2d(max_coord, min_coord, max_coord, min_coord, n_boxes_per_dim, n_interpolation_points,
                  &general_kernel_2d,
                  box_lower_bounds, box_upper_bounds, y_tilde_spacings, x_tilde, y_tilde, fft_kernel_tilde,df);
    n_body_fft_2d(N, not_squared_n_terms, xs, ys, NotSquaredChargesQij, n_boxes_per_dim, n_interpolation_points, box_lower_bounds,
                  box_upper_bounds, y_tilde_spacings, fft_kernel_tilde, NotSquaredPotentialsQij, nthreads);




    // Compute the normalization constant Z or sum of q_{ij}.
    double sum_Q = 0;
    for (unsigned long i = 0; i < N; i++) {
        double h1 = NotSquaredPotentialsQij[i * not_squared_n_terms+ 0];
        sum_Q += h1;
    }
    sum_Q -= N;

    // Now, figure out the Gaussian component of the gradient. This corresponds to the "attraction" term of the
    // gradient. It was calculated using a fast KNN approach, so here we just use the results that were passed to this
    // function
    unsigned int ind2 = 0;
    double *pos_f = new double[N * 2];
    END_TIME("Total Interpolation");
        START_TIME;
    // Loop over all edges in the graph
                PARALLEL_FOR(nthreads, N, {
                                double dim1 = 0;
                                double dim2 = 0;

                                for (unsigned int i = inp_row_P[loop_i]; i < inp_row_P[loop_i + 1]; i++) {
                                // Compute pairwise distance and Q-value
                                    unsigned int ind3 = inp_col_P[i];
                                    double d_ij = (xs[loop_i] - xs[ind3]) * (xs[loop_i] - xs[ind3]) + (ys[loop_i] - ys[ind3]) * (ys[loop_i] - ys[ind3]);
                                    double q_ij = 1 / (1 + d_ij/df);

                                    dim1 += inp_val_P[i] * q_ij * (xs[loop_i] - xs[ind3]);
                                    dim2 += inp_val_P[i] * q_ij * (ys[loop_i] - ys[ind3]);
                                }
                                pos_f[loop_i * 2 + 0] = dim1;
                                pos_f[loop_i * 2 + 1] = dim2;
                  });

    // Make the negative term, or F_rep in the equation 3 of the paper
    END_TIME("Attractive Forces");

    double *neg_f = new double[N * 2];
    for (unsigned int i = 0; i < N; i++) {
        double h2 = SquaredPotentialsQij[i * squared_n_terms];
        double h3 = SquaredPotentialsQij[i * squared_n_terms + 1];
        double h4 = SquaredPotentialsQij[i * squared_n_terms + 2];
        neg_f[i * 2 + 0] = ( xs[i] *h4 - h2 ) / sum_Q;
        neg_f[i * 2 + 1] = (ys[i] *h4 - h3 ) / sum_Q;

        dC[i * 2 + 0] = (pos_f[i * 2] - neg_f[i * 2]);
        dC[i * 2 + 1] = (pos_f[i * 2 + 1] - neg_f[i * 2 + 1]);


    }

    this->current_sum_Q = sum_Q;

    delete[] pos_f;
    delete[] neg_f;
    delete[] SquaredPotentialsQij;
    delete[] NotSquaredPotentialsQij;
    delete[] SquaredChargesQij;
    delete[] NotSquaredChargesQij;
    delete[] xs;
    delete[] ys;
    delete[] box_lower_bounds;
    delete[] box_upper_bounds;
    delete[] y_tilde_spacings;
    delete[] y_tilde;
    delete[] x_tilde;
    delete[] fft_kernel_tilde;
}

// Compute the gradient of the t-SNE cost function using the FFT interpolation based approximation
void TSNE::computeFftGradient(double *P, unsigned int *inp_row_P, unsigned int *inp_col_P, double *inp_val_P, double *Y,
                              int N, int D, double *dC, int n_interpolation_points, double intervals_per_integer,
                              int min_num_intervals, unsigned int nthreads) {


    // Zero out the gradient
    for (unsigned long i = 0; i < N * D; i++) dC[i] = 0.0;

    // For convenience, split the x and y coordinate values
    auto *xs = new double[N];
    auto *ys = new double[N];

    double min_coord = INFINITY;
    double max_coord = -INFINITY;
    // Find the min/max values of the x and y coordinates
    for (unsigned long i = 0; i < N; i++) {
        xs[i] = Y[i * 2 + 0];
        ys[i] = Y[i * 2 + 1];
        if (xs[i] > max_coord) max_coord = xs[i];
        else if (xs[i] < min_coord) min_coord = xs[i];
        if (ys[i] > max_coord) max_coord = ys[i];
        else if (ys[i] < min_coord) min_coord = ys[i];
    }

    // The number of "charges" or s+2 sums i.e. number of kernel sums
    int n_terms = 4;
    auto *chargesQij = new double[N * n_terms];
    auto *potentialsQij = new double[N * n_terms]();

    // Prepare the terms that we'll use to compute the sum i.e. the repulsive forces
    for (unsigned long j = 0; j < N; j++) {
        chargesQij[j * n_terms + 0] = 1;
        chargesQij[j * n_terms + 1] = xs[j];
        chargesQij[j * n_terms + 2] = ys[j];
        chargesQij[j * n_terms + 3] = xs[j] * xs[j] + ys[j] * ys[j];
    }

    // Compute the number of boxes in a single dimension and the total number of boxes in 2d
    auto n_boxes_per_dim = static_cast<int>(fmax(min_num_intervals, (max_coord - min_coord) / intervals_per_integer));


    // FFTW works faster on numbers that can be written as  2^a 3^b 5^c 7^d
    // 11^e 13^f, where e+f is either 0 or 1, and the other exponents are
    // arbitrary
    int allowed_n_boxes_per_dim[20] = {25,36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96, 100, 110, 120, 130, 140,150, 175, 200};
    if ( n_boxes_per_dim < allowed_n_boxes_per_dim[19] ) {
        //Round up to nearest grid point
        int chosen_i;
        for (chosen_i =0; allowed_n_boxes_per_dim[chosen_i]< n_boxes_per_dim; chosen_i++);
        n_boxes_per_dim = allowed_n_boxes_per_dim[chosen_i];
    }

    int n_boxes = n_boxes_per_dim * n_boxes_per_dim;

    auto *box_lower_bounds = new double[2 * n_boxes];
    auto *box_upper_bounds = new double[2 * n_boxes];
    auto *y_tilde_spacings = new double[n_interpolation_points];
    int n_interpolation_points_1d = n_interpolation_points * n_boxes_per_dim;
    auto *x_tilde = new double[n_interpolation_points_1d]();
    auto *y_tilde = new double[n_interpolation_points_1d]();
    auto *fft_kernel_tilde = new complex<double>[2 * n_interpolation_points_1d * 2 * n_interpolation_points_1d];


    INITIALIZE_TIME;
    START_TIME;
    precompute_2d(max_coord, min_coord, max_coord, min_coord, n_boxes_per_dim, n_interpolation_points,
                  &squared_cauchy_2d,
                  box_lower_bounds, box_upper_bounds, y_tilde_spacings, x_tilde, y_tilde, fft_kernel_tilde,1.0);
    n_body_fft_2d(N, n_terms, xs, ys, chargesQij, n_boxes_per_dim, n_interpolation_points, box_lower_bounds,
                  box_upper_bounds, y_tilde_spacings, fft_kernel_tilde, potentialsQij,nthreads);

    // Compute the normalization constant Z or sum of q_{ij}. This expression is different from the one in the original
    // paper, but equivalent. This is done so we need only use a single kernel (K_2 in the paper) instead of two
    // different ones. We subtract N at the end because the following sums over all i, j, whereas Z contains i \neq j
    double sum_Q = 0;
    for (unsigned long i = 0; i < N; i++) {
        double phi1 = potentialsQij[i * n_terms + 0];
        double phi2 = potentialsQij[i * n_terms + 1];
        double phi3 = potentialsQij[i * n_terms + 2];
        double phi4 = potentialsQij[i * n_terms + 3];

        sum_Q += (1 + xs[i] * xs[i] + ys[i] * ys[i]) * phi1 - 2 * (xs[i] * phi2 + ys[i] * phi3) + phi4;
    }
    sum_Q -= N;

    this->current_sum_Q = sum_Q;

    double *pos_f = new double[N * 2];

    END_TIME("Total Interpolation");
        START_TIME;
    // Now, figure out the Gaussian component of the gradient. This corresponds to the "attraction" term of the
    // gradient. It was calculated using a fast KNN approach, so here we just use the results that were passed to this
    // function
                    PARALLEL_FOR(nthreads, N, {
                                double dim1 = 0;
                                double dim2 = 0;

                                for (unsigned int i = inp_row_P[loop_i]; i < inp_row_P[loop_i + 1]; i++) {
                                // Compute pairwise distance and Q-value
                                    unsigned int ind3 = inp_col_P[i];
                                    double d_ij = (xs[loop_i] - xs[ind3]) * (xs[loop_i] - xs[ind3]) + (ys[loop_i] - ys[ind3]) * (ys[loop_i] - ys[ind3]);
                                    double q_ij = 1 / (1 + d_ij);

                                    dim1 += inp_val_P[i] * q_ij * (xs[loop_i] - xs[ind3]);
                                    dim2 += inp_val_P[i] * q_ij * (ys[loop_i] - ys[ind3]);
                                }
                                pos_f[loop_i * 2 + 0] = dim1;
                                pos_f[loop_i * 2 + 1] = dim2;

                            });
    END_TIME("Attractive Forces");
    //printf("Attractive forces took %lf\n", (diff(start20,end20))/(double)1E6);
                            
    // Make the negative term, or F_rep in the equation 3 of the paper
    double *neg_f = new double[N * 2];
    for (unsigned int i = 0; i < N; i++) {
        neg_f[i * 2 + 0] = (xs[i] * potentialsQij[i * n_terms] - potentialsQij[i * n_terms + 1]) / sum_Q;
        neg_f[i * 2 + 1] = (ys[i] * potentialsQij[i * n_terms] - potentialsQij[i * n_terms + 2]) / sum_Q;

        dC[i * 2 + 0] = pos_f[i * 2] - neg_f[i * 2];
        dC[i * 2 + 1] = pos_f[i * 2 + 1] - neg_f[i * 2 + 1];
    }

    delete[] pos_f;
    delete[] neg_f;
    delete[] potentialsQij;
    delete[] chargesQij;
    delete[] xs;
    delete[] ys;
    delete[] box_lower_bounds;
    delete[] box_upper_bounds;
    delete[] y_tilde_spacings;
    delete[] y_tilde;
    delete[] x_tilde;
    delete[] fft_kernel_tilde;
}


void TSNE::computeExactGradientTest(double *Y, int N, int D, double df ) {
  // Compute the squared Euclidean distance matrix
    double *DD = (double *) malloc(N * N * sizeof(double));
    if (DD == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    computeSquaredEuclideanDistance(Y, N, D, DD);

    // Compute Q-matrix and normalization sum
    double *Q = (double *) malloc(N * N * sizeof(double));
    if (Q == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    double sum_Q = .0;
    int nN = 0;
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < N; m++) {
            if (n != m) {
                Q[nN + m] = 1.0 / pow(1.0 + DD[nN + m]/(double)df, (df));
                sum_Q += Q[nN + m];
            }
        }
        nN += N;
    }

    // Perform the computation of the gradient
    char buffer[500];
    sprintf(buffer, "temp/exact_gradient%d.txt", itTest);
    FILE *fp = fopen(buffer, "w"); // Open file for writing
    nN = 0;
    int nD = 0;
    for (int n = 0; n < N; n++) {
        double testQij = 0;
        double testPos = 0;
        double testNeg1 = 0;
        double testNeg2 = 0;
        double testdC = 0;
        int mD = 0;
        for (int m = 0; m < N; m++) {
            if (n != m) {
                testNeg1 += pow(Q[nN + m],(df +1.0)/df) * (Y[nD + 0] - Y[mD + 0]) / sum_Q;
                testNeg2 += pow(Q[nN + m],(df +1.0)/df) * (Y[nD + 1] - Y[mD + 1]) / sum_Q;
            }
            mD += D;
        }
        fprintf(fp, "%d, %.12e, %.12e\n", n, testNeg1,testNeg2);

        nN += N;
        nD += D;
    }
    fclose(fp);
    free(DD);
    free(Q);

}

// Compute the exact gradient of the t-SNE cost function
void TSNE::computeExactGradient(double *P, double *Y, int N, int D, double *dC, double df) {
    const double eps = DBL_MIN;

    // zero gradient
    const unsigned long ND = (unsigned long)N * (unsigned long)D;
    for (unsigned long i = 0; i < ND; i++) dC[i] = 0.0;

    double sum_Q = 0.0;

    if (D == 2) {
        for (int n = 0; n < N; n++) {
            const double yn0 = Y[2 * n + 0];
            const double yn1 = Y[2 * n + 1];

            for (int m = n + 1; m < N; m++) {
                const double dx0 = yn0 - Y[2 * m + 0];
                const double dx1 = yn1 - Y[2 * m + 1];
                const double d2  = dx0 * dx0 + dx1 * dx1;

                const double qbase = 1.0 / (1.0 + d2 / df);
                const double qpow  = std::pow(qbase, df);

                sum_Q += 2.0 * qpow;
            }
        }
    } else {
        for (int n = 0; n < N; n++) {
            const int nD = n * D;
            for (int m = n + 1; m < N; m++) {
                const int mD = m * D;

                double d2 = 0.0;
                for (int d = 0; d < D; d++) {
                    const double diff = Y[nD + d] - Y[mD + d];
                    d2 += diff * diff;
                }

                const double qbase = 1.0 / (1.0 + d2 / df);
                const double qpow  = std::pow(qbase, df);

                sum_Q += 2.0 * qpow;
            }
        }
    }

    sum_Q = std::max(sum_Q, eps);
    
    if (D == 2) {
        for (int n = 0; n < N; n++) {
            const double yn0 = Y[2 * n + 0];
            const double yn1 = Y[2 * n + 1];
            const int nN = n * N;

            for (int m = n + 1; m < N; m++) {
                const double dx0 = yn0 - Y[2 * m + 0];
                const double dx1 = yn1 - Y[2 * m + 1];
                const double d2  = dx0 * dx0 + dx1 * dx1;

                const double qbase = 1.0 / (1.0 + d2 / df);
                const double qpow  = std::pow(qbase, df);
                const double qnorm = qpow / sum_Q;

                const double mult_nm = (P[nN + m]     - qnorm) * qbase;
                const double mult_mn = (P[m * N + n]  - qnorm) * qbase;

                dC[2 * n + 0] += dx0 * mult_nm;
                dC[2 * n + 1] += dx1 * mult_nm;

                dC[2 * m + 0] -= dx0 * mult_mn;
                dC[2 * m + 1] -= dx1 * mult_mn;
            }
        }
    } else {
        for (int n = 0; n < N; n++) {
            const int nN = n * N;
            const int nD = n * D;

            for (int m = n + 1; m < N; m++) {
                const int mD = m * D;

                double d2 = 0.0;
                for (int d = 0; d < D; d++) {
                    const double diff = Y[nD + d] - Y[mD + d];
                    d2 += diff * diff;
                }

                const double qbase = 1.0 / (1.0 + d2 / df);
                const double qpow  = std::pow(qbase, df);
                const double qnorm = qpow / sum_Q;

                const double mult_nm = (P[nN + m]    - qnorm) * qbase;
                const double mult_mn = (P[m * N + n] - qnorm) * qbase;

                for (int d = 0; d < D; d++) {
                    const double diff = Y[nD + d] - Y[mD + d];
                    dC[nD + d] += diff * mult_nm;
                    dC[mD + d] -= diff * mult_mn;
                }
            }
        }
    }
}



// Evaluate t-SNE cost function (exactly)
double TSNE::evaluateError(double *P, double *Y, int N, int D, double df) {
    // Compute the squared Euclidean distance matrix
    double *DD = (double *) malloc(N * N * sizeof(double));
    double *Q = (double *) malloc(N * N * sizeof(double));
    if (DD == NULL || Q == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    computeSquaredEuclideanDistance(Y, N, D, DD);

    // Compute Q-matrix and normalization sum
    int nN = 0;
    double sum_Q = DBL_MIN;
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < N; m++) {
            if (n != m) {
                //Q[nN + m] = 1.0 / pow(1.0 + DD[nN + m]/(double)df, df);
                Q[nN + m] = 1.0 / (1.0 + DD[nN + m]/(double)df);
                Q[nN +m ] = pow(Q[nN +m ], df);
                sum_Q += Q[nN + m];
            } else Q[nN + m] = DBL_MIN;
        }
        nN += N;
    }
    //printf("sum_Q: %e", sum_Q);
    for (int i = 0; i < N * N; i++) Q[i] /= sum_Q;

    // Sum t-SNE error
    double C = .0;
    for (int n = 0; n < N * N; n++) {
        C += P[n] * log((P[n] + FLT_MIN) / (Q[n] + FLT_MIN));
    }

    // Clean up memory
    free(DD);
    free(Q);
    return C;
}

// Evaluate t-SNE cost function (approximately) using FFT
double TSNE::evaluateErrorFft(unsigned int *row_P, unsigned int *col_P, double *val_P, double *Y, int N, int D,unsigned int nthreads, double df) {
    // Get estimate of normalization term

    double sum_Q = this->current_sum_Q;

    // Loop over all edges to compute t-SNE error
    double C = .0;
        PARALLEL_FOR(nthreads,N,{
        double *buff = (double *) calloc(D, sizeof(double));
        int ind1 = loop_i * D;
        double temp = 0;
        for (int i = row_P[loop_i]; i < row_P[loop_i + 1]; i++) {
            double Q = .0;
            int ind2 = col_P[i] * D;
            for (int d = 0; d < D; d++) buff[d] = Y[ind1 + d];
            for (int d = 0; d < D; d++) buff[d] -= Y[ind2 + d];
            for (int d = 0; d < D; d++) Q += buff[d] * buff[d];
            Q = pow(1.0 / (1.0 + Q/df),  df) / sum_Q;
            temp += val_P[i] * log((val_P[i] + FLT_MIN) / (Q + FLT_MIN));
        }
        C += temp;
        free(buff);
    });

    // Clean up memory
    return C;
}


// Evaluate t-SNE cost function (approximately)
double TSNE::evaluateError(unsigned int *row_P, unsigned int *col_P, double *val_P, double *Y, int N, int D,
                           double theta, unsigned int nthreads) {
    // Get estimate of normalization term
    SPTree *tree = new SPTree(D, Y, N);
    double *buff = (double *) calloc(D, sizeof(double));
    double sum_Q = .0;
    for (int n = 0; n < N; n++) tree->computeNonEdgeForces(n, theta, buff, &sum_Q);

    double C = .0;
        PARALLEL_FOR(nthreads,N,{
        double *buff = (double *) calloc(D, sizeof(double));
        int ind1 = loop_i * D;
        double temp = 0;
        for (int i = row_P[loop_i]; i < row_P[loop_i + 1]; i++) {
            double Q = .0;
            int ind2 = col_P[i] * D;
            for (int d = 0; d < D; d++) buff[d] = Y[ind1 + d];
            for (int d = 0; d < D; d++) buff[d] -= Y[ind2 + d];
            for (int d = 0; d < D; d++) Q += buff[d] * buff[d];
            Q = (1.0 / (1.0 + Q)) / sum_Q;
            temp += val_P[i] * log((val_P[i] + FLT_MIN) / (Q + FLT_MIN));
        }
        C += temp;
        free(buff);
    });

    // Clean up memory
    free(buff);
    delete tree;
    return C;
}


// Converts an array of [squared] Euclidean distances into similarities aka affinities
// using a specified perplexity value (or a specified kernel width)
double TSNE::distances2similarities(double *D, double *P, int N, int n, double perplexity, double sigma, bool ifSquared)  {

    /* D          - a pointer to the array of distances
       P          - a pointer to the array of similarities
       N          - length of D and P
       n          - index of the point that should have D = 0
       perplexity - target perplexity
       sigma      - kernel width if perplexity == -1
       ifSquared  - if D contains squared distances (TRUE) or not (FALSE) */

    double sum_P;
    double beta;

    if (perplexity > 0) {
        // Using binary search to find the appropriate kernel width
        double min_beta = -DBL_MAX;
        double max_beta =  DBL_MAX;
        double tol = 1e-5;
        int max_iter = 200;
        int iter = 0;
        bool found = false;
        beta = 1.0;

        // Iterate until we found a good kernel width
        while(!found && iter < max_iter) {
            // Apply Gaussian kernel
            for(int m = 0; m < N; m++) P[m] = exp(-beta * (ifSquared ? D[m] : D[m]*D[m]));
            if (n>=0) P[n] = DBL_MIN;

            // Compute entropy
            sum_P = DBL_MIN;
            for(int m = 0; m < N; m++) sum_P += P[m];
            double H = 0.0;
            for(int m = 0; m < N; m++) H += beta * ((ifSquared ? D[m] : D[m]*D[m]) * P[m]);
            H = (H / sum_P) + log(sum_P);

            // Evaluate whether the entropy is within the tolerance level
            double Hdiff = H - log(perplexity);
            if(Hdiff < tol && -Hdiff < tol) {
                found = true;
            }
            else {
                if(Hdiff > 0) {
                    min_beta = beta;
                    if(max_beta == DBL_MAX || max_beta == -DBL_MAX)
                        beta *= 2.0;
                    else
                        beta = (beta + max_beta) / 2.0;
                }
                else {
                    max_beta = beta;
                    if(min_beta == -DBL_MAX || min_beta == DBL_MAX)
                        beta /= 2.0;
                    else
                        beta = (beta + min_beta) / 2.0;
                }
            }

            // Update iteration counter
            iter++;
        }
    }else{
        // Using fixed kernel width: no iterations needed
        beta = 1/(2*sigma*sigma);
        for(int m = 0; m < N; m++) P[m] = exp(-beta * (ifSquared ? D[m] : D[m]*D[m]));
        if (n >= 0) P[n] = DBL_MIN;

        sum_P = DBL_MIN;
        for(int m = 0; m < N; m++) sum_P += P[m];
    }

    // Normalize
    for(int m = 0; m < N; m++) P[m] /= sum_P;

    return beta;
}


// Converts an array of [squared] Euclidean distances into similarities aka affinities
// using a list of perplexities
double TSNE::distances2similarities(double *D, double *P, int N, int n, double perplexity, double sigma, bool ifSquared, 
                                    int perplexity_list_length, double *perplexity_list)  {

    // if perplexity != 0 then defaulting to using this perplexity (or fixed sigma)
    if (perplexity != 0) {
        double beta = distances2similarities(D, P, N, n, perplexity, sigma, true);
        return beta;
    }

    // otherwise averaging similarities using all perplexities in perplexity_list
	double *tmp = (double*) malloc(N * sizeof(double));
	if(tmp == NULL) { printf("Memory allocation failed!\n"); exit(1); }
	double beta = distances2similarities(D, P, N, n, perplexity_list[0], sigma, true);

	for (int m=1; m < perplexity_list_length; m++){
		beta = distances2similarities(D, tmp, N, n, perplexity_list[m], sigma, true);
		for (int i=0; i<N; i++){
			P[i] += tmp[i];
		}
	}

	for (int i=0; i<N; i++){
		P[i] /= perplexity_list_length;
	}

	return beta;
}


// Compute input similarities using exact algorithm
void TSNE::computeGaussianPerplexity(double *X, int N, int D, double *P, double perplexity, double sigma,
                                     int perplexity_list_length, double *perplexity_list) {
    if (perplexity < 0) {
        printf("Using manually set kernel width\n");
    } else {
        printf("Using perplexity, not the manually set kernel width\n");
    }

    // Compute the squared Euclidean distance matrix
    double *DD = (double *) malloc(N * N * sizeof(double));
    if (DD == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    computeSquaredEuclideanDistance(X, N, D, DD);

    // Convert distances to similarities using Gaussian kernel row by row
    int nN = 0;
    double beta;
    for (int n = 0; n < N; n++) {
        beta = distances2similarities(&DD[nN], &P[nN], N, n, perplexity, sigma, true, 
                                      perplexity_list_length, perplexity_list);
        nN += N;
    }

    // Clean up memory
    free(DD);
}

// -----------------------------------------------------------------------
// knn_algo == 1: Annoy
// -----------------------------------------------------------------------
int TSNE::computeGaussianPerplexity(
        double *X, int N, int D,
        unsigned int **_row_P, unsigned int **_col_P, double **_val_P,
        double perplexity, int K, double sigma,
        int num_trees, int search_k,        // Annoy 专有参数
        unsigned int nthreads,
        int perplexity_list_length, double *perplexity_list,
        int rand_seed)
{
    if (perplexity > K) printf("Perplexity should be lower than K!\n");
 
    printf("Going to allocate memory. N: %d, K: %d, N*K = %d\n", N, K, N * K);
    *_row_P = (unsigned int *) malloc((N + 1) * sizeof(unsigned int));
    *_col_P = (unsigned int *) calloc(N * K, sizeof(unsigned int));
    *_val_P = (double *)       calloc(N * K, sizeof(double));
    if (!*_row_P || !*_col_P || !*_val_P) { printf("Memory allocation failed!\n"); exit(1); }
 
    unsigned int *row_P = *_row_P;
    unsigned int *col_P = *_col_P;
    double       *val_P = *_val_P;
    row_P[0] = 0;
    for (int n = 0; n < N; n++) row_P[n + 1] = row_P[n] + (unsigned int)K;
 
    printf("Building Annoy tree...\n");
    AnnoyIndex<int, double, Euclidean, Kiss32Random> tree(D);
    if (rand_seed > 0) tree.set_seed(rand_seed);
 
    std::vector<double> item_buf((size_t)N * D);
    for (int i = 0; i < N; i++) {
        double *dst = item_buf.data() + (size_t)i * D;
        std::memcpy(dst, X + (size_t)i * D, D * sizeof(double));
        tree.add_item(i, dst);
    }
    tree.build(num_trees);
 
    {
        std::vector<int>    ci;
        std::vector<double> cd;
        const int check_n = std::min(N, 100);
        for (int n = 0; n < check_n; n++) {
            ci.clear(); cd.clear();
            tree.get_nns_by_item(n, K + 1, search_k, &ci, &cd);
            if ((int)ci.size() < K + 1) {
                printf("Requesting K+1=%d neighbors, but ANNOY returned only %zu. "
                       "Please increase search_k\n", K + 1, ci.size());
                return -1;
            }
        }
    }
 
    printf("Done building tree. Beginning nearest neighbor search...\n");
    printf("parallel (%u threads)\n", nthreads);
 
    std::atomic<int>  n_done{0};
    std::atomic<bool> any_error{false};
    const int T = (int)nthreads;
    std::vector<std::thread> threads;
    threads.reserve((size_t)T);
 
    for (int t = 0; t < T; t++) {
        const int bi = t * N / T;
        const int ei = (t + 1 == T) ? N : (t + 1) * N / T;
 
        threads.emplace_back([&, t, bi, ei]() {
            std::vector<int>    closest;
            std::vector<double> closest_dist;
            closest.reserve((size_t)K + 2);
            closest_dist.reserve((size_t)K + 2);
            std::vector<double> cur_P((size_t)K);
 
            for (int n = bi; n < ei; n++) {
                closest.clear();
                closest_dist.clear();
 
                tree.get_nns_by_item(n, K + 1, search_k, &closest, &closest_dist);
 
                if ((int)closest.size() < K + 1) {
                    any_error.store(true, std::memory_order_relaxed);
                    fprintf(stderr, "[thread %d] point %d: only %zu neighbors\n",
                            t, n, closest.size());
                    return;
                }
 
                // 原版行为：skip index 0（self），ifSquared=false
                distances2similarities(
                    closest_dist.data() + 1, cur_P.data(),
                    K, -1, perplexity, sigma, /*ifSquared=*/false,
                    perplexity_list_length, perplexity_list);
 
                const unsigned int base = row_P[n];
                for (int m = 0; m < K; m++) {
                    col_P[base + m] = (unsigned int)closest[(size_t)m + 1];
                    val_P[base + m] = cur_P[(size_t)m];
                }
 
                n_done.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
 
    while (!any_error.load(std::memory_order_relaxed)) {
        int v = n_done.load(std::memory_order_relaxed);
        fprintf(stderr, "\rKNN search: %d / %d (%.1f%%)", v, N, 100.0 * v / N);
        fflush(stderr);
        if (v >= N) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    fprintf(stderr, "\n");
 
    for (auto &th : threads) th.join();
    if (any_error.load()) return -1;
 
    printf("Nearest neighbor search complete.\n");
    return 0;
}
 
 
// -----------------------------------------------------------------------
// knn_algo == 2: HNSW
// -----------------------------------------------------------------------
int TSNE::computeGaussianPerplexity(
        double *X, int N, int D,
        unsigned int **_row_P, unsigned int **_col_P, double **_val_P,
        double perplexity, int K, double sigma,
        unsigned int nthreads,
        int perplexity_list_length, double *perplexity_list,
        int rand_seed)
{
    if (nthreads == 0) nthreads = std::thread::hardware_concurrency();
 
    const int M               = 16;
    const int ef_construction = 200;
    const int ef_search       = std::max(200, K * 3);
 
    printf("Using HNSW for knn search: M=%d ef_construction=%d ef_search=%d\n",
           M, ef_construction, ef_search);
 
    printf("Going to allocate memory. N: %d, K: %d, N*K = %d\n", N, K, N * K);
    *_row_P = (unsigned int *) malloc((N + 1) * sizeof(unsigned int));
    *_col_P = (unsigned int *) calloc((size_t)N * K, sizeof(unsigned int));
    *_val_P = (double *)       calloc((size_t)N * K, sizeof(double));
    if (!*_row_P || !*_col_P || !*_val_P) { printf("Memory allocation failed!\n"); exit(1); }
 
    unsigned int *row_P = *_row_P;
    unsigned int *col_P = *_col_P;
    double       *val_P = *_val_P;
    row_P[0] = 0;
    for (int n = 0; n < N; n++) row_P[n + 1] = row_P[n] + (unsigned int)K;
 
    // double → float（hnswlib 内部使用 float）
    std::vector<float> X_f((size_t)N * D);
    for (size_t i = 0; i < (size_t)N * D; i++) X_f[i] = (float)X[i];
 
    printf("Building HNSW index (M=%d, ef_construction=%d)...\n", M, ef_construction);
    hnswlib::L2Space space(D);
    hnswlib::HierarchicalNSW<float> hnsw(
        &space, (size_t)N, M, ef_construction,
        (rand_seed > 0) ? (size_t)rand_seed : 100);
    hnsw.setEf(ef_search);
 
    // 并行构建索引
    PARALLEL_FOR(nthreads, N, {
        hnsw.addPoint(X_f.data() + (size_t)loop_i * D, (hnswlib::labeltype)loop_i);
    });
    printf("HNSW index built.\n");
 
    printf("Done building index. Beginning nearest neighbor search...\n");
    printf("parallel (%u threads)\n", nthreads);
 
    std::atomic<int>  n_done{0};
    std::atomic<bool> any_error{false};
    const int T = (int)nthreads;
    std::vector<std::thread> threads;
    threads.reserve((size_t)T);
 
    for (int t = 0; t < T; t++) {
        const int bi = t * N / T;
        const int ei = (t + 1 == T) ? N : (t + 1) * N / T;
 
        threads.emplace_back([&, t, bi, ei]() {
            std::vector<double>       cur_P((size_t)K);
            std::vector<double>       nn_dist_sq((size_t)K);
            std::vector<unsigned int> nn_idx((size_t)K);
 
            for (int n = bi; n < ei; n++) {
                auto result = hnsw.searchKnn(
                    X_f.data() + (size_t)n * D, (size_t)(K + 1));
 
                if ((int)result.size() < K + 1) {
                    any_error.store(true, std::memory_order_relaxed);
                    fprintf(stderr, "[thread %d] point %d: only %zu neighbors\n",
                            t, n, result.size());
                    return;
                }
 
                // heap 里跳过 self，取 K 个非 self 邻居
                int filled = 0;
                while (!result.empty() && filled < K) {
                    auto [dsq, lbl] = result.top(); result.pop();
                    if ((int)lbl != n) {
                        nn_dist_sq[filled] = (double)dsq;
                        nn_idx    [filled] = (unsigned int)lbl;
                        filled++;
                    }
                }
 
                if (filled < K) {
                    any_error.store(true, std::memory_order_relaxed);
                    fprintf(stderr, "[thread %d] point %d: only %d non-self neighbors\n",
                            t, n, filled);
                    return;
                }
 
                // L2Space 返回已平方距离，ifSquared=true
                distances2similarities(
                    nn_dist_sq.data(), cur_P.data(),
                    K, -1, perplexity, sigma, /*ifSquared=*/true,
                    perplexity_list_length, perplexity_list);
 
                const unsigned int base = row_P[n];
                for (int m = 0; m < K; m++) {
                    col_P[base + m] = nn_idx[m];
                    val_P[base + m] = cur_P[m];
                }
 
                n_done.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
 
    while (!any_error.load(std::memory_order_relaxed)) {
        int v = n_done.load(std::memory_order_relaxed);
        fprintf(stderr, "\rKNN search: %d / %d (%.1f%%)", v, N, 100.0 * v / N);
        fflush(stderr);
        if (v >= N) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    fprintf(stderr, "\n");
 
    for (auto &th : threads) th.join();
    if (any_error.load()) return -1;
 
    printf("Nearest neighbor search complete.\n");
    return 0;
}
 
 
// -----------------------------------------------------------------------
// knn_algo == 3: VP tree
// -----------------------------------------------------------------------
void TSNE::computeGaussianPerplexity(
        double *X, int N, int D,
        unsigned int **_row_P, unsigned int **_col_P, double **_val_P,
        double perplexity, int K, double sigma,
        unsigned int nthreads,
        int perplexity_list_length, double *perplexity_list)
{
    if (perplexity > K) printf("Perplexity should be lower than K!\n");
 
    printf("Going to allocate memory. N: %d, K: %d, N*K = %d\n", N, K, N * K);
    *_row_P = (unsigned int *) malloc((N + 1) * sizeof(unsigned int));
    *_col_P = (unsigned int *) calloc(N * K, sizeof(unsigned int));
    *_val_P = (double *)       calloc(N * K, sizeof(double));
    if (!*_row_P || !*_col_P || !*_val_P) { printf("Memory allocation failed!\n"); exit(1); }
 
    unsigned int *row_P = *_row_P;
    unsigned int *col_P = *_col_P;
    double       *val_P = *_val_P;
    row_P[0] = 0;
    for (int n = 0; n < N; n++) row_P[n + 1] = row_P[n] + (unsigned int)K;
 
    printf("Building VP tree...\n");
    VpTree<DataPoint, euclidean_distance> *tree = new VpTree<DataPoint, euclidean_distance>();
    vector<DataPoint> obj_X(N, DataPoint(D, -1, X));
    for (int n = 0; n < N; n++) obj_X[n] = DataPoint(D, n, X + n * D);
    tree->create(obj_X);
    printf("Done building tree. Beginning nearest neighbor search...\n");
 
    ProgressBar bar(N, 60);
    std::cout << "parallel (" << nthreads << " threads):" << std::endl;
    std::vector<std::thread> threads(nthreads);
 
    for (int t = 0; t < (int)nthreads; t++) {
        threads[t] = std::thread(std::bind(
            [&](const int bi, const int ei, const int t) {
                for (int n = bi; n < ei; n++) {
                    std::vector<double>   cur_P(K);
                    vector<DataPoint>     indices;
                    vector<double>        distances;
                    tree->search(obj_X[n], K + 1, &indices, &distances);
                    distances2similarities(
                        &distances[1], &cur_P[0], K, -1,
                        perplexity, sigma, false,
                        perplexity_list_length, perplexity_list);
                    ++bar;
                    if (t == 0 && n % 100 == 0) bar.display();
                    for (unsigned int m = 0; m < (unsigned int)K; m++) {
                        col_P[row_P[n] + m] = (unsigned int)indices[m + 1].index();
                        val_P[row_P[n] + m] = cur_P[m];
                    }
                }
            },
            t * N / nthreads,
            (t + 1 == (int)nthreads) ? N : (t + 1) * N / nthreads,
            t));
    }
    std::for_each(threads.begin(), threads.end(), [](std::thread &x) { x.join(); });
    bar.display();
    printf("\n");
    obj_X.clear();
    delete tree;
}


// Symmetrizes a sparse matrix
void TSNE::symmetrizeMatrix(unsigned int **_row_P, unsigned int **_col_P, double **_val_P, int N) {
    // Get sparse matrix
    unsigned int *row_P = *_row_P;
    unsigned int *col_P = *_col_P;
    double *val_P = *_val_P;

    // Count number of elements and row counts of symmetric matrix
    int *row_counts = (int *) calloc(N, sizeof(int));
    if (row_counts == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    for (int n = 0; n < N; n++) {
        for (int i = row_P[n]; i < row_P[n + 1]; i++) {

            // Check whether element (col_P[i], n) is present
            bool present = false;
            for (int m = row_P[col_P[i]]; m < row_P[col_P[i] + 1]; m++) {
                if (col_P[m] == n) present = true;
            }
            if (present) row_counts[n]++;
            else {
                row_counts[n]++;
                row_counts[col_P[i]]++;
            }
        }
    }
    int no_elem = 0;
    for (int n = 0; n < N; n++) no_elem += row_counts[n];

    // Allocate memory for symmetrized matrix
    unsigned int *sym_row_P = (unsigned int *) malloc((N + 1) * sizeof(unsigned int));
    unsigned int *sym_col_P = (unsigned int *) malloc(no_elem * sizeof(unsigned int));
    double *sym_val_P = (double *) malloc(no_elem * sizeof(double));
    if (sym_row_P == NULL || sym_col_P == NULL || sym_val_P == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }

    // Construct new row indices for symmetric matrix
    sym_row_P[0] = 0;
    for (int n = 0; n < N; n++) sym_row_P[n + 1] = sym_row_P[n] + (unsigned int) row_counts[n];

    // Fill the result matrix
    int *offset = (int *) calloc(N, sizeof(int));
    if (offset == NULL) {
        printf("Memory allocation failed!\n");
        exit(1);
    }
    for (int n = 0; n < N; n++) {
        for (unsigned int i = row_P[n];
             i < row_P[n + 1]; i++) {                                  // considering element(n, col_P[i])

            // Check whether element (col_P[i], n) is present
            bool present = false;
            for (unsigned int m = row_P[col_P[i]]; m < row_P[col_P[i] + 1]; m++) {
                if (col_P[m] == n) {
                    present = true;
                    if (n <=
                        col_P[i]) {                                                 // make sure we do not add elements twice
                        sym_col_P[sym_row_P[n] + offset[n]] = col_P[i];
                        sym_col_P[sym_row_P[col_P[i]] + offset[col_P[i]]] = n;
                        sym_val_P[sym_row_P[n] + offset[n]] = val_P[i] + val_P[m];
                        sym_val_P[sym_row_P[col_P[i]] + offset[col_P[i]]] = val_P[i] + val_P[m];
                    }
                }
            }

            // If (col_P[i], n) is not present, there is no addition involved
            if (!present) {
                sym_col_P[sym_row_P[n] + offset[n]] = col_P[i];
                sym_col_P[sym_row_P[col_P[i]] + offset[col_P[i]]] = n;
                sym_val_P[sym_row_P[n] + offset[n]] = val_P[i];
                sym_val_P[sym_row_P[col_P[i]] + offset[col_P[i]]] = val_P[i];
            }

            // Update offsets
            if (!present || (n <= col_P[i])) {
                offset[n]++;
                if (col_P[i] != n) offset[col_P[i]]++;
            }
        }
    }

    // Divide the result by two
    for (int i = 0; i < no_elem; i++) sym_val_P[i] /= 2.0;

    // Return symmetrized matrices
    free(*_row_P);
    *_row_P = sym_row_P;
    free(*_col_P);
    *_col_P = sym_col_P;
    free(*_val_P);
    *_val_P = sym_val_P;

    // Free up some memory
    free(offset);
    free(row_counts);
}


struct EdgeKV {
    uint64_t k;
    double   v;
};

void TSNE::symmetrizeMatrix_fast(unsigned int **_row_P, unsigned int **_col_P, double **_val_P, int N) {
    unsigned int *row_P = *_row_P;
    unsigned int *col_P = *_col_P;
    double *val_P = *_val_P;

    const int M = (int)row_P[N];
    if (M <= 0) return;

    // 1) pack (key,val)
    std::vector<EdgeKV> ev;
    ev.resize((size_t)M);

    for (int i = 0; i < N; i++) {
        for (unsigned int p = row_P[i]; p < row_P[i+1]; p++) {
            const unsigned int j = col_P[p];
            ev[p].k = edgekey_u64((uint32_t)i, (uint32_t)j);
            ev[p].v = val_P[p];
        }
    }

    // 2) parallel sort by key
    ips4o::sort(ev.begin(), ev.end(),
        [](const EdgeKV& a, const EdgeKV& b){ return a.k < b.k; }
    );

    // 3) merge duplicates -> store undirected edges
    std::vector<uint32_t> ei; ei.reserve((size_t)M);
    std::vector<uint32_t> ej; ej.reserve((size_t)M);
    std::vector<double>   ew; ew.reserve((size_t)M);

    int t = 0;
    while (t < M) {
        const uint64_t k0 = ev[t].k;
        double s = ev[t].v;
        int t1 = t + 1;
        while (t1 < M && ev[t1].k == k0) {
            s += ev[t1].v;
            t1++;
        }

        // match original logic: (p_ij + p_ji)/2
        s *= 0.5;

        uint32_t a, b;
        unpack_edgekey_u64(k0, a, b);
        if (a != b) {
            ei.push_back(a);
            ej.push_back(b);
            ew.push_back(s);
        }
        t = t1;
    }

    const int E = (int)ei.size();

    // 4) build symmetric CSR
    std::vector<int> deg(N, 0);
    for (int k = 0; k < E; k++) {
        deg[ei[k]]++;
        deg[ej[k]]++;
    }

    unsigned int *row2 = (unsigned int*) std::malloc((N+1) * sizeof(unsigned int));
    if (!row2) { std::printf("Memory allocation failed!\n"); std::exit(1); }
    row2[0] = 0;
    for (int i = 0; i < N; i++) row2[i+1] = row2[i] + (unsigned int)deg[i];

    const int M2 = (int)row2[N];
    unsigned int *col2 = (unsigned int*) std::malloc((size_t)M2 * sizeof(unsigned int));
    double       *val2 = (double*)       std::malloc((size_t)M2 * sizeof(double));
    if (!col2 || !val2) { std::printf("Memory allocation failed!\n"); std::exit(1); }

    std::vector<unsigned int> cur(N);
    for (int i = 0; i < N; i++) cur[i] = row2[i];

    for (int k = 0; k < E; k++) {
        const unsigned int a = ei[k];
        const unsigned int b = ej[k];
        const double w = ew[k];

        unsigned int pa = cur[a]++;
        col2[pa] = b;
        val2[pa] = w;

        unsigned int pb = cur[b]++;
        col2[pb] = a;
        val2[pb] = w;
    }

    std::free(*_row_P); std::free(*_col_P); std::free(*_val_P);
    *_row_P = row2;
    *_col_P = col2;
    *_val_P = val2;
}


// Compute squared Euclidean distance matrix
void TSNE::computeSquaredEuclideanDistance(double *X, int N, int D, double *DD) {
    const double *XnD = X;
    for (int n = 0; n < N; ++n, XnD += D) {
        const double *XmD = XnD + D;
        double *curr_elem = &DD[n * N + n];
        *curr_elem = 0.0;
        double *curr_elem_sym = curr_elem + N;
        for (int m = n + 1; m < N; ++m, XmD += D, curr_elem_sym += N) {
            *(++curr_elem) = 0.0;
            for (int d = 0; d < D; ++d) {
                *curr_elem += (XnD[d] - XmD[d]) * (XnD[d] - XmD[d]);
            }
            *curr_elem_sym = *curr_elem;
        }
    }
}


// Makes data zero-mean
void TSNE::zeroMean(double *X, int N, int D) {
    // Compute data mean
    double *mean = (double *) calloc(D, sizeof(double));
    if (mean == NULL) throw std::bad_alloc();

    unsigned long nD = 0;
    for (int n = 0; n < N; n++) {
        for (int d = 0; d < D; d++) {
            mean[d] += X[nD + d];
        }
        nD += D;
    }
    for (int d = 0; d < D; d++) {
        mean[d] /= (double) N;
    }

    // Subtract data mean
    nD = 0;
    for (int n = 0; n < N; n++) {
        for (int d = 0; d < D; d++) {
            X[nD + d] -= mean[d];
        }
        nD += D;
    }
    free(mean);
}


// Generates a Gaussian random number
double TSNE::randn() {
    double x, y, radius;
    do {
        x = 2 * (rand() / ((double) RAND_MAX + 1)) - 1;
        y = 2 * (rand() / ((double) RAND_MAX + 1)) - 1;
        radius = (x * x) + (y * y);
    } while ((radius >= 1.0) || (radius == 0.0));
    radius = sqrt(-2 * log(radius) / radius);
    x *= radius;
    return x;
}


// Function that loads data from a t-SNE file
// Note: this function does a malloc that should be freed elsewhere
bool TSNE::load_data(const char *data_path, double **data, double **Y, int *n,
	int *d, int *no_dims, double *theta, double *perplexity, int *rand_seed,
	int *max_iter, int *stop_lying_iter, int *mom_switch_iter, double* momentum, 
    double* final_momentum, double* learning_rate, int *K, double *sigma,
	int *nbody_algo, int *knn_algo, double *early_exag_coeff,
	int *no_momentum_during_exag, int *n_trees, int *search_k,
	int *start_late_exag_iter, double *late_exag_coeff, int *nterms,
	double *intervals_per_integer, int *min_num_intervals,
	bool *skip_random_init, int *load_affinities,
    int *perplexity_list_length, double **perplexity_list, double * df,
        double *max_step_norm) {

	FILE *h;
	if((h = fopen(data_path, "r+b")) == NULL) {
		printf("Error: could not open data file.\n");
		return false;
	}

	size_t result; // need this to get rid of warnings that otherwise appear

	result = fread(n, sizeof(int), 1, h);     		            // number of datapoints
	result = fread(d, sizeof(int), 1, h);	  		            // original dimensionality
	result = fread(theta, sizeof(double), 1, h);		        // gradient accuracy
	result = fread(perplexity, sizeof(double), 1, h);	        // perplexity

    // if perplexity == 0, then what follows is the number of perplexities 
    // to combine and then the list of these perpexities
    if (*perplexity == 0) {
        result = fread(perplexity_list_length, sizeof(int), 1, h);
        *perplexity_list = (double*) malloc(*perplexity_list_length * sizeof(double));
        if(*perplexity_list == NULL) { printf("Memory allocation failed!\n"); exit(1); }
        result = fread(*perplexity_list, sizeof(double), *perplexity_list_length, h);                      
    } else {
        *perplexity_list_length = 0;
        *perplexity_list = NULL;
    }

	result = fread(no_dims, sizeof(int), 1, h);                 // output dimensionality
	result = fread(max_iter, sizeof(int),1,h);                  // maximum number of iterations
	result = fread(stop_lying_iter, sizeof(int),1,h);           // when to stop early exaggeration
	result = fread(mom_switch_iter, sizeof(int),1,h);           // when to switch the momentum value
	result = fread(momentum, sizeof(double),1,h);               // initial momentum
	result = fread(final_momentum, sizeof(double),1,h);         // final momentum
	result = fread(learning_rate, sizeof(double),1,h);          // learning rate
	result = fread(max_step_norm, sizeof(double),1,h);          // max step norm
	result = fread(K, sizeof(int),1,h);                         // number of neighbours to compute
	result = fread(sigma, sizeof(double),1,h);                  // input kernel width
	result = fread(nbody_algo, sizeof(int),1,h);                // Barnes-Hut or FFT
	result = fread(knn_algo, sizeof(int),1,h);                  // VP-trees or Annoy
	result = fread(early_exag_coeff, sizeof(double),1,h);       // early exaggeration
	result = fread(no_momentum_during_exag, sizeof(int),1,h);   // if to use momentum during early exagg
	result = fread(n_trees, sizeof(int),1,h);                   // number of trees for Annoy
	result = fread(search_k, sizeof(int),1,h);                  // search_k for Annoy
	result = fread(start_late_exag_iter, sizeof(int),1,h);      // when to start late exaggeration
	result = fread(late_exag_coeff, sizeof(double),1,h);        // late exaggeration
	result = fread(nterms, sizeof(int),1,h);                    // FFT parameter
	result = fread(intervals_per_integer, sizeof(double),1,h);  // FFT parameter
	result = fread(min_num_intervals, sizeof(int),1,h);         // FFT parameter

    if((*nbody_algo == 2) && (*no_dims > 2)){
        printf("FFT interpolation scheme supports only 1 or 2 output dimensions, not %d\n", *no_dims);
        exit(1);
    }

	*data = (double*) malloc((unsigned long)*d * (unsigned long) *n * sizeof(double));
	if(*data == NULL) { printf("Memory allocation failed!\n"); exit(1); }
	result = fread(*data, sizeof(double), (unsigned long) *n * (unsigned long) *d, h);          // the data
	if(!feof(h)) {
		result = fread(rand_seed, sizeof(int), 1, h);       // random seed
	}
	if(!feof(h)) {
            result = fread(df, sizeof(double),1,h);  // Number of degrees of freedom of the kernel
        }
	if(!feof(h)) {
		result = fread(load_affinities, sizeof(int), 1, h); // to load or to save affinities
	}

	// allocating space for the t-sne solution
	*Y = (double*) malloc(*n * *no_dims * sizeof(double));
	if(*Y == NULL) { printf("Memory allocation failed!\n"); exit(1); }
	// if the file has not ended, the remaining part is the initialization
	if(!feof(h)){
		result = fread(*Y, sizeof(double), *n * *no_dims, h);
		if(result < *n * *no_dims){
			*skip_random_init = false;
		}else{
			*skip_random_init = true;
		}
	} else{
		*skip_random_init = false;
	}
	fclose(h);
// 	printf("Read the following parameters:\n\t n %d by d %d dataset, theta %lf,\n"
// 			"\t perplexity %lf, no_dims %d, max_iter %d,\n"
// 			"\t stop_lying_iter %d, mom_switch_iter %d,\n"
//             "\t momentum %lf, final_momentum %lf,\n"
//             "\t learning_rate %lf, max_step_norm %lf,\n"
//             "\t K %d, sigma %lf, nbody_algo %d,\n"
// 			"\t knn_algo %d, early_exag_coeff %lf,\n"
// 			"\t no_momentum_during_exag %d, n_trees %d, search_k %d,\n"
// 			"\t start_late_exag_iter %d, late_exag_coeff %lf\n"
// 			"\t nterms %d, interval_per_integer %lf, min_num_intervals %d, t-dist df %lf\n",
// 			*n, *d, *theta, *perplexity,
// 			*no_dims, *max_iter,*stop_lying_iter,
//             *mom_switch_iter, *momentum, *final_momentum, *learning_rate, *max_step_norm,
// 			*K, *sigma, *nbody_algo, *knn_algo, *early_exag_coeff,
// 			*no_momentum_during_exag, *n_trees, *search_k,
// 			*start_late_exag_iter, *late_exag_coeff,
// 			*nterms, *intervals_per_integer, *min_num_intervals, *df);
	printf("Read the following parameters:\n\t n %d by d %d dataset, theta %lf,\n"
			"\t perplexity %lf, no_dims %d, max_iter %d,\n"
			"\t stop_lying_iter %d, nbody_algo %d, knn_algo %d,\n"
			"\t early_exag_coeff %lf, n_trees %d, search_k %d,\n",
// 			"\t start_late_exag_iter %d, late_exag_coeff %lf\n"
// 			"\t nterms %d, interval_per_integer %lf, min_num_intervals %d, t-dist df %lf\n",
			*n, *d, *theta, *perplexity,
			*no_dims, *max_iter,*stop_lying_iter,
			*nbody_algo, *knn_algo, *early_exag_coeff,
			*n_trees, *search_k
// 			*start_late_exag_iter, *late_exag_coeff,
// 			*nterms, *intervals_per_integer, *min_num_intervals, *df
          );

	printf("Read the %i x %i data matrix successfully. X[0,0] = %lf\n", *n, *d, *data[0]);

    if(*perplexity == 0){
        printf("Read the list of perplexities: ");
        for (int m=0; m<*perplexity_list_length; m++){
            printf("%f ", (*perplexity_list)[m]);
        }
        printf("\n");
    }

	if(*skip_random_init){
		printf("Read the initialization successfully.\n");
	}

	return true;
}


// Function that saves map to a t-SNE file
void TSNE::save_data(const char *result_path, double* data, double* costs, int n, int d, int max_iter) {
	// Open file, write first 2 integers and then the data
	FILE *h;
	if((h = fopen(result_path, "w+b")) == NULL) {
		printf("Error: could not open data file.\n");
		return;
	}
	fwrite(&n, sizeof(int), 1, h);
	fwrite(&d, sizeof(int), 1, h);
	fwrite(data, sizeof(double), n * d, h);
	fwrite(&max_iter, sizeof(int), 1, h);
	fwrite(costs, sizeof(double), max_iter, h);
	fclose(h);
	printf("Wrote the %i x %i data matrix successfully.\n", n, d);
}


// int main(int argc, char *argv[]) {
//         const char version_number[] =  "0.1.0";
// 	printf("=============== SNap New v%s ===============\n", version_number);

// 	// Define some variables
// 	int N, D, no_dims, max_iter, stop_lying_iter;
// 	int K, nbody_algo, knn_algo, no_momentum_during_exag;
//         int mom_switch_iter;
//         double momentum, final_momentum, learning_rate, max_step_norm;
// 	int n_trees, search_k, start_late_exag_iter;
// 	double sigma, early_exag_coeff, late_exag_coeff;
// 	double perplexity, theta, *data, *initial_data;
// 	int nterms, min_num_intervals;
// 	double intervals_per_integer;
// 	int rand_seed = 0;
// 	int load_affinities = 0;
// 	const char *data_path, *result_path;
// 	unsigned int nthreads;
// 	TSNE* tsne = new TSNE();

// 	double *Y;
// 	bool skip_random_init;

//     double *perplexity_list;
//     int perplexity_list_length;
//     double df;

// 	data_path = "data.dat";
// 	result_path = "result.dat";
// 	nthreads = 0;
//         if (argc >=2 ) {
//             if ( strcmp(argv[1],version_number)) {
//                 std::cout<<"Wrapper passed wrong version number: "<< argv[1] <<std::endl;
//                 exit(-1);
//             }
//         }else{
//                 std::cout<<"Please pass version number as first argument." <<std::endl;
//                 exit(-1);
            
//         }
// 	if(argc >= 3) {
// 		data_path = argv[2];
// 	}
// 	if(argc >= 4) {
// 		result_path = argv[3];
// 	}
// 	if(argc >= 5) {
// 		nthreads = (unsigned int)strtoul(argv[4], (char **)NULL, 10);
// 	}
//     if (nthreads == 0) {
//         nthreads = std::thread::hardware_concurrency();
//     }
// 	std::cout<<"fast_tsne data_path: "<< data_path <<std::endl;
// 	std::cout<<"fast_tsne result_path: "<< result_path <<std::endl;
// 	std::cout<<"fast_tsne nthreads: "<< nthreads <<std::endl;

// 	// Read the parameters and the dataset
// 	if(tsne->load_data(data_path, &data, &Y, &N, &D, &no_dims, &theta, &perplexity,
// 				&rand_seed, &max_iter, &stop_lying_iter, &mom_switch_iter, &momentum,
//                 &final_momentum, &learning_rate, &K,
// 				&sigma, &nbody_algo, &knn_algo,
// 				&early_exag_coeff, &no_momentum_during_exag,
// 				&n_trees, &search_k, &start_late_exag_iter,
// 				&late_exag_coeff, &nterms, &intervals_per_integer,
// 				&min_num_intervals, &skip_random_init, &load_affinities,
//                 &perplexity_list_length, &perplexity_list, &df, &max_step_norm)) {

// 		bool no_momentum_during_exag_bool = true;
// 		if (no_momentum_during_exag == 0) no_momentum_during_exag_bool = false;

// 		// Now fire up the SNE implementation
// 		double* costs = (double*) calloc(max_iter, sizeof(double));
// 		if(costs == NULL) { printf("Memory allocation failed!\n"); exit(1); }
// 		int error_code = 0;
// 		error_code = tsne->run(data, N, D, Y, no_dims, perplexity, theta, rand_seed, skip_random_init, max_iter, 
// 				stop_lying_iter, mom_switch_iter, momentum, final_momentum, learning_rate, K, sigma, nbody_algo, knn_algo, 
//                 early_exag_coeff, costs, no_momentum_during_exag_bool, start_late_exag_iter, late_exag_coeff, n_trees,search_k, 
// 				nterms, intervals_per_integer, min_num_intervals, nthreads, load_affinities,
//                 perplexity_list_length, perplexity_list, df, max_step_norm);

// 		if (error_code < 0) {
// 			exit(error_code);
// 		}

// 		// Save the results
// 		tsne->save_data(result_path, Y, costs, N, no_dims, max_iter);

// 		// Clean up the memory
// 		free(data); data = NULL;
// 		free(Y); Y = NULL;
// 		free(costs); costs = NULL;
// 	}
// // 	delete(tsne);
    

//     printf("[MAIN] before delete(tsne)\n"); fflush(stdout);
//     delete tsne;

//     printf("[MAIN] end\n"); fflush(stdout);
//     printf("Done.\n\n"); fflush(stdout);
//     std::_Exit(0);

// 	printf("Done.\n\n");
// }


int main(int argc, char *argv[]) {
    const char version_number[] = "0.1.0";
    printf("=============== SNap New v%s ===============\n", version_number);

    int N, D, no_dims, max_iter, stop_lying_iter;
    int K, nbody_algo, knn_algo, no_momentum_during_exag;
    int mom_switch_iter;
    double momentum, final_momentum, learning_rate, max_step_norm;
    int n_trees, search_k, start_late_exag_iter;
    double sigma, early_exag_coeff, late_exag_coeff;
    double perplexity, theta, *data = NULL;
    int nterms, min_num_intervals;
    double intervals_per_integer;
    int rand_seed = 0;
    int load_affinities = 0;
    const char *data_path = "data.dat";
    const char *result_path = "result.dat";
    unsigned int nthreads = 0;
    TSNE* tsne = new TSNE();

    double *Y = NULL;
    bool skip_random_init = false;
    double *perplexity_list = NULL;
    int perplexity_list_length = 0;
    double df = 1.0;

    if (argc >= 2) {
        if (strcmp(argv[1], version_number)) {
            std::cout << "Wrapper passed wrong version number: " << argv[1] << std::endl;
            std::_Exit(-1);
        }
    } else {
        std::cout << "Please pass version number as first argument." << std::endl;
        std::_Exit(-1);
    }

    if (argc >= 3) data_path = argv[2];
    if (argc >= 4) result_path = argv[3];
    if (argc >= 5) nthreads = (unsigned int)strtoul(argv[4], (char**)NULL, 10);
    if (nthreads == 0) nthreads = std::thread::hardware_concurrency();

    std::cout << "fast_tsne data_path: " << data_path << std::endl;
    std::cout << "fast_tsne result_path: " << result_path << std::endl;
    std::cout << "fast_tsne nthreads: " << nthreads << std::endl;

    if (tsne->load_data(data_path, &data, &Y, &N, &D, &no_dims, &theta, &perplexity,
                        &rand_seed, &max_iter, &stop_lying_iter, &mom_switch_iter, &momentum,
                        &final_momentum, &learning_rate, &K,
                        &sigma, &nbody_algo, &knn_algo,
                        &early_exag_coeff, &no_momentum_during_exag,
                        &n_trees, &search_k, &start_late_exag_iter,
                        &late_exag_coeff, &nterms, &intervals_per_integer,
                        &min_num_intervals, &skip_random_init, &load_affinities,
                        &perplexity_list_length, &perplexity_list, &df, &max_step_norm)) {

        const bool no_momentum_during_exag_bool = (no_momentum_during_exag != 0);

        double* costs = (double*)calloc(max_iter, sizeof(double));
        if (costs == NULL) {
            printf("Memory allocation failed!\n");
            std::_Exit(1);
        }

        printf("[MAIN] before tsne->run\n"); fflush(stdout);
        int error_code = tsne->run(
            data, N, D, Y, no_dims, perplexity, theta, rand_seed, skip_random_init, max_iter,
            stop_lying_iter, mom_switch_iter, momentum, final_momentum, learning_rate, K, sigma,
            nbody_algo, knn_algo, early_exag_coeff, costs, no_momentum_during_exag_bool,
            start_late_exag_iter, late_exag_coeff, n_trees, search_k,
            nterms, intervals_per_integer, min_num_intervals, nthreads, load_affinities,
            perplexity_list_length, perplexity_list, df, max_step_norm
        );
        printf("[MAIN] after tsne->run error_code=%d\n", error_code); fflush(stdout);

        if (error_code < 0) {
            free(data);
            free(Y);
            free(costs);
            delete tsne;
            std::_Exit(error_code);
        }

        printf("[MAIN] before save_data\n"); fflush(stdout);
        tsne->save_data(result_path, Y, costs, N, no_dims, max_iter);

        printf("[MAIN] before free(data)\n"); fflush(stdout);
        free(data);

        printf("[MAIN] before free(Y)\n"); fflush(stdout);
        free(Y);

        printf("[MAIN] before free(costs)\n"); fflush(stdout);
        free(costs);
    }

    printf("[MAIN] before delete(tsne)\n"); fflush(stdout);
    delete tsne;

    printf("[MAIN] end\n"); fflush(stdout);
    std::_Exit(0);
}
