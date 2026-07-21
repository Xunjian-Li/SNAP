// // file: deps/graph_api.cpp
// #include "graph_api.h"

// #include <algorithm>
// #include <atomic>
// #include <cmath>
// #include <cfloat>
// #include <cstdint>
// #include <cstdio>
// #include <cstdlib>
// #include <cstring>
// #include <thread>
// #include <utility>
// #include <vector>

// #include <ips4o/ips4o.hpp>
// #include "parallel_for.h"
// #include "hnswlib/hnswlib/hnswlib.h"

// static inline uint64_t edgekey_u64(uint32_t i, uint32_t j) {
//     uint32_t a = (i < j) ? i : j;
//     uint32_t b = (i < j) ? j : i;
//     return (uint64_t(a) << 32) | uint64_t(b);
// }

// static inline void unpack_edgekey_u64(uint64_t k, uint32_t& a, uint32_t& b) {
//     a = uint32_t(k >> 32);
//     b = uint32_t(k & 0xffffffffu);
// }

// static double umap_compute_rho(
//     const std::vector<double>& dists,
//     double local_connectivity
// ) {
//     if (dists.empty()) return 0.0;

//     std::vector<double> pos;
//     pos.reserve(dists.size());
//     for (double d : dists) {
//         if (d > 0.0) pos.push_back(d);
//     }
//     if (pos.empty()) return 0.0;

//     if (local_connectivity <= 1.0) return pos[0];

//     const int index = (int)std::floor(local_connectivity);
//     const double frac = local_connectivity - (double)index;

//     if (index <= 0) return pos[0];
//     if ((size_t)index >= pos.size()) return pos.back();

//     const double lo = pos[(size_t)index - 1];
//     const double hi = pos[(size_t)index];
//     return lo + frac * (hi - lo);
// }

// static double umap_eval_sigma_sum(
//     const std::vector<double>& dists,
//     double rho,
//     double sigma
// ) {
//     const double s = std::max(sigma, 1e-12);
//     double acc = 0.0;
//     for (double d : dists) {
//         const double x = d - rho;
//         acc += (x <= 0.0) ? 1.0 : std::exp(-x / s);
//     }
//     return acc;
// }

// static double umap_smooth_knn_sigma(
//     const std::vector<double>& dists,
//     double rho,
//     int n_neighbors
// ) {
//     if (dists.empty()) return 1.0;

//     const double target = std::log2((double)std::max(2, n_neighbors));
//     double lo = 0.0;
//     double hi = 1.0;

//     while (umap_eval_sigma_sum(dists, rho, hi) < target && hi < 1e6) {
//         hi *= 2.0;
//     }

//     for (int it = 0; it < 64; ++it) {
//         const double mid = 0.5 * (lo + hi);
//         const double val = umap_eval_sigma_sum(dists, rho, mid);
//         if (val < target) lo = mid;
//         else hi = mid;
//     }

//     return std::max(0.5 * (lo + hi), 1e-12);
// }

// static inline double umap_membership_strength(
//     double dist,
//     double rho,
//     double sigma
// ) {
//     if (dist <= rho) return 1.0;
//     return std::exp(-(dist - rho) / std::max(sigma, 1e-12));
// }

// static double distances2similarities(
//     const double* D,
//     double* P,
//     int N,
//     double perplexity,
//     double sigma,
//     bool ifSquared
// ) {
//     double beta;
//     double sum_P;

//     if (perplexity > 0) {
//         double min_beta = -DBL_MAX;
//         double max_beta = DBL_MAX;
//         const double tol = 1e-5;
//         const int max_iter = 200;
//         beta = 1.0;

//         for (int iter = 0; iter < max_iter; ++iter) {
//             sum_P = DBL_MIN;
//             for (int m = 0; m < N; ++m) {
//                 const double d = ifSquared ? D[m] : D[m] * D[m];
//                 const double v = std::exp(-beta * d);
//                 P[m] = v;
//                 sum_P += v;
//             }

//             double H = 0.0;
//             for (int m = 0; m < N; ++m) {
//                 const double d = ifSquared ? D[m] : D[m] * D[m];
//                 H += beta * d * P[m];
//             }
//             H = (H / sum_P) + std::log(sum_P);

//             const double Hdiff = H - std::log(perplexity);
//             if (std::fabs(Hdiff) < tol) break;

//             if (Hdiff > 0.0) {
//                 min_beta = beta;
//                 beta = (max_beta == DBL_MAX || max_beta == -DBL_MAX) ? beta * 2.0 : 0.5 * (beta + max_beta);
//             } else {
//                 max_beta = beta;
//                 beta = (min_beta == -DBL_MAX || min_beta == DBL_MAX) ? beta * 0.5 : 0.5 * (beta + min_beta);
//             }
//         }
//     } else {
//         beta = 1.0 / (2.0 * sigma * sigma);
//         sum_P = DBL_MIN;
//         for (int m = 0; m < N; ++m) {
//             const double d = ifSquared ? D[m] : D[m] * D[m];
//             const double v = std::exp(-beta * d);
//             P[m] = v;
//             sum_P += v;
//         }
//     }

//     const double inv = 1.0 / sum_P;
//     for (int m = 0; m < N; ++m) P[m] *= inv;
//     return beta;
// }

// struct EdgeKV {
//     uint64_t k;
//     double v;
// };

// static void symmetrizeMatrix_fast(
//     unsigned int** _row_P,
//     unsigned int** _col_P,
//     double** _val_P,
//     int N
// ) {
//     unsigned int* row_P = *_row_P;
//     unsigned int* col_P = *_col_P;
//     double* val_P = *_val_P;

//     const int M = (int)row_P[N];
//     if (M <= 0) return;

//     std::vector<EdgeKV> ev((size_t)M);

//     for (int i = 0; i < N; ++i) {
//         for (unsigned int p = row_P[i]; p < row_P[i + 1]; ++p) {
//             ev[p].k = edgekey_u64((uint32_t)i, col_P[p]);
//             ev[p].v = val_P[p];
//         }
//     }

//     ips4o::sort(ev.begin(), ev.end(), [](const EdgeKV& a, const EdgeKV& b) {
//         return a.k < b.k;
//     });

//     std::vector<uint32_t> ei;
//     std::vector<uint32_t> ej;
//     std::vector<double> ew;
//     ei.reserve((size_t)M);
//     ej.reserve((size_t)M);
//     ew.reserve((size_t)M);

//     int t = 0;
//     while (t < M) {
//         const uint64_t k0 = ev[t].k;
//         double s = ev[t].v;
//         int t1 = t + 1;
//         while (t1 < M && ev[t1].k == k0) {
//             s += ev[t1].v;
//             ++t1;
//         }
//         s *= 0.5;

//         uint32_t a, b;
//         unpack_edgekey_u64(k0, a, b);
//         if (a != b) {
//             ei.push_back(a);
//             ej.push_back(b);
//             ew.push_back(s);
//         }
//         t = t1;
//     }

//     const int E = (int)ei.size();
//     std::vector<int> deg((size_t)N, 0);
//     for (int k = 0; k < E; ++k) {
//         deg[ei[k]]++;
//         deg[ej[k]]++;
//     }

//     unsigned int* row2 = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
//     unsigned int* col2 = nullptr;
//     double* val2 = nullptr;
//     if (!row2) std::abort();

//     row2[0] = 0;
//     for (int i = 0; i < N; ++i) row2[i + 1] = row2[i] + (unsigned int)deg[i];

//     const int M2 = (int)row2[N];
//     col2 = (unsigned int*)std::malloc((size_t)M2 * sizeof(unsigned int));
//     val2 = (double*)std::malloc((size_t)M2 * sizeof(double));
//     if (!col2 || !val2) std::abort();

//     std::vector<unsigned int> cur((size_t)N);
//     for (int i = 0; i < N; ++i) cur[i] = row2[i];

//     for (int k = 0; k < E; ++k) {
//         const unsigned int a = ei[k];
//         const unsigned int b = ej[k];
//         const double w = ew[k];

//         unsigned int pa = cur[a]++;
//         col2[pa] = b;
//         val2[pa] = w;

//         unsigned int pb = cur[b]++;
//         col2[pb] = a;
//         val2[pb] = w;
//     }

//     std::free(*_row_P);
//     std::free(*_col_P);
//     std::free(*_val_P);
//     *_row_P = row2;
//     *_col_P = col2;
//     *_val_P = val2;
// }

// static int computeGaussianPerplexity_HNSW(
//     double* X,
//     int N,
//     int D,
//     unsigned int** _row_P,
//     unsigned int** _col_P,
//     double** _val_P,
//     double perplexity,
//     int K,
//     double sigma,
//     unsigned int nthreads,
//     int rand_seed
// ) {
//     if (nthreads == 0) nthreads = std::thread::hardware_concurrency();

//     const int M = 16;
//     const int ef_construction = 200;
//     const int ef_search = std::max(200, K * 3);

//     *_row_P = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
//     *_col_P = (unsigned int*)std::calloc((size_t)N * K, sizeof(unsigned int));
//     *_val_P = (double*)std::calloc((size_t)N * K, sizeof(double));
//     if (!*_row_P || !*_col_P || !*_val_P) return -1;

//     unsigned int* row_P = *_row_P;
//     unsigned int* col_P = *_col_P;
//     double* val_P = *_val_P;

//     row_P[0] = 0;
//     for (int n = 0; n < N; ++n) row_P[n + 1] = row_P[n] + (unsigned int)K;

//     std::vector<float> X_f((size_t)N * D);
//     for (size_t i = 0; i < (size_t)N * D; ++i) X_f[i] = (float)X[i];

//     hnswlib::L2Space space(D);
//     hnswlib::HierarchicalNSW<float> hnsw(
//         &space, (size_t)N, M, ef_construction, (rand_seed > 0) ? (size_t)rand_seed : 100
//     );
//     hnsw.setEf(ef_search);

//     PARALLEL_FOR(nthreads, N, {
//         hnsw.addPoint(X_f.data() + (size_t)loop_i * D, (hnswlib::labeltype)loop_i);
//     });

//     std::atomic<bool> any_error{false};

//     PARALLEL_FOR(nthreads, N, {
//         if (!any_error.load(std::memory_order_relaxed)) {
//             std::vector<double> cur_P((size_t)K);
//             std::vector<double> nn_dist_sq((size_t)K);
//             std::vector<unsigned int> nn_idx((size_t)K);

//             auto result = hnsw.searchKnn(X_f.data() + (size_t)loop_i * D, (size_t)(K + 1));

//             if ((int)result.size() < K + 1) {
//                 any_error.store(true, std::memory_order_relaxed);
//             } else {
//                 int filled = 0;
//                 while (!result.empty() && filled < K) {
//                     auto top = result.top();
//                     result.pop();
//                     const double dsq = (double)top.first;
//                     const unsigned int lbl = (unsigned int)top.second;
//                     if ((int)lbl != loop_i) {
//                         nn_dist_sq[filled] = dsq;
//                         nn_idx[filled] = lbl;
//                         ++filled;
//                     }
//                 }

//                 if (filled < K) {
//                     any_error.store(true, std::memory_order_relaxed);
//                 } else {
//                     distances2similarities(nn_dist_sq.data(), cur_P.data(), K, perplexity, sigma, true);
//                     const unsigned int base = row_P[loop_i];
//                     for (int m = 0; m < K; ++m) {
//                         col_P[base + (unsigned int)m] = nn_idx[m];
//                         val_P[base + (unsigned int)m] = cur_P[m];
//                     }
//                 }
//             }
//         }
//     });

//     return any_error.load(std::memory_order_relaxed) ? -2 : 0;
// }

// static int computeUMAPGraph_HNSW_local(
//     double* X,
//     int N,
//     int D,
//     unsigned int** _row_W,
//     unsigned int** _col_W,
//     double** _val_W,
//     int n_neighbors,
//     unsigned int nthreads,
//     int rand_seed,
//     double local_connectivity,
//     double set_op_mix_ratio
// ) {
//     if (N <= 0 || D <= 0) return -1;
//     if (nthreads == 0) nthreads = std::thread::hardware_concurrency();
//     n_neighbors = std::max(1, std::min(n_neighbors, N - 1));

//     const int M = 16;
//     const int ef_construction = 200;
//     const int ef_search = std::max(200, n_neighbors);

//     std::vector<float> X_f((size_t)N * D);
//     for (size_t i = 0; i < (size_t)N * D; ++i) X_f[i] = (float)X[i];

//     hnswlib::L2Space space(D);
//     hnswlib::HierarchicalNSW<float> hnsw(
//         &space, (size_t)N, M, ef_construction, (rand_seed > 0) ? (size_t)rand_seed : 100
//     );
//     hnsw.setEf(ef_search);

//     PARALLEL_FOR(nthreads, N, {
//         hnsw.addPoint(X_f.data() + (size_t)loop_i * D, (hnswlib::labeltype)loop_i);
//     });

//     unsigned int* row_dir = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
//     unsigned int* col_dir = (unsigned int*)std::malloc((size_t)N * (size_t)n_neighbors * sizeof(unsigned int));
//     double* val_dir = (double*)std::malloc((size_t)N * (size_t)n_neighbors * sizeof(double));
//     if (!row_dir || !col_dir || !val_dir) return -2;

//     row_dir[0] = 0;
//     for (int i = 0; i < N; ++i) row_dir[i + 1] = row_dir[i] + (unsigned int)n_neighbors;

//     std::atomic<bool> any_error{false};

//     PARALLEL_FOR(nthreads, N, {
//         if (!any_error.load(std::memory_order_relaxed)) {
//             std::vector<std::pair<double, unsigned int>> nn;
//             nn.reserve((size_t)n_neighbors + 1);

//             auto result = hnsw.searchKnn(X_f.data() + (size_t)loop_i * D, (size_t)(n_neighbors + 1));

//             while (!result.empty()) {
//                 auto top = result.top();
//                 result.pop();
//                 const int lbl = (int)top.second;
//                 if (lbl != loop_i) {
//                     nn.emplace_back((double)top.first, (unsigned int)lbl);
//                 }
//             }

//             if ((int)nn.size() < n_neighbors) {
//                 any_error.store(true, std::memory_order_relaxed);
//             } else {
//                 if ((int)nn.size() > n_neighbors) nn.resize((size_t)n_neighbors);

//                 std::sort(nn.begin(), nn.end(), [](const auto& a, const auto& b) {
//                     return a.first < b.first;
//                 });

//                 std::vector<double> dists((size_t)n_neighbors);
//                 for (int m = 0; m < n_neighbors; ++m) {
//                     dists[(size_t)m] = std::sqrt(std::max(nn[(size_t)m].first, 0.0));
//                 }

//                 const double rho = umap_compute_rho(dists, local_connectivity);
//                 const double sigma = umap_smooth_knn_sigma(dists, rho, n_neighbors);

//                 const unsigned int base = row_dir[loop_i];
//                 for (int m = 0; m < n_neighbors; ++m) {
//                     col_dir[base + (unsigned int)m] = nn[(size_t)m].second;
//                     val_dir[base + (unsigned int)m] =
//                         umap_membership_strength(dists[(size_t)m], rho, sigma);
//                 }
//             }
//         }
//     });

//     if (any_error.load(std::memory_order_relaxed)) {
//         std::free(row_dir);
//         std::free(col_dir);
//         std::free(val_dir);
//         return -3;
//     }

//     std::vector<uint64_t> keys;
//     std::vector<int> srcs;
//     std::vector<double> vals;
//     keys.reserve((size_t)row_dir[N]);
//     srcs.reserve((size_t)row_dir[N]);
//     vals.reserve((size_t)row_dir[N]);

//     for (int i = 0; i < N; ++i) {
//         for (unsigned int p = row_dir[i]; p < row_dir[i + 1]; ++p) {
//             const int j = (int)col_dir[p];
//             if (i == j) continue;
//             keys.push_back(edgekey_u64((uint32_t)i, (uint32_t)j));
//             srcs.push_back(i);
//             vals.push_back(val_dir[p]);
//         }
//     }

//     std::vector<int> perm(keys.size());
//     for (size_t i = 0; i < perm.size(); ++i) perm[i] = (int)i;

//     ips4o::sort(perm.begin(), perm.end(), [&](int a, int b) {
//         return keys[(size_t)a] < keys[(size_t)b];
//     });

//     std::vector<uint32_t> ei;
//     std::vector<uint32_t> ej;
//     std::vector<double> ew;
//     ei.reserve(keys.size());
//     ej.reserve(keys.size());
//     ew.reserve(keys.size());

//     size_t t = 0;
//     while (t < perm.size()) {
//         const uint64_t k0 = keys[(size_t)perm[t]];
//         uint32_t a, b;
//         unpack_edgekey_u64(k0, a, b);

//         double pab = 0.0;
//         double pba = 0.0;
//         size_t t1 = t;

//         while (t1 < perm.size() && keys[(size_t)perm[t1]] == k0) {
//             const int idx = perm[t1];
//             const int src = srcs[(size_t)idx];
//             const double v = vals[(size_t)idx];
//             if ((uint32_t)src == a) pab = std::max(pab, v);
//             else pba = std::max(pba, v);
//             ++t1;
//         }

//         const double prod = pab * pba;
//         const double sum = pab + pba - prod;
//         const double w = set_op_mix_ratio * sum + (1.0 - set_op_mix_ratio) * prod;

//         if (a != b && w > 0.0) {
//             ei.push_back(a);
//             ej.push_back(b);
//             ew.push_back(w);
//         }

//         t = t1;
//     }

//     std::vector<int> deg((size_t)N, 0);
//     for (size_t k = 0; k < ei.size(); ++k) {
//         deg[ei[k]]++;
//         deg[ej[k]]++;
//     }

//     unsigned int* row = (unsigned int*)std::malloc((size_t)(N + 1) * sizeof(unsigned int));
//     if (!row) return -4;
//     row[0] = 0;
//     for (int i = 0; i < N; ++i) row[i + 1] = row[i] + (unsigned int)deg[(size_t)i];

//     const int Mout = (int)row[N];
//     unsigned int* col = (unsigned int*)std::malloc((size_t)Mout * sizeof(unsigned int));
//     double* val = (double*)std::malloc((size_t)Mout * sizeof(double));
//     if (!col || !val) return -5;

//     std::vector<unsigned int> cur((size_t)N);
//     for (int i = 0; i < N; ++i) cur[(size_t)i] = row[i];

//     for (size_t k = 0; k < ei.size(); ++k) {
//         const unsigned int u = ei[k];
//         const unsigned int v = ej[k];
//         const double w = ew[k];

//         unsigned int pu = cur[(size_t)u]++;
//         col[pu] = v;
//         val[pu] = w;

//         unsigned int pv = cur[(size_t)v]++;
//         col[pv] = u;
//         val[pv] = w;
//     }

//     std::free(row_dir);
//     std::free(col_dir);
//     std::free(val_dir);

//     *_row_W = row;
//     *_col_W = col;
//     *_val_W = val;
//     return 0;
// }

// extern "C" int build_umap_graph_hnsw(
//     const double* X,
//     int N,
//     int D,
//     const UMAPGraphParamsC* params,
//     GraphResultC* out
// ) {
//     if (!X || !params || !out || N <= 0 || D <= 0) return -1;

//     std::memset(out, 0, sizeof(*out));

//     unsigned int* row = nullptr;
//     unsigned int* col = nullptr;
//     double* val = nullptr;

//     int rc = computeUMAPGraph_HNSW_local(
//         const_cast<double*>(X),
//         N,
//         D,
//         &row,
//         &col,
//         &val,
//         params->n_neighbors,
//         params->nthreads,
//         params->rand_seed,
//         params->local_connectivity,
//         params->set_op_mix_ratio
//     );
//     if (rc != 0) return rc;

//     out->n = N;
//     out->nnz = (int)row[N];
//     out->row_ptr = row;
//     out->col_ind = col;
//     out->values = val;
//     return 0;
// }

// extern "C" int build_tsne_graph(
//     const double* X,
//     int N,
//     int D,
//     const TSNEGraphParamsC* params,
//     GraphResultC* out
// ) {
//     if (!X || !params || !out || N <= 0 || D <= 0) return -1;

//     std::memset(out, 0, sizeof(*out));

//     unsigned int* row_P = nullptr;
//     unsigned int* col_P = nullptr;
//     double* val_P = nullptr;

//     int rc = computeGaussianPerplexity_HNSW(
//         const_cast<double*>(X),
//         N,
//         D,
//         &row_P,
//         &col_P,
//         &val_P,
//         params->perplexity,
//         params->K,
//         params->sigma,
//         params->nthreads,
//         params->rand_seed
//     );
//     if (rc != 0) return rc;

//     symmetrizeMatrix_fast(&row_P, &col_P, &val_P, N);

//     double sum_P = 0.0;
//     for (int i = 0; i < (int)row_P[N]; ++i) sum_P += val_P[i];
//     if (sum_P > 0.0) {
//         const double inv = 1.0 / sum_P;
//         for (int i = 0; i < (int)row_P[N]; ++i) val_P[i] *= inv;
//     }

//     out->n = N;
//     out->nnz = (int)row_P[N];
//     out->row_ptr = row_P;
//     out->col_ind = col_P;
//     out->values = val_P;
//     return 0;
// }

// extern "C" void graph_free(GraphResultC* g) {
//     if (!g) return;
//     if (g->row_ptr) std::free(g->row_ptr);
//     if (g->col_ind) std::free(g->col_ind);
//     if (g->values) std::free(g->values);
//     g->n = 0;
//     g->nnz = 0;
//     g->row_ptr = nullptr;
//     g->col_ind = nullptr;
//     g->values = nullptr;
// }

#include "graph_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#include <ips4o/ips4o.hpp>
#include "annoylib.h"
#include "kissrandom.h"
#include "parallel_for.h"
#include "vptree.h"
#include "hnswlib/hnswlib/hnswlib.h"
#include "julia_thread_compat.h"   // ← NEW

static inline uint64_t edgekey_u64(uint32_t i, uint32_t j) {
    uint32_t a = (i < j) ? i : j;
    uint32_t b = (i < j) ? j : i;
    return (uint64_t(a) << 32) | uint64_t(b);
}
static inline void unpack_edgekey_u64(uint64_t k, uint32_t& a, uint32_t& b) {
    a = uint32_t(k >> 32); b = uint32_t(k & 0xffffffffu);
}

static double umap_compute_rho(const std::vector<double>& dists, double local_connectivity) {
    if (dists.empty()) return 0.0;
    std::vector<double> pos; pos.reserve(dists.size());
    for (double d : dists) { if (d > 0.0) pos.push_back(d); }
    if (pos.empty()) return 0.0;
    if (local_connectivity <= 1.0) return pos[0];
    const int index = (int)std::floor(local_connectivity);
    const double frac = local_connectivity - (double)index;
    if (index <= 0) return pos[0];
    if ((size_t)index >= pos.size()) return pos.back();
    return pos[(size_t)index-1] + frac * (pos[(size_t)index] - pos[(size_t)index-1]);
}

static double umap_eval_sigma_sum(const std::vector<double>& dists, double rho, double sigma) {
    const double s = std::max(sigma, 1e-12); double acc = 0.0;
    for (double d : dists) { const double x = d-rho; acc += (x<=0.0) ? 1.0 : std::exp(-x/s); }
    return acc;
}

static double umap_smooth_knn_sigma(const std::vector<double>& dists, double rho, int n_neighbors) {
    if (dists.empty()) return 1.0;
    const double target = std::log2((double)std::max(2, n_neighbors));
    double lo = 0.0, hi = 1.0;
    while (umap_eval_sigma_sum(dists, rho, hi) < target && hi < 1e6) hi *= 2.0;
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5*(lo+hi);
        if (umap_eval_sigma_sum(dists, rho, mid) < target) lo = mid; else hi = mid;
    }
    return std::max(0.5*(lo+hi), 1e-12);
}

static inline double umap_membership_strength(double dist, double rho, double sigma) {
    if (dist <= rho) return 1.0;
    return std::exp(-(dist-rho) / std::max(sigma, 1e-12));
}

static double distances2similarities(const double* D, double* P, int N, double perplexity, double sigma, bool ifSquared) {
    double beta, sum_P;
    if (perplexity > 0) {
        double min_beta = -DBL_MAX, max_beta = DBL_MAX; beta = 1.0;
        for (int iter = 0; iter < 200; ++iter) {
            sum_P = DBL_MIN;
            for (int m = 0; m < N; ++m) { const double d = ifSquared ? D[m] : D[m]*D[m]; P[m] = std::exp(-beta*d); sum_P += P[m]; }
            double H = 0.0;
            for (int m = 0; m < N; ++m) { const double d = ifSquared ? D[m] : D[m]*D[m]; H += beta*d*P[m]; }
            H = (H/sum_P)+std::log(sum_P);
            const double Hdiff = H-std::log(perplexity);
            if (std::fabs(Hdiff) < 1e-5) break;
            if (Hdiff > 0.0) { min_beta=beta; beta = (max_beta==DBL_MAX||max_beta==-DBL_MAX) ? beta*2.0 : 0.5*(beta+max_beta); }
            else { max_beta=beta; beta = (min_beta==-DBL_MAX||min_beta==DBL_MAX) ? beta*0.5 : 0.5*(beta+min_beta); }
        }
    } else {
        beta = 1.0/(2.0*sigma*sigma); sum_P = DBL_MIN;
        for (int m = 0; m < N; ++m) { const double d = ifSquared ? D[m] : D[m]*D[m]; P[m] = std::exp(-beta*d); sum_P += P[m]; }
    }
    const double inv = 1.0/sum_P;
    for (int m = 0; m < N; ++m) P[m] *= inv;
    return beta;
}

struct EdgeKV { uint64_t k; double v; };

static void symmetrizeMatrix_fast(unsigned int** _row_P, unsigned int** _col_P, double** _val_P, int N) {
    unsigned int* row_P=*_row_P; unsigned int* col_P=*_col_P; double* val_P=*_val_P;
    const int M=(int)row_P[N]; if (M<=0) return;
    std::vector<EdgeKV> ev((size_t)M);
    for (int i=0;i<N;++i) for (unsigned int p=row_P[i];p<row_P[i+1];++p) { ev[p].k=edgekey_u64((uint32_t)i,col_P[p]); ev[p].v=val_P[p]; }
    ips4o::sort(ev.begin(), ev.end(), [](const EdgeKV& a, const EdgeKV& b){ return a.k<b.k; });
    std::vector<uint32_t> ei,ej; std::vector<double> ew;
    ei.reserve(M); ej.reserve(M); ew.reserve(M);
    int t=0;
    while (t<M) { const uint64_t k0=ev[t].k; double s=ev[t].v; int t1=t+1; while (t1<M&&ev[t1].k==k0) { s+=ev[t1].v; ++t1; } s*=0.5;
        uint32_t a,b; unpack_edgekey_u64(k0,a,b); if (a!=b) { ei.push_back(a); ej.push_back(b); ew.push_back(s); } t=t1; }
    const int E=(int)ei.size(); std::vector<int> deg((size_t)N,0);
    for (int k=0;k<E;++k) { deg[ei[k]]++; deg[ej[k]]++; }
    unsigned int* row2=(unsigned int*)std::malloc((size_t)(N+1)*sizeof(unsigned int)); if (!row2) std::abort();
    row2[0]=0; for (int i=0;i<N;++i) row2[i+1]=row2[i]+(unsigned int)deg[i];
    const int M2=(int)row2[N];
    unsigned int* col2=(unsigned int*)std::malloc((size_t)M2*sizeof(unsigned int));
    double* val2=(double*)std::malloc((size_t)M2*sizeof(double)); if (!col2||!val2) std::abort();
    std::vector<unsigned int> cur((size_t)N); for (int i=0;i<N;++i) cur[i]=row2[i];
    for (int k=0;k<E;++k) { unsigned int pa=cur[ei[k]]++; col2[pa]=ej[k]; val2[pa]=ew[k]; unsigned int pb=cur[ej[k]]++; col2[pb]=ei[k]; val2[pb]=ew[k]; }
    std::free(*_row_P); std::free(*_col_P); std::free(*_val_P);
    *_row_P=row2; *_col_P=col2; *_val_P=val2;
}

static int computeGaussianPerplexity_Annoy(
    double* X, int N, int D, unsigned int** _row_P, unsigned int** _col_P, double** _val_P,
    double perplexity, int K, double sigma, int n_trees, int search_k, unsigned int nthreads, int rand_seed
) {
    if (nthreads == 0) nthreads = std::thread::hardware_concurrency();
    if (n_trees <= 0) n_trees = 50;
    if (search_k <= 0) search_k = std::max(1, (int)std::llround(3.0 * perplexity * n_trees));

    std::printf("Using ANNOY for knn search, with parameters: n_trees %d and search_k %d\n", n_trees, search_k);

    *_row_P=(unsigned int*)std::malloc((size_t)(N+1)*sizeof(unsigned int));
    *_col_P=(unsigned int*)std::calloc((size_t)N*K, sizeof(unsigned int));
    *_val_P=(double*)std::calloc((size_t)N*K, sizeof(double));
    if (!*_row_P||!*_col_P||!*_val_P) return -1;

    unsigned int* row_P=*_row_P; unsigned int* col_P=*_col_P; double* val_P=*_val_P;
    row_P[0]=0; for (int n=0;n<N;++n) row_P[n+1]=row_P[n]+(unsigned int)K;

    AnnoyIndex<int, double, Euclidean, Kiss32Random> tree(D);
    if (rand_seed > 0) tree.set_seed(rand_seed);

    std::vector<double> item_buf((size_t)N*D);
    for (int i=0;i<N;++i) {
        double* dst = item_buf.data() + (size_t)i*D;
        std::memcpy(dst, X + (size_t)i*D, (size_t)D*sizeof(double));
        tree.add_item(i, dst);
    }
    tree.build(n_trees);

    std::atomic<bool> any_error{false};
    { ScopedSignalBlocker blocker;
      PARALLEL_FOR(nthreads, N, {
        JULIA_THREAD_INIT();
        if (!any_error.load(std::memory_order_relaxed)) {
            std::vector<int> closest;
            std::vector<double> closest_dist;
            std::vector<double> cur_P((size_t)K);
            closest.reserve((size_t)K + 2);
            closest_dist.reserve((size_t)K + 2);

            tree.get_nns_by_item(loop_i, K + 1, search_k, &closest, &closest_dist);
            if ((int)closest.size() < K + 1) {
                any_error.store(true, std::memory_order_relaxed);
            } else {
                distances2similarities(closest_dist.data() + 1, cur_P.data(), K, perplexity, sigma, false);
                const unsigned int base=row_P[loop_i];
                for (int m=0;m<K;++m) {
                    col_P[base+m]=(unsigned int)closest[(size_t)m+1];
                    val_P[base+m]=cur_P[(size_t)m];
                }
            }
        }
      });
    }

    return any_error.load(std::memory_order_relaxed) ? -2 : 0;
}

static int computeGaussianPerplexity_VPTree(
    double* X, int N, int D, unsigned int** _row_P, unsigned int** _col_P, double** _val_P,
    double perplexity, int K, double sigma, unsigned int nthreads
) {
    if (nthreads == 0) nthreads = std::thread::hardware_concurrency();
    std::printf("Using VP trees for nearest neighbor search\n");

    *_row_P=(unsigned int*)std::malloc((size_t)(N+1)*sizeof(unsigned int));
    *_col_P=(unsigned int*)std::calloc((size_t)N*K, sizeof(unsigned int));
    *_val_P=(double*)std::calloc((size_t)N*K, sizeof(double));
    if (!*_row_P||!*_col_P||!*_val_P) return -1;

    unsigned int* row_P=*_row_P; unsigned int* col_P=*_col_P; double* val_P=*_val_P;
    row_P[0]=0; for (int n=0;n<N;++n) row_P[n+1]=row_P[n]+(unsigned int)K;

    std::vector<DataPoint> obj_X((size_t)N, DataPoint(D, -1, X));
    for (int n=0;n<N;++n) obj_X[(size_t)n]=DataPoint(D, n, X + (size_t)n*D);

    VpTree<DataPoint, euclidean_distance> tree;
    tree.create(obj_X);

    std::atomic<bool> any_error{false};
    { ScopedSignalBlocker blocker;
      PARALLEL_FOR(nthreads, N, {
        JULIA_THREAD_INIT();
        if (!any_error.load(std::memory_order_relaxed)) {
            std::vector<DataPoint> indices;
            std::vector<double> distances;
            std::vector<double> cur_P((size_t)K);
            tree.search(obj_X[(size_t)loop_i], K + 1, &indices, &distances);
            if ((int)indices.size() < K + 1 || (int)distances.size() < K + 1) {
                any_error.store(true, std::memory_order_relaxed);
            } else {
                distances2similarities(distances.data() + 1, cur_P.data(), K, perplexity, sigma, false);
                const unsigned int base=row_P[loop_i];
                for (int m=0;m<K;++m) {
                    col_P[base+m]=(unsigned int)indices[(size_t)m+1].index();
                    val_P[base+m]=cur_P[(size_t)m];
                }
            }
        }
      });
    }

    return any_error.load(std::memory_order_relaxed) ? -2 : 0;
}

static int computeGaussianPerplexity_HNSW(
    double* X, int N, int D, unsigned int** _row_P, unsigned int** _col_P, double** _val_P,
    double perplexity, int K, double sigma, unsigned int nthreads, int rand_seed
) {
    if (nthreads == 0) nthreads = std::thread::hardware_concurrency();
    const int M_=16, ef_construction=200, ef_search=std::max(200,K*3);
    *_row_P=(unsigned int*)std::malloc((size_t)(N+1)*sizeof(unsigned int));
    *_col_P=(unsigned int*)std::calloc((size_t)N*K, sizeof(unsigned int));
    *_val_P=(double*)std::calloc((size_t)N*K, sizeof(double));
    if (!*_row_P||!*_col_P||!*_val_P) return -1;
    unsigned int* row_P=*_row_P; unsigned int* col_P=*_col_P; double* val_P=*_val_P;
    row_P[0]=0; for (int n=0;n<N;++n) row_P[n+1]=row_P[n]+(unsigned int)K;
    std::vector<float> X_f((size_t)N*D);
    for (size_t i=0;i<(size_t)N*D;++i) X_f[i]=(float)X[i];
    hnswlib::L2Space space(D);
    hnswlib::HierarchicalNSW<float> hnsw(&space,(size_t)N,M_,ef_construction,(rand_seed>0)?(size_t)rand_seed:100);
    hnsw.setEf(ef_search);

    { ScopedSignalBlocker blocker;
      PARALLEL_FOR(nthreads, N, {
        JULIA_THREAD_INIT();     // ← detach from Julia's exception handlers
        hnsw.addPoint(X_f.data()+(size_t)loop_i*D, (hnswlib::labeltype)loop_i);
      });
    }

    std::atomic<bool> any_error{false};
    { ScopedSignalBlocker blocker;
      PARALLEL_FOR(nthreads, N, {
        JULIA_THREAD_INIT();     // ← detach
        if (!any_error.load(std::memory_order_relaxed)) {
            std::vector<double> cur_P((size_t)K); std::vector<double> nn_dist_sq((size_t)K); std::vector<unsigned int> nn_idx((size_t)K);
            auto result = hnsw.searchKnn(X_f.data()+(size_t)loop_i*D, (size_t)(K+1));
            if ((int)result.size()<K+1) { any_error.store(true,std::memory_order_relaxed); }
            else {
                int filled=0; while (!result.empty()&&filled<K) { auto top=result.top(); result.pop();
                    if ((int)top.second!=loop_i) { nn_dist_sq[filled]=(double)top.first; nn_idx[filled]=(unsigned int)top.second; ++filled; } }
                if (filled<K) { any_error.store(true,std::memory_order_relaxed); }
                else { distances2similarities(nn_dist_sq.data(),cur_P.data(),K,perplexity,sigma,true);
                    const unsigned int base=row_P[loop_i]; for (int m=0;m<K;++m) { col_P[base+m]=nn_idx[m]; val_P[base+m]=cur_P[m]; } }
            }
        }
      });
    }
    return any_error.load(std::memory_order_relaxed) ? -2 : 0;
}

static int computeUMAPGraph_HNSW_local(
    double* X, int N, int D, unsigned int** _row_W, unsigned int** _col_W, double** _val_W,
    int n_neighbors, unsigned int nthreads, int rand_seed, double local_connectivity, double set_op_mix_ratio
) {
    if (N<=0||D<=0) return -1;
    if (nthreads==0) nthreads=std::thread::hardware_concurrency();
    n_neighbors=std::max(1,std::min(n_neighbors,N-1));
    const int M_=16, ef_construction=200, ef_search=std::max(200,n_neighbors);
    std::vector<float> X_f((size_t)N*D);
    for (size_t i=0;i<(size_t)N*D;++i) X_f[i]=(float)X[i];
    hnswlib::L2Space space(D);
    hnswlib::HierarchicalNSW<float> hnsw(&space,(size_t)N,M_,ef_construction,(rand_seed>0)?(size_t)rand_seed:100);
    hnsw.setEf(ef_search);

    { ScopedSignalBlocker blocker;
      PARALLEL_FOR(nthreads, N, {
        JULIA_THREAD_INIT();     // ← detach from Julia
        hnsw.addPoint(X_f.data()+(size_t)loop_i*D, (hnswlib::labeltype)loop_i);
      });
    }

    unsigned int* row_dir=(unsigned int*)std::malloc((size_t)(N+1)*sizeof(unsigned int));
    unsigned int* col_dir=(unsigned int*)std::malloc((size_t)N*(size_t)n_neighbors*sizeof(unsigned int));
    double* val_dir=(double*)std::malloc((size_t)N*(size_t)n_neighbors*sizeof(double));
    if (!row_dir||!col_dir||!val_dir) return -2;
    row_dir[0]=0; for (int i=0;i<N;++i) row_dir[i+1]=row_dir[i]+(unsigned int)n_neighbors;
    std::atomic<bool> any_error{false};

    { ScopedSignalBlocker blocker;
      PARALLEL_FOR(nthreads, N, {
        JULIA_THREAD_INIT();     // ← detach from Julia
        if (!any_error.load(std::memory_order_relaxed)) {
            std::vector<std::pair<double,unsigned int>> nn; nn.reserve((size_t)n_neighbors+1);
            auto result=hnsw.searchKnn(X_f.data()+(size_t)loop_i*D,(size_t)(n_neighbors+1));
            while (!result.empty()) { auto top=result.top(); result.pop(); if ((int)top.second!=loop_i) nn.emplace_back((double)top.first,(unsigned int)top.second); }
            if ((int)nn.size()<n_neighbors) { any_error.store(true,std::memory_order_relaxed); }
            else {
                if ((int)nn.size()>n_neighbors) nn.resize((size_t)n_neighbors);
                std::sort(nn.begin(),nn.end(),[](const auto& a, const auto& b){ return a.first<b.first; });
                std::vector<double> dists((size_t)n_neighbors);
                for (int m=0;m<n_neighbors;++m) dists[m]=std::sqrt(std::max(nn[m].first,0.0));
                const double rho=umap_compute_rho(dists,local_connectivity);
                const double sigma_v=umap_smooth_knn_sigma(dists,rho,n_neighbors);
                const unsigned int base=row_dir[loop_i];
                for (int m=0;m<n_neighbors;++m) { col_dir[base+m]=nn[m].second; val_dir[base+m]=umap_membership_strength(dists[m],rho,sigma_v); }
            }
        }
      });
    }

    if (any_error.load(std::memory_order_relaxed)) { std::free(row_dir); std::free(col_dir); std::free(val_dir); return -3; }

    std::vector<uint64_t> keys; std::vector<int> srcs; std::vector<double> vals;
    keys.reserve((size_t)row_dir[N]); srcs.reserve((size_t)row_dir[N]); vals.reserve((size_t)row_dir[N]);
    for (int i=0;i<N;++i) for (unsigned int p=row_dir[i];p<row_dir[i+1];++p) {
        const int j=(int)col_dir[p]; if (i==j) continue;
        keys.push_back(edgekey_u64((uint32_t)i,(uint32_t)j)); srcs.push_back(i); vals.push_back(val_dir[p]); }
    std::vector<int> perm(keys.size()); for (size_t i=0;i<perm.size();++i) perm[i]=(int)i;
    ips4o::sort(perm.begin(),perm.end(),[&](int a,int b){ return keys[a]<keys[b]; });
    std::vector<uint32_t> ei,ej; std::vector<double> ew;
    ei.reserve(keys.size()); ej.reserve(keys.size()); ew.reserve(keys.size());
    size_t t=0;
    while (t<perm.size()) {
        const uint64_t k0=keys[perm[t]]; uint32_t a,b; unpack_edgekey_u64(k0,a,b);
        double pab=0.0,pba=0.0; size_t t1=t;
        while (t1<perm.size()&&keys[perm[t1]]==k0) { const int idx=perm[t1]; const int src=srcs[idx]; const double v=vals[idx];
            if ((uint32_t)src==a) pab=std::max(pab,v); else pba=std::max(pba,v); ++t1; }
        const double prod=pab*pba, sum=pab+pba-prod, w=set_op_mix_ratio*sum+(1.0-set_op_mix_ratio)*prod;
        if (a!=b&&w>0.0) { ei.push_back(a); ej.push_back(b); ew.push_back(w); } t=t1; }
    std::vector<int> deg((size_t)N,0);
    for (size_t k=0;k<ei.size();++k) { deg[ei[k]]++; deg[ej[k]]++; }
    unsigned int* row=(unsigned int*)std::malloc((size_t)(N+1)*sizeof(unsigned int)); if (!row) return -4;
    row[0]=0; for (int i=0;i<N;++i) row[i+1]=row[i]+(unsigned int)deg[i];
    const int Mout=(int)row[N];
    unsigned int* col=(unsigned int*)std::malloc((size_t)Mout*sizeof(unsigned int));
    double* val=(double*)std::malloc((size_t)Mout*sizeof(double)); if (!col||!val) return -5;
    std::vector<unsigned int> cur((size_t)N); for (int i=0;i<N;++i) cur[i]=row[i];
    for (size_t k=0;k<ei.size();++k) {
        unsigned int pu=cur[ei[k]]++; col[pu]=ej[k]; val[pu]=ew[k];
        unsigned int pv=cur[ej[k]]++; col[pv]=ei[k]; val[pv]=ew[k]; }
    std::free(row_dir); std::free(col_dir); std::free(val_dir);
    *_row_W=row; *_col_W=col; *_val_W=val; return 0;
}

extern "C" int build_umap_graph_hnsw(const double* X, int N, int D, const UMAPGraphParamsC* params, GraphResultC* out) {
    if (!X||!params||!out||N<=0||D<=0) return -1;
    std::memset(out, 0, sizeof(*out));
    unsigned int *row=nullptr, *col=nullptr; double *val=nullptr;
    int rc=computeUMAPGraph_HNSW_local(const_cast<double*>(X),N,D,&row,&col,&val,
        params->n_neighbors,params->nthreads,params->rand_seed,params->local_connectivity,params->set_op_mix_ratio);
    if (rc!=0) return rc;
    out->n=N; out->nnz=(int)row[N]; out->row_ptr=row; out->col_ind=col; out->values=val; return 0;
}

extern "C" int build_tsne_graph(const double* X, int N, int D, const TSNEGraphParamsC* params, GraphResultC* out) {
    if (!X||!params||!out||N<=0||D<=0) return -1;
    std::memset(out, 0, sizeof(*out));
    unsigned int *row_P=nullptr, *col_P=nullptr; double *val_P=nullptr;

    const int knn_algo = params->knn_algo;
    int rc = 0;
    if (knn_algo == 1) {
        rc=computeGaussianPerplexity_Annoy(const_cast<double*>(X),N,D,&row_P,&col_P,&val_P,
            params->perplexity,params->K,params->sigma,params->n_trees,params->search_k,params->nthreads,params->rand_seed);
    } else if (knn_algo == 0 || knn_algo == 2) {
        rc=computeGaussianPerplexity_HNSW(const_cast<double*>(X),N,D,&row_P,&col_P,&val_P,
            params->perplexity,params->K,params->sigma,params->nthreads,params->rand_seed);
    } else if (knn_algo == 3) {
        rc=computeGaussianPerplexity_VPTree(const_cast<double*>(X),N,D,&row_P,&col_P,&val_P,
            params->perplexity,params->K,params->sigma,params->nthreads);
    } else {
        std::fprintf(stderr, "Invalid knn_algo param: %d\n", knn_algo);
        return -10;
    }

    if (rc!=0) return rc;
    symmetrizeMatrix_fast(&row_P,&col_P,&val_P,N);
    double sum_P=0.0; for (int i=0;i<(int)row_P[N];++i) sum_P+=val_P[i];
    if (sum_P>0.0) { const double inv=1.0/sum_P; for (int i=0;i<(int)row_P[N];++i) val_P[i]*=inv; }
    out->n=N; out->nnz=(int)row_P[N]; out->row_ptr=row_P; out->col_ind=col_P; out->values=val_P; return 0;
}

extern "C" void graph_free(GraphResultC* g) {
    if (!g) return;
    if (g->row_ptr) std::free(g->row_ptr); if (g->col_ind) std::free(g->col_ind); if (g->values) std::free(g->values);
    g->n=0; g->nnz=0; g->row_ptr=nullptr; g->col_ind=nullptr; g->values=nullptr;
}
