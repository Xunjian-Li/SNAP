// src/sparse_newton.cpp  —  Sparse Newton t-SNE solver
//
// Key optimization: edge graph structure (i,j pairs + HessCSR sparsity pattern)
// is built ONCE on the first iteration.  Subsequent iterations only update
// weights (dx0, dx1, w, a11/a12/a22) in parallel — no allocations, no serial
// CSR rebuilds.
//


#include "sparse_newton.h"
#include "repfft_api.h"
#include "repbh_api.h"
#include "parallel_for.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <cstdint>
#include <unordered_map>
#include <memory>

// ---------------------------------------------------------------------------
// Per-step timing
// ---------------------------------------------------------------------------
struct StepStats {
    double sum_ms = 0.0, max_ms = 0.0;
    long long cnt = 0;
    void add(double ms) { sum_ms += ms; if (ms > max_ms) max_ms = ms; cnt++; }
    double avg() const { return cnt ? sum_ms / (double)cnt : 0.0; }
};

struct ScopedTimer {
    StepStats& st;
    std::chrono::steady_clock::time_point t0;
    explicit ScopedTimer(StepStats& s) : st(s), t0(std::chrono::steady_clock::now()) {}
    ~ScopedTimer() {
        double ms = std::chrono::duration_cast<
            std::chrono::duration<double, std::milli>>(
            std::chrono::steady_clock::now() - t0).count();
        st.add(ms);
    }
};


// ---------------------------------------------------------------------------
// OpenMP primitives
// ---------------------------------------------------------------------------
#if defined(_OPENMP)
#include <omp.h>
static double par_dot(const double* a, const double* b, int n, int nt) {
    double s = 0.0;
#pragma omp parallel for reduction(+:s) num_threads(nt)
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
#else
static double par_dot(const double* a, const double* b, int n, int) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
static double par_norm(const double* a, int n, int) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * a[i];
    return std::sqrt(std::max(s, 1e-300));
}
static void par_axpy(int n, double alpha, const double* x, double* y, int) {
    for (int i = 0; i < n; i++) y[i] += alpha * x[i];
}
#endif

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
static void zeroMean(double* Y, int N, int D, int nt) {
    std::vector<double> mu((size_t)D, 0.0);
    for (int i = 0; i < N; i++) {
        for (int d = 0; d < D; d++) mu[d] += Y[i * D + d];
    }
    for (int d = 0; d < D; d++) mu[d] /= N;
    PARALLEL_FOR(nt, N, {
        int i = loop_i;
        for (int d = 0; d < D; d++) Y[i * D + d] -= mu[d];
    });
}

static void project_out_translation(double* v, int N, int nt) {
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < N; i++) {
        mx += v[2 * i];
        my += v[2 * i + 1];
    }
    mx /= N;
    my /= N;
    PARALLEL_FOR(nt, N, {
        int i = loop_i;
        v[2 * i] -= mx;
        v[2 * i + 1] -= my;
    });
}

static double quantile_inplace(std::vector<double>& x, double p) {
    const int n = (int)x.size();
    if (n <= 0) return 0.0;
    if (p <= 0.0) return *std::min_element(x.begin(), x.end());
    if (p >= 1.0) return *std::max_element(x.begin(), x.end());

    const double h = 1.0 + (double)(n - 1) * p;
    const int j = (int)std::floor(h);
    const double g = h - (double)j;

    const int j0 = j - 1;
    const int j1 = j0 + 1;

    std::nth_element(x.begin(), x.begin() + j0, x.end());
    const double xj = x[j0];

    std::nth_element(x.begin(), x.begin() + j1, x.end());
    const double xj1v = x[j1];

    return (1.0 - g) * xj + g * xj1v;
}

static void clip_delta(double* delta, int N, double q, double mult, int nt) {
    if (!(q > 0.0 && q < 1.0)) return;

    std::vector<double> norms((size_t)N);
    PARALLEL_FOR(nt, N, {
        int i = loop_i;
        double dx = delta[2 * i];
        double dy = delta[2 * i + 1];
        norms[i] = std::sqrt(dx * dx + dy * dy);
    });

    const double c = quantile_inplace(norms, q);
    const double cc = mult * std::max(c, 1e-12);

    PARALLEL_FOR(nt, N, {
        int i = loop_i;
        double dx = delta[2 * i];
        double dy = delta[2 * i + 1];
        double r = std::sqrt(dx * dx + dy * dy);
        if (r > cc) {
            double sc = cc / (r + 1e-12);
            delta[2 * i] *= sc;
            delta[2 * i + 1] *= sc;
        }
    });
}

struct RepFftCache2D {
    repfft_handle h;
    int n;

    RepFftCache2D(int N, int nterms, double ipi, int minM, unsigned int nt)
        : n(N) {
        repfft_kernel_params_t kp;
        kp.kind = REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;
        kp.a = 1.0;
        kp.b = 1.0;
        kp.eps2 = 1e-12;
        h = repfft_create_ex(nterms, ipi, minM, nt, kp);
    }

    ~RepFftCache2D() {
        if (h) repfft_free(h);
    }

    RepFftCache2D(const RepFftCache2D&) = delete;
    RepFftCache2D& operator=(const RepFftCache2D&) = delete;
};

struct RepBhCache2D {
    repbh_handle h;
    int n;

    RepBhCache2D(int N, unsigned int nt, double theta)
        : n(N) {
        repbh_kernel_params_t kp{};
        kp.kind  = REPBH_KERNEL_TSNE;
        kp.theta = theta;
        h = repbh_create(N, nt, kp);
    }

    ~RepBhCache2D() {
        if (h) repbh_free(h);
    }

    RepBhCache2D(const RepBhCache2D&) = delete;
    RepBhCache2D& operator=(const RepBhCache2D&) = delete;
};

static int fft_rep_tsne(
    RepFftCache2D& rep,
    const double* Y,
    int N,
    double* G,
    double* Z,
    bool compute_Z
) {
    (void)N;
    return repfft_repulsive_full(rep.h, Y, rep.n, G, Z, compute_Z ? 1 : 0);
}

static int bh_rep_tsne(
    RepBhCache2D& rep,
    const double* Y,
    int N,
    double* G,
    double* Z
) {
    (void)N;
    return repbh_repulsive_full_tsne(rep.h, Y, rep.n, G, Z);
}

// ---------------------------------------------------------------------------
// AoS edge block: pack a11, a12, a22 together for cache locality
// ---------------------------------------------------------------------------
struct EdgeBlock {
    double a11, a12, a22;
};

// ----------------------------------------------------------------------------
// PersistentGraph: undirected (upper-tri P only) + symmetric adjacency
// ----------------------------------------------------------------------------
struct PersistentGraph {
    int ne = 0;
    int N = 0;

    std::vector<int> ei, ej;
    std::vector<double> pval;

    std::vector<int> hrow_ptr;
    std::vector<int> hcol;
    std::vector<int> hedge_idx;

    std::vector<EdgeBlock> ablock;   // AoS: replaces separate a11, a12, a22
    std::vector<double> d11, d12, d22;
    std::vector<double> cdir;

    bool built = false;
};

static inline uint64_t edgekey_u64(uint32_t i, uint32_t j) {
    const uint32_t a = (i < j) ? i : j;
    const uint32_t b = (i < j) ? j : i;
    return (uint64_t(a) << 32) | uint64_t(b);
}

static inline void unpack_edgekey_u64(uint64_t k, uint32_t& i, uint32_t& j) {
    i = uint32_t(k >> 32);
    j = uint32_t(k & 0xffffffffu);
}

static void build_topkcg_edges_from_csr(
    const unsigned int* row_P,
    const unsigned int* col_P,
    const double* val_P,
    int N,
    int Kcg,
    std::vector<int>& ei,
    std::vector<int>& ej,
    std::vector<double>& pv,
    int nt
) {
    ei.clear();
    ej.clear();
    pv.clear();
    if (N <= 0 || Kcg <= 0) return;

    const int nthreads = std::max(1, nt);
    std::vector<int> counts((size_t)nthreads, 0);

#if defined(_OPENMP)
#pragma omp parallel num_threads(nthreads)
#endif
    {
#if defined(_OPENMP)
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int local = 0;

        const int i0 = (int)((int64_t)tid * N / nthreads);
        const int i1 = (int)((int64_t)(tid + 1) * N / nthreads);

        std::vector<uint32_t> bestj((size_t)Kcg);
        std::vector<double> bestv((size_t)Kcg);

        for (int i = i0; i < i1; i++) {
            const unsigned int a = row_P[i];
            const unsigned int b = row_P[i + 1];
            const int deg = (int)(b - a);
            if (deg <= 0) continue;

            const int kk = std::min(Kcg, deg);

            for (int u = 0; u < kk; u++) {
                bestj[u] = 0xffffffffu;
                bestv[u] = -INFINITY;
            }

            int minpos = 0;
            double minval = -INFINITY;

            auto recompute_minpos = [&]() {
                int mp = -1;
                double mv = INFINITY;
                for (int u = 0; u < kk; u++) {
                    if (bestj[u] == 0xffffffffu) {
                        mp = u;
                        mv = -INFINITY;
                        break;
                    }
                    if (bestv[u] < mv) {
                        mv = bestv[u];
                        mp = u;
                    }
                }
                minpos = (mp < 0 ? 0 : mp);
                minval = (mv == INFINITY ? -INFINITY : mv);
            };
            recompute_minpos();

            for (unsigned int p = a; p < b; p++) {
                const uint32_t j = (uint32_t)col_P[p];
                if ((int)j == i) continue;

                const double v = val_P[p];
                if (bestj[minpos] == 0xffffffffu) {
                    bestj[minpos] = j;
                    bestv[minpos] = v;
                    recompute_minpos();
                } else if (v > minval) {
                    bestj[minpos] = j;
                    bestv[minpos] = v;
                    recompute_minpos();
                }
            }

            for (int u = 0; u < kk; u++) {
                if (bestj[u] != 0xffffffffu) local++;
            }
        }

        counts[(size_t)tid] = local;
    }

    std::vector<int> offsets((size_t)nthreads + 1, 0);
    for (int t = 0; t < nthreads; t++) offsets[(size_t)t + 1] = offsets[(size_t)t] + counts[(size_t)t];
    const int total = offsets[(size_t)nthreads];
    if (total <= 0) return;

    std::vector<uint64_t> keys((size_t)total);
    std::vector<double> vals((size_t)total);

#if defined(_OPENMP)
#pragma omp parallel num_threads(nthreads)
#endif
    {
#if defined(_OPENMP)
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int writep = offsets[(size_t)tid];
        const int i0 = (int)((int64_t)tid * N / nthreads);
        const int i1 = (int)((int64_t)(tid + 1) * N / nthreads);

        std::vector<uint32_t> bestj((size_t)Kcg);
        std::vector<double> bestv((size_t)Kcg);

        for (int i = i0; i < i1; i++) {
            const unsigned int a = row_P[i];
            const unsigned int b = row_P[i + 1];
            const int deg = (int)(b - a);
            if (deg <= 0) continue;

            const int kk = std::min(Kcg, deg);

            for (int u = 0; u < kk; u++) {
                bestj[u] = 0xffffffffu;
                bestv[u] = -INFINITY;
            }

            int minpos = 0;
            double minval = -INFINITY;

            auto recompute_minpos = [&]() {
                int mp = -1;
                double mv = INFINITY;
                for (int u = 0; u < kk; u++) {
                    if (bestj[u] == 0xffffffffu) {
                        mp = u;
                        mv = -INFINITY;
                        break;
                    }
                    if (bestv[u] < mv) {
                        mv = bestv[u];
                        mp = u;
                    }
                }
                minpos = (mp < 0 ? 0 : mp);
                minval = (mv == INFINITY ? -INFINITY : mv);
            };
            recompute_minpos();

            for (unsigned int p = a; p < b; p++) {
                const uint32_t j = (uint32_t)col_P[p];
                if ((int)j == i) continue;

                const double v = val_P[p];
                if (bestj[minpos] == 0xffffffffu) {
                    bestj[minpos] = j;
                    bestv[minpos] = v;
                    recompute_minpos();
                } else if (v > minval) {
                    bestj[minpos] = j;
                    bestv[minpos] = v;
                    recompute_minpos();
                }
            }

            for (int u = 0; u < kk; u++) {
                const uint32_t j = bestj[u];
                if (j == 0xffffffffu) continue;
                keys[(size_t)writep] = edgekey_u64((uint32_t)i, j);
                vals[(size_t)writep] = bestv[u];
                writep++;
            }
        }
    }

    std::vector<int> perm((size_t)total);
    for (int t = 0; t < total; t++) perm[(size_t)t] = t;
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return keys[(size_t)a] < keys[(size_t)b]; });

    int nunique = 1;
    for (int t = 1; t < total; t++) {
        if (keys[(size_t)perm[(size_t)t]] != keys[(size_t)perm[(size_t)(t - 1)]]) nunique++;
    }

    ei.resize((size_t)nunique);
    ej.resize((size_t)nunique);
    pv.resize((size_t)nunique);

    uint64_t key0 = keys[(size_t)perm[0]];
    double sumv = vals[(size_t)perm[0]];
    int out = 0;

    for (int t = 1; t < total; t++) {
        const uint64_t kt = keys[(size_t)perm[(size_t)t]];
        const double vt = vals[(size_t)perm[(size_t)t]];
        if (kt == key0) {
            sumv += vt;
        } else {
            uint32_t a, b;
            unpack_edgekey_u64(key0, a, b);
            ei[(size_t)out] = (int)a;
            ej[(size_t)out] = (int)b;
            pv[(size_t)out] = 0.5 * sumv;
            out++;
            key0 = kt;
            sumv = vt;
        }
    }

    {
        uint32_t a, b;
        unpack_edgekey_u64(key0, a, b);
        ei[(size_t)out] = (int)a;
        ej[(size_t)out] = (int)b;
        pv[(size_t)out] = 0.5 * sumv;
    }
}

static void pg_build_structure_from_edges(
    PersistentGraph& G,
    int N,
    const std::vector<int>& ei_in,
    const std::vector<int>& ej_in,
    const std::vector<double>& pv_in
) {
    G.N = N;
    G.ei = ei_in;
    G.ej = ej_in;
    G.pval = pv_in;
    G.ne = (int)G.ei.size();

    G.hrow_ptr.assign((size_t)(N + 1), 0);
    for (int k = 0; k < G.ne; k++) {
        const int i = G.ei[k];
        const int j = G.ej[k];
        G.hrow_ptr[(size_t)i + 1]++;
        G.hrow_ptr[(size_t)j + 1]++;
    }
    for (int i = 0; i < N; i++) G.hrow_ptr[(size_t)i + 1] += G.hrow_ptr[(size_t)i];

    const int nnz2 = G.hrow_ptr[(size_t)N];
    G.hcol.resize((size_t)nnz2);
    G.hedge_idx.resize((size_t)nnz2);
    G.ablock.resize((size_t)nnz2);
    G.d11.resize((size_t)N);
    G.d12.resize((size_t)N);
    G.d22.resize((size_t)N);
    G.cdir.resize((size_t)nnz2);

    std::vector<int> pos(G.hrow_ptr.begin(), G.hrow_ptr.end() - 1);
    for (int k = 0; k < G.ne; k++) {
        const int i = G.ei[k];
        const int j = G.ej[k];

        const int pi = pos[(size_t)i]++;
        G.hcol[(size_t)pi] = j;
        G.hedge_idx[(size_t)pi] = k;

        const int pj = pos[(size_t)j]++;
        G.hcol[(size_t)pj] = i;
        G.hedge_idx[(size_t)pj] = k;
    }

    G.built = true;
}

static void pg_build_structure(
    PersistentGraph& G,
    unsigned int* row_P,
    unsigned int* col_P,
    double* val_P,
    int N
) {
    G.N = N;
    G.ei.clear();
    G.ej.clear();
    G.pval.clear();

    for (int i = 0; i < N; i++) {
        for (unsigned int p = row_P[i]; p < row_P[i + 1]; p++) {
            const int j = (int)col_P[p];
            if (j <= i) continue;
            G.ei.push_back(i);
            G.ej.push_back(j);
            G.pval.push_back(val_P[p]);
        }
    }

    G.ne = (int)G.ei.size();

    G.hrow_ptr.assign((size_t)(N + 1), 0);
    for (int k = 0; k < G.ne; k++) {
        G.hrow_ptr[G.ei[k] + 1]++;
        G.hrow_ptr[G.ej[k] + 1]++;
    }
    for (int i = 0; i < N; i++) G.hrow_ptr[i + 1] += G.hrow_ptr[i];

    const int nnz2 = G.hrow_ptr[N];
    G.hcol.resize((size_t)nnz2);
    G.hedge_idx.resize((size_t)nnz2);
    G.ablock.resize((size_t)nnz2);
    G.d11.resize((size_t)N);
    G.d12.resize((size_t)N);
    G.d22.resize((size_t)N);
    G.cdir.resize((size_t)nnz2);

    std::vector<int> pos(G.hrow_ptr.begin(), G.hrow_ptr.end() - 1);
    for (int k = 0; k < G.ne; k++) {
        const int i = G.ei[k];
        const int j = G.ej[k];

        const int pi = pos[i]++;
        G.hcol[pi] = j;
        G.hedge_idx[pi] = k;

        const int pj = pos[j]++;
        G.hcol[pj] = i;
        G.hedge_idx[pj] = k;
    }

    G.built = true;
}

static void pg_update_weights_cg_rowwise(
    PersistentGraph& G,
    const double* Y,
    double Z,
    double mu,
    double invs,
    int nt
) {
    const double invZ = 1.0 / std::max(Z, 1e-300);

    PARALLEL_FOR(nt, G.N, {
        const int i = loop_i;

        double di11 = mu;
        double di12 = 0.0;
        double di22 = mu;

        const double yi0 = Y[2 * i];
        const double yi1 = Y[2 * i + 1];

        for (int p = G.hrow_ptr[i]; p < G.hrow_ptr[i + 1]; p++) {
            const int j = G.hcol[p];
            const int k = G.hedge_idx[p];

            const double d0 = yi0 - Y[2 * j];
            const double d1 = yi1 - Y[2 * j + 1];
            const double d2 = d0 * d0 + d1 * d1;

            const double w = 1.0 / (1.0 + d2 * invs);
            const double a_out = (8.0 * w * w) * (w * invZ);
            const double a_I = 4.0 * w * G.pval[k];

            const double a11 = a_out * d0 * d0 + a_I;
            const double a12 = a_out * d0 * d1;
            const double a22 = a_out * d1 * d1 + a_I;

            G.ablock[p] = {a11, a12, a22};

            di11 += a11;
            di12 += a12;
            di22 += a22;
        }

        G.d11[i] = di11;
        G.d12[i] = di12;
        G.d22[i] = di22;
    });
}

struct BJPrec {
    std::vector<double> i11, i12, i22;
};

static void build_prec_pg(const PersistentGraph& G, double, BJPrec& P, int nt) {
    const int N = G.N;
    P.i11.resize((size_t)N);
    P.i12.resize((size_t)N);
    P.i22.resize((size_t)N);

    const double eps = 1e-300;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(nt)
#endif
    for (int i = 0; i < N; i++) {
        const double a11 = G.d11[i];
        const double a12 = G.d12[i];
        const double a22 = G.d22[i];

        double det = a11 * a22 - a12 * a12;
        if (!(std::isfinite(det)) || std::abs(det) < eps) {
            const double mu_inv = 1.0 / std::max(a11, eps);
            P.i11[i] = mu_inv;
            P.i12[i] = 0.0;
            P.i22[i] = mu_inv;
        } else {
            const double invdet = 1.0 / det;
            P.i11[i] = a22 * invdet;
            P.i12[i] = -a12 * invdet;
            P.i22[i] = a11 * invdet;
        }
    }
}

static void attractive_grad_rowwise(
    const double* Y,
    int N,
    double* grad_att,
    PersistentGraph& G,
    double invs,
    int nt
) {
    std::fill(grad_att, grad_att + (size_t)2 * N, 0.0);

    PARALLEL_FOR(nt, N, {
        const int i = loop_i;
        const double yi0 = Y[2 * i];
        const double yi1 = Y[2 * i + 1];

        double gi0 = 0.0;
        double gi1 = 0.0;

        for (int p = G.hrow_ptr[i]; p < G.hrow_ptr[i + 1]; p++) {
            const int j = G.hcol[p];
            const int k = G.hedge_idx[p];

            const double dx0 = yi0 - Y[2 * j];
            const double dx1 = yi1 - Y[2 * j + 1];
            const double d2 = dx0 * dx0 + dx1 * dx1;

            const double w = 1.0 / (1.0 + d2 * invs);
            const double c = 4.0 * G.pval[k] * w;

            G.cdir[p] = c;
            gi0 += c * dx0;
            gi1 += c * dx1;
        }

        grad_att[2 * i] = gi0;
        grad_att[2 * i + 1] = gi1;
    });
}

static double q_att_from_cdir_rowwise(
    const PersistentGraph& G,
    const double* delta,
    int nt
) {
    double acc = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(nt) schedule(static) reduction(+:acc)
#endif
    for (int i = 0; i < G.N; i++) {
        const double di0 = delta[2 * i];
        const double di1 = delta[2 * i + 1];

        for (int p = G.hrow_ptr[i]; p < G.hrow_ptr[i + 1]; p++) {
            const int j = G.hcol[p];
            const double dd0 = di0 - delta[2 * j];
            const double dd1 = di1 - delta[2 * j + 1];
            acc += 0.5 * G.cdir[p] * (dd0 * dd0 + dd1 * dd1);
        }
    }

    return acc;
}

static void matvec_H_pg(const PersistentGraph& G, double mu, const double* x, double* y, int nt) {
    PARALLEL_FOR(nt, G.N, {
        int i = loop_i;
        double vi0 = mu * x[2 * i];
        double vi1 = mu * x[2 * i + 1];

        for (int p = G.hrow_ptr[i]; p < G.hrow_ptr[i + 1]; p++) {
            const int j = G.hcol[p];
            const double d0 = x[2 * i] - x[2 * j];
            const double d1 = x[2 * i + 1] - x[2 * j + 1];
            const auto& blk = G.ablock[p];
            vi0 += blk.a11 * d0 + blk.a12 * d1;
            vi1 += blk.a12 * d0 + blk.a22 * d1;
        }

        y[2 * i] = vi0;
        y[2 * i + 1] = vi1;
    });
}

static void apply_prec(const BJPrec& P, const double* r, double* z, int N, int nt) {
    PARALLEL_FOR(nt, N, {
        int i = loop_i;
        z[2 * i]     = P.i11[i] * r[2 * i] + P.i12[i] * r[2 * i + 1];
        z[2 * i + 1] = P.i12[i] * r[2 * i] + P.i22[i] * r[2 * i + 1];
    });
}

struct PCGWorkspace {
    std::vector<double> r, z, pv, Ap;
    void init(int N) {
        const int n2 = 2 * N;
        r.assign((size_t)n2, 0.0);
        z.assign((size_t)n2, 0.0);
        pv.assign((size_t)n2, 0.0);
        Ap.assign((size_t)n2, 0.0);
    }
};

static int pcg_solve(
    const PersistentGraph& G,
    double mu,
    const BJPrec& P,
    int N,
    const double* b,
    double* x,
    double reltol,
    int maxit,
    bool iz,
    int nt,
    PCGWorkspace& ws
) {
    const int n2 = 2 * N;
    double* r  = ws.r.data();
    double* z  = ws.z.data();
    double* pv = ws.pv.data();
    double* Ap = ws.Ap.data();

    if (iz) {
        std::fill(x, x + n2, 0.0);
        std::copy(b, b + n2, r);
    } else {
        matvec_H_pg(G, mu, x, Ap, nt);
        for (int i = 0; i < n2; i++) r[i] = b[i] - Ap[i];
    }

    apply_prec(P, r, z, N, 1);
    std::copy(z, z + n2, pv);

    double bnorm2 = 0.0;
    for (int i = 0; i < n2; i++) bnorm2 += b[i] * b[i];
    const double tol = reltol * std::sqrt(std::max(bnorm2, 1e-300));

    double rz = 0.0;
    for (int i = 0; i < n2; i++) rz += r[i] * z[i];

    for (int it = 0; it < maxit; it++) {
        double mx = 0.0, my = 0.0;
        for (int i = 0; i < N; i++) {
            mx += pv[2 * i];
            my += pv[2 * i + 1];
        }
        mx /= N;
        my /= N;
        for (int i = 0; i < N; i++) {
            pv[2 * i] -= mx;
            pv[2 * i + 1] -= my;
        }

        matvec_H_pg(G, mu, pv, Ap, nt);

        mx = 0.0;
        my = 0.0;
        for (int i = 0; i < N; i++) {
            mx += Ap[2 * i];
            my += Ap[2 * i + 1];
        }
        mx /= N;
        my /= N;
        for (int i = 0; i < N; i++) {
            Ap[2 * i] -= mx;
            Ap[2 * i + 1] -= my;
        }

        double pAp = 0.0;
        for (int i = 0; i < n2; i++) pAp += pv[i] * Ap[i];
        if (!(pAp > 0.0) || !std::isfinite(pAp)) break;

        const double alpha = rz / pAp;
        double nr2 = 0.0;
        for (int i = 0; i < n2; i++) {
            x[i] += alpha * pv[i];
            r[i] -= alpha * Ap[i];
            nr2 += r[i] * r[i];
        }
        if (std::sqrt(nr2) <= tol) return 0;

        apply_prec(P, r, z, N, 1);

        double rz_new = 0.0;
        for (int i = 0; i < n2; i++) rz_new += r[i] * z[i];
        const double beta = rz_new / std::max(rz, 1e-300);
        rz = rz_new;

        for (int i = 0; i < n2; i++) pv[i] = z[i] + beta * pv[i];
    }

    return 0;
}

static double adaptive_eps(const double* Y, const double* d, int N, double eps_fd, double frac_box) {
    double mn = 1e300, mx = -1e300;
    for (int i = 0; i < N; i++) {
        mn = std::min(mn, std::min(Y[2 * i], Y[2 * i + 1]));
        mx = std::max(mx, std::max(Y[2 * i], Y[2 * i + 1]));
    }
    double bbox = mx - mn;
    double maxd = 0.0;
    for (int i = 0; i < 2 * N; i++) maxd = std::max(maxd, std::abs(d[i]));
    if (maxd < 1e-300 || bbox < 1e-300) return eps_fd;
    return std::min(eps_fd, frac_box * bbox / maxd);
}

static double repulsive_exact(const double* Y, int N, double* G, int nt) {
    const int n2 = 2 * N;
    std::fill(G, G + n2, 0.0);

    nt = std::max(1, nt);

    std::vector<double> Z_tls((size_t)nt, 0.0);
    std::vector<std::vector<double>> G_tls((size_t)nt, std::vector<double>((size_t)n2, 0.0));

#if defined(_OPENMP)
#pragma omp parallel num_threads(nt)
#endif
    {
#if defined(_OPENMP)
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double* Gloc = G_tls[(size_t)tid].data();
        double Zloc = 0.0;

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int j = 1; j < N; j++) {
            const double yj0 = Y[2 * j];
            const double yj1 = Y[2 * j + 1];

            double gj0 = 0.0;
            double gj1 = 0.0;

            for (int i = 0; i < j; i++) {
                const double dx0 = Y[2 * i]     - yj0;
                const double dx1 = Y[2 * i + 1] - yj1;

                const double d2 = dx0 * dx0 + dx1 * dx1;
                const double w = 1.0 / (1.0 + d2);
                const double w2 = w * w;

                Zloc += 2.0 * w;

                const double gx = w2 * dx0;
                const double gy = w2 * dx1;

                Gloc[2 * i] += gx;
                Gloc[2 * i + 1] += gy;

                gj0 -= gx;
                gj1 -= gy;
            }

            Gloc[2 * j] += gj0;
            Gloc[2 * j + 1] += gj1;
        }

        Z_tls[(size_t)tid] = Zloc;
    }

    double Z = 0.0;
    for (int t = 0; t < nt; t++) Z += Z_tls[(size_t)t];

    for (int t = 0; t < nt; t++) {
        const double* Gloc = G_tls[(size_t)t].data();
        for (int k = 0; k < n2; k++) G[k] += Gloc[k];
    }

    return std::max(Z, 1e-300);
}

static double repulsive_dTHd_exact(
    const double* Y,
    const double* delta,
    int N,
    double Z,
    const double* G,
    int nt
) {
    const double Zsafe = std::max(Z, 1e-300);
    const double coef = 8.0 / Zsafe;
    const double beta = 16.0 / (Zsafe * Zsafe);

    double acc = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for reduction(+:acc) num_threads(nt) schedule(static)
#endif
    for (int j = 1; j < N; j++) {
        const double yj0 = Y[2 * j];
        const double yj1 = Y[2 * j + 1];
        const double dj0 = delta[2 * j];
        const double dj1 = delta[2 * j + 1];

        for (int i = 0; i < j; i++) {
            const double dx0 = Y[2 * i]     - yj0;
            const double dx1 = Y[2 * i + 1] - yj1;
            const double d2 = dx0 * dx0 + dx1 * dx1;

            const double w = 1.0 / (1.0 + d2);
            const double w2 = w * w;
            const double w3 = w2 * w;

            const double t0 = delta[2 * i]     - dj0;
            const double t1 = delta[2 * i + 1] - dj1;
            const double dt = dx0 * t0 + dx1 * t1;

            acc += coef * w3 * dt * dt;
        }
    }

    double gv = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+:gv) num_threads(nt) schedule(static)
#endif
    for (int i = 0; i < 2 * N; i++) gv += G[i] * delta[i];

    acc -= beta * gv * gv;
    return acc;
}

static int compute_repulsive_dispatch(
    int repulsive_method,
    RepBhCache2D* bh,
    RepFftCache2D* fft,
    const double* Y,
    int N,
    double* G,
    double* Z,
    bool compute_Z,
    int nt
) {
    (void)nt;

    if (repulsive_method == 0) {
        *Z = repulsive_exact(Y, N, G, nt);
        return 0;
    }
    if (repulsive_method == 1) {
        if (!bh) return -202;
        return bh_rep_tsne(*bh, Y, N, G, Z);
    }
    if (repulsive_method == 2) {
        if (!fft) return -203;
        return fft_rep_tsne(*fft, Y, N, G, Z, compute_Z);
    }
    return -205;
}


int SparseNewtonTSNE::run_fft_2d(
    unsigned int* row_P,
    unsigned int* col_P,
    double* val_P,
    int N,
    int no_dims,
    double* Y,
    int max_iter,
    int stop_lying_iter,
    int,
    double,
    double,
    double,
    double early_exag_coeff,
    unsigned int nthreads_u,
    int nterms,
    double intervals_per_integer,
    int min_num_intervals,
    double,
    double mu,
    double lin_reltol,
    int lin_maxit,
    bool verbose,
    int repulsive_method,
    bool use_exact
) {
    enum {
        S_PREP, S_STRUCT, S_UNEXAG, S_REP, S_WUPD, S_ATT, S_GRAD,
        S_PREC, S_RHS, S_PCG, S_CLIP, S_STEP, S_UPD, S_PRINT, S__N
    };

    static const char* SN[] = {
        "prep", "build_struct", "unexaggerate", "repulsive", "weight_update",
        "attractive_grad", "grad_combine", "build_prec", "build_rhs", "pcg_solve",
        "clip_delta", "stepsize", "update_Y", "print"
    };

    std::vector<StepStats> stats(S__N);

    int nt = 1;
    double alpha_max = 10.0;
    double eps_fd = 1e-4;
    double frac_box = 1e-3;
    bool warm_start = true;
    bool q_negDZero = true;
    int Kcg = 10;
    int print_rep = 5;

    double mu_c = 0.0;
    double sumP = early_exag_coeff;
    bool p_unexaggerated_once = false;

    std::unique_ptr<RepFftCache2D> rep_fft;
    std::unique_ptr<RepBhCache2D>  rep_bh;

    std::vector<double> grad_att, Gnum, grad;
    std::vector<double> b_vec, delta;
    std::vector<double> Ytmp, Gtmp;
    std::vector<double> tls_q, tls_neg;

    PersistentGraph G_attr, G_cg;
    BJPrec Pprec;

    double Z = 1.0;
    double q_att_log = 0.0, q_mu_log = 0.0, q_repFD_log = 0.0, q_negD_log = 0.0;

    PCGWorkspace pcg_ws;

{
    ScopedTimer _t(stats[S_PREP]);

    if (no_dims != 2) {
        std::printf("[SN] only 2D supported.\n");
        return -1;
    }

    nt = std::max(1, (int)nthreads_u);

    auto env_d = [](const char* k, double def) -> double {
        const char* s = std::getenv(k);
        if (!s || !*s) return def;
        char* e = nullptr;
        const double v = std::strtod(s, &e);
        return (e && e != s) ? v : def;
    };
    auto env_b = [](const char* k, bool def) -> bool {
        const char* s = std::getenv(k);
        if (!s || !*s) return def;
        if (!std::strcmp(s, "1") || !std::strcmp(s, "true") || !std::strcmp(s, "TRUE")) return true;
        if (!std::strcmp(s, "0") || !std::strcmp(s, "false") || !std::strcmp(s, "FALSE")) return false;
        return def;
    };

    alpha_max  = env_d("FASTTSNE_SN_ALPHA_MAX", 10.0);
    eps_fd     = env_d("FASTTSNE_SN_EPS_FD", 1e-4);
    frac_box   = env_d("FASTTSNE_SN_FRAC_BOX", 1e-3);
    warm_start = env_b("FASTTSNE_SN_WARM_START", true);
    q_negDZero = env_b("q_negDZero", true);
    Kcg        = (int)env_d("FASTTSNE_SN_KCG", 10.0);
    print_rep  = (int)env_d("Frequency_Print", 5.0);

    const double bh_theta = env_d("FASTTSNE_BH_THETA", 0.5);

    const double mu_default = 1e-3 / (double)N;
    double mu_init = env_d("FASTTSNE_SN_MU_INIT", mu_default);
    if (std::isfinite(mu) && mu > 0.0) mu_init = mu;
    mu_c = mu_init;

    grad_att.assign(2ull * N, 0.0);
    Gnum.assign(2ull * N, 0.0);
    grad.assign(2ull * N, 0.0);
    b_vec.assign(2ull * N, 0.0);
    delta.assign(2ull * N, 0.0);

    if ((repulsive_method == 1 || repulsive_method == 2) && !use_exact) {
        Ytmp.assign(2ull * N, 0.0);
        Gtmp.assign(2ull * N, 0.0);
    }

    if (repulsive_method == 2 && !use_exact) {
        rep_fft.reset(new RepFftCache2D(N, nterms, intervals_per_integer, min_num_intervals, nthreads_u));
    } else if (repulsive_method == 1) {
        rep_bh.reset(new RepBhCache2D(N, nthreads_u, bh_theta));
    }

    tls_q.assign((size_t)nt, 0.0);
    tls_neg.assign((size_t)nt, 0.0);
    pcg_ws.init(N);

    if (verbose) {
        std::printf("[SN] N=%d nt=%d repulsive_method=%d (0=exact,1=BH,2=FFT)\n",
                    N, nt, repulsive_method);
        std::fflush(stdout);
    }
}

    for (int iter = 0; iter < max_iter; iter++) {
        mu_c /= 0.95;
        double alpha = 1.0;

        if (iter == 0) {
            ScopedTimer _t(stats[S_STRUCT]);

            pg_build_structure(G_attr, row_P, col_P, val_P, N);

            std::vector<int> eiC, ejC;
            std::vector<double> pC;
            build_topkcg_edges_from_csr(row_P, col_P, val_P, N, Kcg, eiC, ejC, pC, nt);
            pg_build_structure_from_edges(G_cg, N, eiC, ejC, pC);

            double sum_upper = 0.0;
            for (double v : G_attr.pval) sum_upper += v;
            sum_upper = std::max(sum_upper, 1e-300);

            const double sf = 0.5 * sumP / sum_upper;
            PARALLEL_FOR(nt, (int)row_P[N], { val_P[loop_i] *= sf; });
            for (double& v : G_attr.pval) v *= sf;
            for (double& v : G_cg.pval) v *= sf;
        }

        if (!p_unexaggerated_once && stop_lying_iter >= 0 && iter >= stop_lying_iter) {
            ScopedTimer _t(stats[S_UNEXAG]);

            p_unexaggerated_once = true;
            const double invsumP = 1.0 / std::max(sumP, 1e-300);
            PARALLEL_FOR(nt, (int)row_P[N], { val_P[loop_i] *= invsumP; });
            for (double& v : G_attr.pval) v *= invsumP;
            for (double& v : G_cg.pval) v *= invsumP;
            sumP = 1.0;
        }

        {
            ScopedTimer _t(stats[S_REP]);
            const int rc = compute_repulsive_dispatch(
                repulsive_method,
                rep_bh.get(),
                rep_fft.get(),
                Y,
                N,
                Gnum.data(),
                &Z,
                true,
                nt
            );
            if (rc < 0) return rc;
        }

        {
            ScopedTimer _t(stats[S_WUPD]);
            pg_update_weights_cg_rowwise(G_cg, Y, Z, mu_c, 1.0, nt);
        }

        {
            ScopedTimer _t(stats[S_ATT]);
            attractive_grad_rowwise(Y, N, grad_att.data(), G_attr, 1.0, nt);
        }

        {
            ScopedTimer _t(stats[S_GRAD]);
            const double invZ = 1.0 / std::max(Z, 1e-300);
            PARALLEL_FOR(nt, 2 * N, {
                grad[loop_i] = grad_att[loop_i] - 4.0 * Gnum[loop_i] * invZ;
            });
        }

        {
            ScopedTimer _t(stats[S_PREC]);
            build_prec_pg(G_cg, mu_c, Pprec, nt);
        }

        {
            ScopedTimer _t(stats[S_RHS]);
            PARALLEL_FOR(nt, 2 * N, { b_vec[loop_i] = -grad[loop_i]; });
            project_out_translation(b_vec.data(), N, nt);
        }

        {
            ScopedTimer _t(stats[S_PCG]);
            pcg_solve(
                G_cg, mu_c, Pprec, N,
                b_vec.data(), delta.data(),
                lin_reltol, lin_maxit,
                !(warm_start && iter > 0),
                nt, pcg_ws
            );
        }

        {
            ScopedTimer _t(stats[S_CLIP]);
            clip_delta(delta.data(), N, 1.0 - 5.0 / std::max(1, N), 1.0, nt);
        }


{
    ScopedTimer _t(stats[S_STEP]);

    const double gTd   = par_dot(grad.data(), delta.data(), 2 * N, nt);
    const double q_att = q_att_from_cdir_rowwise(G_attr, delta.data(), nt);
    const double q_mu  = mu_c * par_dot(delta.data(), delta.data(), 2 * N, nt);

    q_att_log   = q_att;
    q_mu_log    = q_mu;
    q_repFD_log = 0.0;
    q_negD_log  = 0.0;

    if (repulsive_method == 0 || use_exact) {
        const double q_rep = repulsive_dTHd_exact(Y, delta.data(), N, Z, Gnum.data(), nt);
        const double denom = q_att + q_mu + std::max(q_rep, 0.0);
        alpha = (std::isfinite(denom) && denom > 0.0 && std::isfinite(gTd))
            ? std::clamp(-gTd / denom, 0.0, alpha_max)
            : 1.0;
    } else if (repulsive_method == 1 || repulsive_method == 2) {
        // BH and FFT share the same FD curvature logic
        const double eps_use = adaptive_eps(Y, delta.data(), N, eps_fd, frac_box);
        PARALLEL_FOR(nt, 2 * N, {
            Ytmp[loop_i] = Y[loop_i] + eps_use * delta[loop_i];
        });

        double Ztmp = 0.0;
        int rc;
        if (repulsive_method == 2)
            rc = fft_rep_tsne(*rep_fft, Ytmp.data(), N, Gtmp.data(), &Ztmp, false);
        else
            rc = bh_rep_tsne(*rep_bh, Ytmp.data(), N, Gtmp.data(), &Ztmp);
        if (rc < 0) return rc;

        std::fill(tls_q.begin(), tls_q.end(), 0.0);
        std::fill(tls_neg.begin(), tls_neg.end(), 0.0);

        PARALLEL_FOR(nt, nt, {
            const int tid = loop_i;
            const int i0 = tid * N / nt;
            const int i1 = (tid + 1) * N / nt;

            double acc = 0.0;
            double neg = 0.0;

            const double c_rep = -4.0 / std::max(Z, 1e-300);
            const double inv_eps_rep = c_rep / std::max(eps_use, 1e-300);

            for (int i = i0; i < i1; i++) {
                const double hv0 = (Gtmp[2 * i]     - Gnum[2 * i])     * inv_eps_rep;
                const double hv1 = (Gtmp[2 * i + 1] - Gnum[2 * i + 1]) * inv_eps_rep;

                const double ci = delta[2 * i] * hv0 + delta[2 * i + 1] * hv1;
                acc += ci;
                neg += std::max(-ci, 0.0);
            }

            tls_q[(size_t)tid]   = acc;
            tls_neg[(size_t)tid] = neg;
        });

        const double q_repFD = std::accumulate(tls_q.begin(), tls_q.end(), 0.0);
        q_repFD_log = q_repFD;

        double q_negD = 0.0;
        if (!q_negDZero) q_negD = std::accumulate(tls_neg.begin(), tls_neg.end(), 0.0);
        q_negD_log = q_negD;

        const double q_rep_pos = std::max(q_repFD + q_negD, 0.0);
        const double denom = q_att + q_mu + q_rep_pos;

        alpha = (std::isfinite(denom) && denom > 0.0 && std::isfinite(gTd))
            ? std::clamp(-gTd / denom, 0.0, alpha_max)
            : 1.0;
    } else {
        return -205;
    }
}


        {
            ScopedTimer _t(stats[S_UPD]);
            PARALLEL_FOR(nt, 2 * N, { Y[loop_i] += alpha * delta[loop_i]; });
            zeroMean(Y, N, 2, nt);
        }

        if (verbose && ((iter+1) % print_rep == 0)) {
            ScopedTimer _t(stats[S_PRINT]);

            double ginf = 0.0;
            for (int i = 0; i < 2 * N; i++) ginf = std::max(ginf, std::abs(grad[i]));

            std::printf(
                "Iter %3d | |g|_F %.2e | alpha %.2e | q_att %.2e | q_repFD %.2e | q_negD %.2e | Z %.2e\n",
                iter + 1, ginf, alpha, q_att_log, q_repFD_log, q_negD_log, Z
            );
            std::fflush(stdout);
        }
    }

    std::printf("\n---- SN step timing (%d iters, nt=%d) ----\n", max_iter, nt);
    double total = 0.0;
    for (int s = 0; s < S__N; s++) total += stats[s].sum_ms;

    for (int s = 0; s < S__N; s++) {
        std::printf(
            "  %-15s  avg=%7.2f ms  max=%7.2f ms  sum=%8.1f ms  (%4.1f%%)\n",
            SN[s], stats[s].avg(), stats[s].max_ms, stats[s].sum_ms,
            total > 0.0 ? 100.0 * stats[s].sum_ms / total : 0.0
        );
    }
    std::printf("  ALL             total=%8.1f ms\n", total);
    std::fflush(stdout);

    return 0;
}

