// ==============================
// file: deps/sparse_newton_umap.cpp
// ==============================
#include "sparse_newton_umap.h"
#include "parallel_for.h"
#include "repbh_api.h"
#include "repfft_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>
#include <cstdint>

#if defined(_OPENMP)
#include <omp.h>
#endif

template <typename T>
struct StepStatsT {
    double sum_ms = 0.0;
    double max_ms = 0.0;
    long long cnt = 0;

    void add(double ms) {
        sum_ms += ms;
        if (ms > max_ms) max_ms = ms;
        ++cnt;
    }

    double avg() const {
        return cnt ? sum_ms / static_cast<double>(cnt) : 0.0;
    }
};

template <typename T>
struct ScopedTimerT {
    StepStatsT<T>& st;
    std::chrono::steady_clock::time_point t0;

    explicit ScopedTimerT(StepStatsT<T>& s)
        : st(s), t0(std::chrono::steady_clock::now()) {}

    ~ScopedTimerT() {
        const double ms =
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                std::chrono::steady_clock::now() - t0
            ).count();
        st.add(ms);
    }
};

template <typename T>
static T par_dot(const T* a, const T* b, int n, int nt) {
    T s = T(0);
#if defined(_OPENMP)
#pragma omp parallel for reduction(+:s) num_threads(nt)
#endif
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

template <typename T>
static void zeroMean(T* Y, int N, int D, int nt) {
    std::vector<T> mu(static_cast<size_t>(D), T(0));
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) mu[static_cast<size_t>(d)] += Y[i * D + d];
    }
    for (int d = 0; d < D; ++d) mu[static_cast<size_t>(d)] /= static_cast<T>(N);

    PARALLEL_FOR(nt, N, {
        const int i = loop_i;
        for (int d = 0; d < D; ++d) Y[i * D + d] -= mu[static_cast<size_t>(d)];
    });
}

template <typename T>
static void project_out_translation(T* v, int N, int nt) {
    T mx = T(0);
    T my = T(0);

    for (int i = 0; i < N; ++i) {
        mx += v[2 * i];
        my += v[2 * i + 1];
    }

    mx /= static_cast<T>(N);
    my /= static_cast<T>(N);

    PARALLEL_FOR(nt, N, {
        const int i = loop_i;
        v[2 * i]     -= mx;
        v[2 * i + 1] -= my;
    });
}

template <typename T>
static T quantile_inplace(std::vector<T>& x, T p) {
    const int n = static_cast<int>(x.size());
    if (n <= 0) return T(0);
    if (p <= T(0)) return *std::min_element(x.begin(), x.end());
    if (p >= T(1)) return *std::max_element(x.begin(), x.end());

    const T h = T(1) + static_cast<T>(n - 1) * p;
    const int j = static_cast<int>(std::floor(static_cast<double>(h)));
    const T g = h - static_cast<T>(j);

    const int j0 = j - 1;
    const int j1 = j0 + 1;

    std::nth_element(x.begin(), x.begin() + j0, x.end());
    const T xj = x[static_cast<size_t>(j0)];

    std::nth_element(x.begin(), x.begin() + j1, x.end());
    const T xj1 = x[static_cast<size_t>(j1)];

    return (T(1) - g) * xj + g * xj1;
}

template <typename T>
static void clip_delta(T* delta, int N, T q, T mult, int nt) {
    if (!(q > T(0) && q < T(1))) return;

    std::vector<T> norms(static_cast<size_t>(N));
    PARALLEL_FOR(nt, N, {
        const int i = loop_i;
        const T dx = delta[2 * i];
        const T dy = delta[2 * i + 1];
        norms[static_cast<size_t>(i)] = std::sqrt(dx * dx + dy * dy);
    });

    const T thr = mult * std::max(quantile_inplace(norms, q), T(1e-12));

    PARALLEL_FOR(nt, N, {
        const int i = loop_i;
        const T dx = delta[2 * i];
        const T dy = delta[2 * i + 1];
        const T r = std::sqrt(dx * dx + dy * dy);
        if (r > thr) {
            const T s = thr / (r + T(1e-12));
            delta[2 * i]     *= s;
            delta[2 * i + 1] *= s;
        }
    });
}

template <typename T>
static inline T umap_q(T s, T a, T b, T d2_floor) {
    const T sf = (s < d2_floor) ? d2_floor : s;
    return T(1) / (T(1) + a * std::pow(sf, b));
}

template <typename T>
static inline T umap_rep_kernel(T s, T a, T b, T eps0, T d2_floor) {
    const T sf = (s < d2_floor) ? d2_floor : s;
    const T q = T(1) / (T(1) + a * std::pow(sf, b));
    return q / (s + eps0);
}

void umap_fit_ab(double spread, double min_dist, double& a, double& b) {
    const int Nx = 300;
    std::vector<double> xv(static_cast<size_t>(Nx));
    std::vector<double> yv(static_cast<size_t>(Nx));

    for (int i = 0; i < Nx; ++i) {
        xv[static_cast<size_t>(i)] = spread * 3.0 * static_cast<double>(i) / static_cast<double>(Nx - 1);
        yv[static_cast<size_t>(i)] =
            (xv[static_cast<size_t>(i)] < min_dist)
                ? 1.0
                : std::exp(-(xv[static_cast<size_t>(i)] - min_dist) / spread);
    }

    a = 1.0;
    b = 1.0;

    for (int iter = 0; iter < 200; ++iter) {
        double JtJ[4] = {0.0, 0.0, 0.0, 0.0};
        double Jtr[2] = {0.0, 0.0};

        for (int i = 0; i < Nx; ++i) {
            const double x = xv[static_cast<size_t>(i)];
            if (x <= 0.0) continue;

            const double x2b = std::pow(x, 2.0 * b);
            const double den = 1.0 + a * x2b;
            const double ri  = 1.0 / den - yv[static_cast<size_t>(i)];
            const double da  = -x2b / (den * den);
            const double db  = -a * x2b * 2.0 * std::log(x) / (den * den);

            JtJ[0] += da * da;
            JtJ[1] += da * db;
            JtJ[2] += db * da;
            JtJ[3] += db * db;
            Jtr[0] += da * ri;
            Jtr[1] += db * ri;
        }

        JtJ[0] += 1e-10;
        JtJ[3] += 1e-10;

        const double det = JtJ[0] * JtJ[3] - JtJ[1] * JtJ[2];
        if (std::abs(det) < 1e-30) break;

        const double s0 = (JtJ[3] * Jtr[0] - JtJ[1] * Jtr[1]) / det;
        const double s1 = (-JtJ[2] * Jtr[0] + JtJ[0] * Jtr[1]) / det;

        a -= s0;
        b -= s1;

        a = std::max(a, 1e-8);
        b = std::max(b, 1e-4);

        if (s0 * s0 + s1 * s1 < 1e-20) break;
    }
}

template <typename T>
struct UMAPPersistentGraphT {
    int N = 0;
    int ne = 0;

    std::vector<int> ei;
    std::vector<int> ej;
    std::vector<T> wt;

    std::vector<T> sq;
    std::vector<T> prec;
    std::vector<T> alpha_cache;

    std::vector<int> row_ptr;
    std::vector<int> col;
    std::vector<int> eidx;

    std::vector<T> cdir;
    bool built = false;
};

static inline uint64_t edgekey_u64(uint32_t i, uint32_t j) {
    const uint32_t a = (i < j) ? i : j;
    const uint32_t b = (i < j) ? j : i;
    return (uint64_t(a) << 32) | uint64_t(b);
}

template <typename T>
static void pg_build_structure_from_edges(
    UMAPPersistentGraphT<T>& G,
    int N,
    const std::vector<int>& ei,
    const std::vector<int>& ej,
    const std::vector<T>& wt
) {
    G.N = N;
    G.ne = static_cast<int>(ei.size());
    G.ei = ei;
    G.ej = ej;
    G.wt = wt;

    G.sq.assign(static_cast<size_t>(G.ne), T(0));
    G.prec.assign(static_cast<size_t>(N), T(0));
    G.alpha_cache.assign(static_cast<size_t>(G.ne), T(0));

    G.row_ptr.assign(static_cast<size_t>(N + 1), 0);
    for (int k = 0; k < G.ne; ++k) {
        G.row_ptr[static_cast<size_t>(ei[static_cast<size_t>(k)] + 1)]++;
        G.row_ptr[static_cast<size_t>(ej[static_cast<size_t>(k)] + 1)]++;
    }
    for (int i = 0; i < N; ++i) G.row_ptr[static_cast<size_t>(i + 1)] += G.row_ptr[static_cast<size_t>(i)];

    const int nnz2 = G.row_ptr[static_cast<size_t>(N)];
    G.col.resize(static_cast<size_t>(nnz2));
    G.eidx.resize(static_cast<size_t>(nnz2));
    G.cdir.resize(static_cast<size_t>(nnz2));

    std::vector<int> pos(G.row_ptr.begin(), G.row_ptr.end() - 1);
    for (int k = 0; k < G.ne; ++k) {
        const int i = ei[static_cast<size_t>(k)];
        const int j = ej[static_cast<size_t>(k)];

        const int p1 = pos[static_cast<size_t>(i)]++;
        G.col[static_cast<size_t>(p1)] = j;
        G.eidx[static_cast<size_t>(p1)] = k;

        const int p2 = pos[static_cast<size_t>(j)]++;
        G.col[static_cast<size_t>(p2)] = i;
        G.eidx[static_cast<size_t>(p2)] = k;
    }

    G.built = true;
}

template <typename T>
static void build_topkcg_edges(
    const UMAPPersistentGraphT<T>& Gfull,
    int Kcg,
    std::vector<int>& ei_out,
    std::vector<int>& ej_out,
    std::vector<T>& wt_out
) {
    ei_out.clear();
    ej_out.clear();
    wt_out.clear();
    if (Kcg <= 0) return;

    std::vector<uint64_t> keys;
    std::vector<T> vals;
    keys.reserve(static_cast<size_t>(Gfull.N) * static_cast<size_t>(Kcg));
    vals.reserve(static_cast<size_t>(Gfull.N) * static_cast<size_t>(Kcg));

    for (int i = 0; i < Gfull.N; ++i) {
        const int a = Gfull.row_ptr[static_cast<size_t>(i)];
        const int b = Gfull.row_ptr[static_cast<size_t>(i + 1)];
        const int deg = b - a;
        if (deg <= 0) continue;

        const int kk = std::min(Kcg, deg);
        std::vector<int> bestj(static_cast<size_t>(kk), -1);
        std::vector<T> bestw(static_cast<size_t>(kk), -std::numeric_limits<T>::max());

        int minpos = 0;
        T minval = -std::numeric_limits<T>::max();

        auto recompute_min = [&]() {
            minpos = 0;
            minval = (bestj[0] < 0) ? -std::numeric_limits<T>::max() : bestw[0];
            for (int t = 1; t < kk; ++t) {
                if (bestj[static_cast<size_t>(t)] < 0) {
                    minpos = t;
                    minval = -std::numeric_limits<T>::max();
                    return;
                }
                if (bestw[static_cast<size_t>(t)] < minval) {
                    minval = bestw[static_cast<size_t>(t)];
                    minpos = t;
                }
            }
        };

        recompute_min();

        for (int p = a; p < b; ++p) {
            const int j = Gfull.col[static_cast<size_t>(p)];
            const T w = Gfull.wt[static_cast<size_t>(Gfull.eidx[static_cast<size_t>(p)])];

            if (bestj[static_cast<size_t>(minpos)] < 0) {
                bestj[static_cast<size_t>(minpos)] = j;
                bestw[static_cast<size_t>(minpos)] = w;
                recompute_min();
            } else if (w > minval) {
                bestj[static_cast<size_t>(minpos)] = j;
                bestw[static_cast<size_t>(minpos)] = w;
                recompute_min();
            }
        }

        for (int t = 0; t < kk; ++t) {
            if (bestj[static_cast<size_t>(t)] < 0) continue;
            keys.push_back(edgekey_u64(static_cast<uint32_t>(i), static_cast<uint32_t>(bestj[static_cast<size_t>(t)])));
            vals.push_back(bestw[static_cast<size_t>(t)]);
        }
    }

    if (keys.empty()) return;

    std::vector<int> perm(keys.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
        return keys[static_cast<size_t>(a)] < keys[static_cast<size_t>(b)];
    });

    uint64_t k0 = keys[static_cast<size_t>(perm[0])];
    T acc = vals[static_cast<size_t>(perm[0])];

    for (size_t t = 1; t < perm.size(); ++t) {
        const uint64_t kt = keys[static_cast<size_t>(perm[t])];
        const T v = vals[static_cast<size_t>(perm[t])];
        if (kt == k0) {
            acc = std::max(acc, v);
        } else {
            ei_out.push_back(static_cast<int>(k0 >> 32));
            ej_out.push_back(static_cast<int>(k0 & 0xffffffffu));
            wt_out.push_back(acc);
            k0 = kt;
            acc = v;
        }
    }

    ei_out.push_back(static_cast<int>(k0 >> 32));
    ej_out.push_back(static_cast<int>(k0 & 0xffffffffu));
    wt_out.push_back(acc);
}

template <typename T>
static void update_sq(UMAPPersistentGraphT<T>& G, const T* Y, int nt) {
    PARALLEL_FOR(nt, G.ne, {
        const int k = loop_i;
        const int i = G.ei[static_cast<size_t>(k)];
        const int j = G.ej[static_cast<size_t>(k)];
        const T dx = Y[2 * i]     - Y[2 * j];
        const T dy = Y[2 * i + 1] - Y[2 * j + 1];
        G.sq[static_cast<size_t>(k)] = dx * dx + dy * dy;
    });
}

template <typename T>
struct UMAPPCGWorkspaceT {
    std::vector<T> r;
    std::vector<T> z;
    std::vector<T> p;
    std::vector<T> Ap;

    void init(int N) {
        const int n2 = 2 * N;
        r.assign(static_cast<size_t>(n2), T(0));
        z.assign(static_cast<size_t>(n2), T(0));
        p.assign(static_cast<size_t>(n2), T(0));
        Ap.assign(static_cast<size_t>(n2), T(0));
    }
};

template <typename T>
static void apply_diag_prec(const UMAPPersistentGraphT<T>& G, const T* r, T* z, int N) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < N; ++i) {
        const T h = std::max(G.prec[static_cast<size_t>(i)], T(1e-30));
        const T inv_h = T(1) / h;
        z[2 * i]     = r[2 * i]     * inv_h;
        z[2 * i + 1] = r[2 * i + 1] * inv_h;
    }
}

template <typename T>
static void spmv_csr(const UMAPPersistentGraphT<T>& G, T mu, const T* x, T* y, int nt) {
    const int* row_ptr = G.row_ptr.data();
    const int* col = G.col.data();
    const int* eidx = G.eidx.data();
    const T* akv = G.alpha_cache.data();

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int i = 0; i < G.N; ++i) {
        const T xi0 = x[2 * i];
        const T xi1 = x[2 * i + 1];

        T yi0 = mu * xi0;
        T yi1 = mu * xi1;

        const int p0 = row_ptr[i];
        const int p1 = row_ptr[i + 1];

        for (int p = p0; p < p1; ++p) {
            const int j = col[p];
            const T ak = akv[eidx[p]];
            yi0 += ak * (xi0 - x[2 * j]);
            yi1 += ak * (xi1 - x[2 * j + 1]);
        }

        y[2 * i]     = yi0;
        y[2 * i + 1] = yi1;
    }
}

template <typename T>
static int pcg_solve(
    const UMAPPersistentGraphT<T>& G,
    T mu,
    int N,
    const T* rhs,
    T* x,
    T reltol,
    int maxit,
    bool initially_zero,
    int nt,
    UMAPPCGWorkspaceT<T>& ws
) {
    const int n2 = 2 * N;
    T* r  = ws.r.data();
    T* z  = ws.z.data();
    T* p  = ws.p.data();
    T* Ap = ws.Ap.data();

    if (initially_zero) {
        std::fill(x, x + n2, T(0));
        std::copy(rhs, rhs + n2, r);
    } else {
        spmv_csr<T>(G, mu, x, Ap, nt);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int i = 0; i < n2; ++i) r[i] = rhs[i] - Ap[i];
    }

    project_out_translation<T>(r, N, nt);

    const T rhsn2 = par_dot<T>(rhs, rhs, n2, nt);
    const T tol = reltol * std::sqrt(std::max(rhsn2, T(1e-30)));

    const T rn2 = par_dot<T>(r, r, n2, nt);
    if (std::sqrt(rn2) <= tol) return 0;

    apply_diag_prec<T>(G, r, z, N);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int i = 0; i < n2; ++i) p[i] = z[i];

    T rz = par_dot<T>(r, z, n2, nt);
    if (!(rz > T(0)) || !std::isfinite(static_cast<double>(rz))) return 0;

    for (int it = 0; it < maxit; ++it) {
        project_out_translation<T>(p, N, nt);
        spmv_csr<T>(G, mu, p, Ap, nt);

        const T pAp = par_dot<T>(p, Ap, n2, nt);
        if (!(pAp > T(0)) || !std::isfinite(static_cast<double>(pAp))) break;

        const T alpha = rz / pAp;
        T nr2_it = T(0);

#if defined(_OPENMP)
#pragma omp parallel for reduction(+:nr2_it) schedule(static) num_threads(nt)
#endif
        for (int i = 0; i < n2; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            nr2_it += r[i] * r[i];
        }

        project_out_translation<T>(x, N, nt);
        project_out_translation<T>(r, N, nt);

        if (std::sqrt(nr2_it) <= tol) break;

        apply_diag_prec<T>(G, r, z, N);

        const T rz_new = par_dot<T>(r, z, n2, nt);
        if (!(rz_new > T(0)) || !std::isfinite(static_cast<double>(rz_new))) break;

        const T beta = rz_new / std::max(rz, T(1e-30));
        rz = rz_new;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int i = 0; i < n2; ++i) p[i] = z[i] + beta * p[i];
    }

    return 0;
}

template <typename T>
struct UMAPRepFftCache2D {
    repfft_handle_t<T> h = nullptr;
    int n = 0;

    UMAPRepFftCache2D(
        int N,
        int nterms,
        T intervals_per_integer,
        int min_num_intervals,
        unsigned int nt,
        T a,
        T b,
        T eps0,
        T d2_floor
    ) : n(N) {
        repfft_kernel_params_templ<T> kp{};
        kp.kind = REPFFT_KERNEL_UMAP_Q;
        kp.a = a;
        kp.b = b;
        kp.eps2 = eps0;
        kp.eps0 = eps0;
        kp.d2_floor = d2_floor;

        h = repfft_create_ex<T>(
            nterms,
            intervals_per_integer,
            min_num_intervals,
            nt,
            kp
        );
    }

    ~UMAPRepFftCache2D() {
        if (h) repfft_free<T>(h);
    }

    UMAPRepFftCache2D(const UMAPRepFftCache2D&) = delete;
    UMAPRepFftCache2D& operator=(const UMAPRepFftCache2D&) = delete;
};

template <typename T>
struct UMAPBHCache2D {
    repbh_handle h = nullptr;
    int n = 0;

    UMAPBHCache2D(int N, unsigned int nt, const UMAPParams& p) : n(N) {
        repbh_kernel_params_t kp{};
        kp.kind  = REPBH_KERNEL_UMAP;
        kp.a     = static_cast<double>(p.a);
        kp.b     = static_cast<double>(p.b);
        kp.eps2  = static_cast<double>(p.eps0);
        kp.gamma = 1.0;
        kp.theta = static_cast<double>(p.bh_theta);

        h = repbh_create(N, nt, kp);
    }

    ~UMAPBHCache2D() {
        if (h) repbh_free(h);
    }

    UMAPBHCache2D(const UMAPBHCache2D&) = delete;
    UMAPBHCache2D& operator=(const UMAPBHCache2D&) = delete;
};

template <typename T>
static int repulsive_bh(
    UMAPBHCache2D<T>& bh,
    const T* Y,
    int N,
    T* G,
    const UMAPParams& p,
    int nt
) {
    (void)N;

    if constexpr (std::is_same_v<T, double>) {
        const int err = repbh_repulsive_full(bh.h, Y, bh.n, G);
        if (err < 0) return err;
    } else {
        std::vector<double> Yd(static_cast<size_t>(2 * bh.n));
        std::vector<double> Gd(static_cast<size_t>(2 * bh.n), 0.0);

        PARALLEL_FOR(std::max(1, nt), 2 * bh.n, {
            Yd[static_cast<size_t>(loop_i)] = static_cast<double>(Y[static_cast<size_t>(loop_i)]);
        });

        const int err = repbh_repulsive_full(bh.h, Yd.data(), bh.n, Gd.data());
        if (err < 0) return err;

        PARALLEL_FOR(std::max(1, nt), 2 * bh.n, {
            G[static_cast<size_t>(loop_i)] = static_cast<T>(Gd[static_cast<size_t>(loop_i)]);
        });
    }

    const T scale = static_cast<T>(-2.0 * p.b * p.gamma);
    PARALLEL_FOR(std::max(1, nt), 2 * bh.n, {
        G[static_cast<size_t>(loop_i)] *= scale;
    });

    return 0;
}


template <typename T>
static int repulsive_fft(
    UMAPRepFftCache2D<T>& fft,
    const T* Y,
    int N,
    T* G,
    const UMAPParams& p,
    int nt
) {
    (void)N;
    (void)nt;

    T dummyZ = T(0);
    const int err = repfft_repulsive_full<T>(fft.h, Y, fft.n, G, &dummyZ, 0);
    if (err < 0) return err;

    const T scale = -T(2) * static_cast<T>(p.b) * static_cast<T>(p.gamma);
    PARALLEL_FOR(std::max(1, nt), 2 * fft.n, {
        G[static_cast<size_t>(loop_i)] *= scale;
    });
    return 0;
}

template <typename T>
static int repulsive_fft_fd_fixedgrid(
    UMAPRepFftCache2D<T>& fft,
    const T* Y,
    int N,
    T* G,
    const UMAPParams& p,
    int nt
) {
    (void)N;
    (void)nt;

    const int err = repfft_repulsive_fixedgrid<T>(fft.h, Y, fft.n, G);
    if (err < 0) return err;

    const T scale = -T(2) * static_cast<T>(p.b) * static_cast<T>(p.gamma);
    PARALLEL_FOR(std::max(1, nt), 2 * fft.n, {
        G[static_cast<size_t>(loop_i)] *= scale;
    });
    return 0;
}

// template <typename T>
// static int repulsive_bh(
//     UMAPBHCache2D<T>& bh,
//     const T* Y,
//     int N,
//     T* G,
//     const UMAPParams&,
//     int
// ) {
//     return repbh_repulsive_full<T>(bh.h, Y, N, G);
// }

template <typename T>
static int repulsive_exact(
    const T* Y,
    int N,
    T* G,
    const UMAPParams& p,
    int nt
) {
    std::fill(G, G + 2 * N, T(0));

    const T coeff = -T(2) * static_cast<T>(p.b) * static_cast<T>(p.gamma);
    const int nthreads = std::max(1, nt);
    std::vector<std::vector<T>> tls(
        static_cast<size_t>(nthreads),
        std::vector<T>(static_cast<size_t>(2 * N), T(0))
    );

#if defined(_OPENMP)
#pragma omp parallel num_threads(nthreads)
#endif
    {
#if defined(_OPENMP)
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int j = 1; j < N; ++j) {
            const T yj0 = Y[2 * j];
            const T yj1 = Y[2 * j + 1];
            T gj0 = T(0);
            T gj1 = T(0);

            for (int i = 0; i < j; ++i) {
                const T dx = Y[2 * i]     - yj0;
                const T dy = Y[2 * i + 1] - yj1;
                const T s = dx * dx + dy * dy;
                const T K = umap_rep_kernel<T>(
                    s,
                    static_cast<T>(p.a),
                    static_cast<T>(p.b),
                    static_cast<T>(p.eps0),
                    static_cast<T>(p.d2_floor)
                );
                const T fx = coeff * K * dx;
                const T fy = coeff * K * dy;

                tls[static_cast<size_t>(tid)][static_cast<size_t>(2 * i)]     += fx;
                tls[static_cast<size_t>(tid)][static_cast<size_t>(2 * i + 1)] += fy;
                gj0 -= fx;
                gj1 -= fy;
            }

            tls[static_cast<size_t>(tid)][static_cast<size_t>(2 * j)]     += gj0;
            tls[static_cast<size_t>(tid)][static_cast<size_t>(2 * j + 1)] += gj1;
        }
    }

    for (int t = 0; t < nthreads; ++t) {
        for (int i = 0; i < 2 * N; ++i) {
            G[static_cast<size_t>(i)] += tls[static_cast<size_t>(t)][static_cast<size_t>(i)];
        }
    }

    return 0;
}

template <typename T>
static int compute_repulsive_dispatch(
    int repulsive_method,
    UMAPBHCache2D<T>* bh,
    UMAPRepFftCache2D<T>* fft,
    const T* Y,
    int N,
    T* G,
    const UMAPParams& p,
    int nt
) {
    if (repulsive_method == 0) return repulsive_exact<T>(Y, N, G, p, nt);
    if (repulsive_method == 1) return bh ? repulsive_bh<T>(*bh, Y, N, G, p, nt) : -202;
    if (repulsive_method == 2) return fft ? repulsive_fft<T>(*fft, Y, N, G, p, nt) : -203;
    return -205;
}

template <typename T>
static int compute_repulsive_fd_dispatch(
    int repulsive_method,
    UMAPBHCache2D<T>* bh,
    UMAPRepFftCache2D<T>* fft,
    const T* Y,
    int N,
    T* G,
    const UMAPParams& p,
    int nt
) {
    if (repulsive_method == 0) return repulsive_exact<T>(Y, N, G, p, nt);
    if (repulsive_method == 1) return bh ? repulsive_bh<T>(*bh, Y, N, G, p, nt) : -202;
    if (repulsive_method == 2) return fft ? repulsive_fft_fd_fixedgrid<T>(*fft, Y, N, G, p, nt) : -203;
    return -205;
}

template <typename T>
static void attractive_grad_rowwise(
    const T* Y,
    int N,
    T* grad_att,
    UMAPPersistentGraphT<T>& G,
    const UMAPParams& p,
    int nt
) {
    std::fill(grad_att, grad_att + static_cast<size_t>(2 * N), T(0));

    PARALLEL_FOR(nt, N, {
        const int i = loop_i;
        const T yi0 = Y[2 * i];
        const T yi1 = Y[2 * i + 1];
        T gi0 = T(0);
        T gi1 = T(0);

        for (int pp = G.row_ptr[static_cast<size_t>(i)]; pp < G.row_ptr[static_cast<size_t>(i + 1)]; ++pp) {
            const int j = G.col[static_cast<size_t>(pp)];
            const int k = G.eidx[static_cast<size_t>(pp)];

            const T dx = yi0 - Y[2 * j];
            const T dy = yi1 - Y[2 * j + 1];
            const T s = dx * dx + dy * dy;
            const T sf = (s < static_cast<T>(p.d2_floor)) ? static_cast<T>(p.d2_floor) : s;
            const T q = T(1) / (T(1) + static_cast<T>(p.a) * std::pow(sf, static_cast<T>(p.b)));

            const T gc =
                T(2) * static_cast<T>(p.a) * static_cast<T>(p.b) *
                G.wt[static_cast<size_t>(k)] * q *
                std::pow(sf, static_cast<T>(p.b) - T(1));

            G.cdir[static_cast<size_t>(pp)] = gc;
            gi0 += gc * dx;
            gi1 += gc * dy;
        }

        grad_att[2 * i]     = gi0;
        grad_att[2 * i + 1] = gi1;
    });
}

template <typename T>
static void build_prec_and_alpha(UMAPPersistentGraphT<T>& G, const UMAPParams& p) {
    std::fill(G.prec.begin(), G.prec.end(), static_cast<T>(p.mu));

    for (int k = 0; k < G.ne; ++k) {
        const T s = std::max(G.sq[static_cast<size_t>(k)], static_cast<T>(p.d2_floor));
        const T q = T(1) / (T(1) + static_cast<T>(p.a) * std::pow(s, static_cast<T>(p.b)));

        const T ak =
            T(2) * static_cast<T>(p.a) * static_cast<T>(p.b) *
            G.wt[static_cast<size_t>(k)] * q *
            std::pow(s, static_cast<T>(p.b) - T(1));

        G.alpha_cache[static_cast<size_t>(k)] = ak;
        G.prec[static_cast<size_t>(G.ei[static_cast<size_t>(k)])] += ak;
        G.prec[static_cast<size_t>(G.ej[static_cast<size_t>(k)])] += ak;
    }
}
template <typename T>
struct UMAPLineSearchInfoT {
    T gTd  = T(0);
    T dTHd = T(0);
    T qs   = T(0);
    T qd   = T(0);
    T h    = T(0);
};

template <typename T>
static UMAPLineSearchInfoT<T> umap_linesearch_fd(
    const T* gvec,
    const T* delta,
    const UMAPPersistentGraphT<T>& E,
    const T* Y,
    const T* Grep0,
    T* Grep1,
    T* Ytmp,
    const UMAPParams& p,
    int repulsive_method,
    UMAPBHCache2D<T>* bh,
    UMAPRepFftCache2D<T>* fft,
    int nt,
    T& alpha_out
) {
    UMAPLineSearchInfoT<T> info;
    const int N = E.N;
    const int n2 = 2 * N;

    info.gTd = par_dot<T>(gvec, delta, n2, nt);

    T qs = T(0);

#if defined(_OPENMP)
#pragma omp parallel for reduction(+:qs) num_threads(nt)
#endif
    for (int k = 0; k < E.ne; ++k) {
        const int i = E.ei[static_cast<size_t>(k)];
        const int j = E.ej[static_cast<size_t>(k)];
        const T w = E.wt[static_cast<size_t>(k)];

        const T s = std::max(E.sq[static_cast<size_t>(k)], static_cast<T>(p.d2_floor));

        const T spow_bm1 = std::pow(s, static_cast<T>(p.b) - T(1));
        const T spow_bm2 = std::pow(s, static_cast<T>(p.b) - T(2));
        const T q = T(1) / (T(1) + static_cast<T>(p.a) * std::pow(s, static_cast<T>(p.b)));
        const T qp = -static_cast<T>(p.a) * static_cast<T>(p.b) * spow_bm1 * q * q;

        const T se = s + static_cast<T>(p.eps0);
        const T inv_se = T(1) / se;
        const T inv_se2 = inv_se * inv_se;

        const T psi =
            T(2) * static_cast<T>(p.a) * static_cast<T>(p.b) * w * q * spow_bm1
            - T(2) * static_cast<T>(p.b) * static_cast<T>(p.gamma) * (T(1) - w) * q * inv_se;

        const T psi_p_att =
            T(2) * static_cast<T>(p.a) * static_cast<T>(p.b) * w *
            ((static_cast<T>(p.b) - T(1)) * spow_bm2 * q + spow_bm1 * qp);

        const T psi_p_rep =
            -T(2) * static_cast<T>(p.b) * static_cast<T>(p.gamma) * (T(1) - w) *
            (qp * inv_se - q * inv_se2);

        const T psi_p = psi_p_att + psi_p_rep;

        const T dx = Y[2 * i]     - Y[2 * j];
        const T dy = Y[2 * i + 1] - Y[2 * j + 1];

        const T d1 = delta[2 * i]     - delta[2 * j];
        const T d2 = delta[2 * i + 1] - delta[2 * j + 1];

        const T normd2 = d1 * d1 + d2 * d2;
        const T inner  = dx * d1 + dy * d2;

        qs += psi * normd2 + T(2) * psi_p * inner * inner;
    }

    info.qs = qs;

    T qd = T(0);
    T h = T(0);

    if (std::abs(static_cast<T>(p.gamma)) > T(1e-30)) {
        T maxd2 = T(0);
        T xmin = std::numeric_limits<T>::max();
        T xmax = -std::numeric_limits<T>::max();
        T ymin = std::numeric_limits<T>::max();
        T ymax = -std::numeric_limits<T>::max();

        for (int i = 0; i < N; ++i) {
            const T dx = delta[2 * i];
            const T dy = delta[2 * i + 1];
            maxd2 = std::max(maxd2, dx * dx + dy * dy);

            const T x = Y[2 * i];
            const T y = Y[2 * i + 1];
            xmin = std::min(xmin, x);
            xmax = std::max(xmax, x);
            ymin = std::min(ymin, y);
            ymax = std::max(ymax, y);
        }

        const T maxd = std::sqrt(std::max(maxd2, std::numeric_limits<T>::epsilon()));
        const T bbox = std::max(std::max(xmax - xmin, ymax - ymin), T(1e-6));
        h = std::max(T(1e-3) * bbox / maxd, T(1e-5));

        PARALLEL_FOR(nt, N, {
            const int i = loop_i;
            Ytmp[2 * i]     = Y[2 * i]     + h * delta[2 * i];
            Ytmp[2 * i + 1] = Y[2 * i + 1] + h * delta[2 * i + 1];
        });

        const int err = compute_repulsive_fd_dispatch<T>(
            repulsive_method, bh, fft, Ytmp, N, Grep1, p, nt
        );

        if (err < 0) {
            alpha_out = T(0);
            info.h = h;
            info.qd = T(0);
            info.dTHd = T(1e18);
            return info;
        }

        const T ih = T(1) / h;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+:qd) num_threads(nt)
#endif
        for (int i = 0; i < N; ++i) {
            qd +=
                delta[2 * i]     * (Grep1[2 * i]     - Grep0[2 * i])     * ih +
                delta[2 * i + 1] * (Grep1[2 * i + 1] - Grep0[2 * i + 1]) * ih;
        }
    }

    info.qd = qd;
    info.h = h;

    const T dnorm2 = par_dot<T>(delta, delta, n2, nt);
    info.dTHd = qs + qd + static_cast<T>(p.mu) * dnorm2;

    const T den = std::max(info.dTHd, T(1e-18));
    alpha_out =
        (std::isfinite(static_cast<double>(info.gTd)) &&
         std::isfinite(static_cast<double>(den)) &&
         den > T(0))
        ? std::clamp(-info.gTd / den, T(0), static_cast<T>(p.alpha_max))
        : T(0);

    return info;
}

template <typename T>
static int umap_sparse_newton_2d_impl(
    const int* ei_in,
    const int* ej_in,
    const T* wt_in,
    int ne,
    int N,
    T* Y,
    int max_iter,
    const UMAPParams& params,
    int repulsive_method,
    unsigned int nthreads_u,
    int fft_nterms,
    T fft_intervals_per_integer,
    int fft_min_num_intervals,
    bool verbose
) {
    enum {
        S_PREP, S_STRUCT, S_REP, S_ATT, S_GRAD, S_PREC, S_RHS, S_PCG,
        S_CLIP, S_STEP, S_UPD, S_PRINT, S__N
    };

    static const char* SN[] = {
        "prep", "build_struct", "repulsive", "attractive", "grad_combine",
        "prec+alpha", "build_rhs", "pcg_solve", "clip_delta",
        "stepsize", "update_Y", "print"
    };

    std::vector<StepStatsT<T>> stats(static_cast<size_t>(S__N));
    const int nt = std::max(1, static_cast<int>(nthreads_u));

    UMAPPersistentGraphT<T> G_attr;
    UMAPPersistentGraphT<T> G_cg;
    std::vector<T> grad_att;
    std::vector<T> Grep;
    std::vector<T> Grep1;
    std::vector<T> grad;
    std::vector<T> b_vec;
    std::vector<T> delta;
    std::vector<T> Ytmp;
    UMAPPCGWorkspaceT<T> pcg_ws;

    std::unique_ptr<UMAPBHCache2D<T>> bh;
    std::unique_ptr<UMAPRepFftCache2D<T>> fft;

    {
        ScopedTimerT<T> _t(stats[static_cast<size_t>(S_PREP)]);

        std::vector<int> ei(static_cast<size_t>(ne));
        std::vector<int> ej(static_cast<size_t>(ne));
        std::vector<T> wt(static_cast<size_t>(ne));
        for (int k = 0; k < ne; ++k) {
            ei[static_cast<size_t>(k)] = ei_in[k];
            ej[static_cast<size_t>(k)] = ej_in[k];
            wt[static_cast<size_t>(k)] = wt_in[k];
        }

        {
            ScopedTimerT<T> _t2(stats[static_cast<size_t>(S_STRUCT)]);
            pg_build_structure_from_edges<T>(G_attr, N, ei, ej, wt);

            std::vector<int> eiC;
            std::vector<int> ejC;
            std::vector<T> wtC;
            build_topkcg_edges<T>(G_attr, params.Kcg, eiC, ejC, wtC);
            pg_build_structure_from_edges<T>(G_cg, N, eiC, ejC, wtC);
        }

        grad_att.assign(static_cast<size_t>(2 * N), T(0));
        Grep.assign(static_cast<size_t>(2 * N), T(0));
        Grep1.assign(static_cast<size_t>(2 * N), T(0));
        grad.assign(static_cast<size_t>(2 * N), T(0));
        b_vec.assign(static_cast<size_t>(2 * N), T(0));
        delta.assign(static_cast<size_t>(2 * N), T(0));
        Ytmp.assign(static_cast<size_t>(2 * N), T(0));

        pcg_ws.init(N);

        if (repulsive_method == 1) {
            bh.reset(new UMAPBHCache2D<T>(N, nthreads_u, params));
        }
        if (repulsive_method == 2) {
            fft.reset(new UMAPRepFftCache2D<T>(
                N,
                fft_nterms,
                fft_intervals_per_integer,
                fft_min_num_intervals,
                nthreads_u,
                static_cast<T>(params.a),
                static_cast<T>(params.b),
                static_cast<T>(params.eps0),
                static_cast<T>(params.d2_floor)
            ));
        }

        zeroMean<T>(Y, N, 2, nt);
        for (int i = 0; i < 2 * N; ++i) Y[i] *= T(1e-2);

        if (verbose) {
            std::printf(
                "[UMAP-SN] N=%d ne=%d a=%.4f b=%.4f gamma=%.2e mu=%.2e method=%d nt=%d\n",
                N, ne, params.a, params.b, params.gamma, params.mu, repulsive_method, nt
            );
            std::printf("[UMAP-SN] attr edges=%d  CG edges=%d\n", G_attr.ne, G_cg.ne);
            std::fflush(stdout);
        }
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        T alpha = T(0);
        UMAPLineSearchInfoT<T> lsinfo;

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_REP)]);
            const int err = compute_repulsive_dispatch<T>(
                repulsive_method, bh.get(), fft.get(), Y, N, Grep.data(), params, nt
            );
            if (err < 0) return err;
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_ATT)]);
            update_sq<T>(G_attr, Y, nt);
            attractive_grad_rowwise<T>(Y, N, grad_att.data(), G_attr, params, nt);
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_GRAD)]);
            PARALLEL_FOR(nt, 2 * N, {
                grad[static_cast<size_t>(loop_i)] =
                    grad_att[static_cast<size_t>(loop_i)] +
                    Grep[static_cast<size_t>(loop_i)];
            });
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_PREC)]);
            update_sq<T>(G_cg, Y, nt);
            build_prec_and_alpha<T>(G_cg, params);
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_RHS)]);
            PARALLEL_FOR(nt, 2 * N, {
                b_vec[static_cast<size_t>(loop_i)] = -grad[static_cast<size_t>(loop_i)];
            });
            project_out_translation<T>(b_vec.data(), N, nt);
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_PCG)]);
            if (iter == 0) std::fill(delta.begin(), delta.end(), T(0));

            pcg_solve<T>(
                G_cg,
                static_cast<T>(params.mu),
                N,
                b_vec.data(),
                delta.data(),
                static_cast<T>(params.cg_reltol),
                params.cg_maxit,
                !(params.warm_start && iter > 0),
                nt,
                pcg_ws
            );
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_CLIP)]);
            project_out_translation<T>(delta.data(), N, nt);
            clip_delta<T>(
                delta.data(),
                N,
                static_cast<T>(params.clip_q),
                static_cast<T>(params.clip_mult),
                nt
            );
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_STEP)]);
            lsinfo = umap_linesearch_fd<T>(
                grad.data(),
                delta.data(),
                G_attr,
                Y,
                Grep.data(),
                Grep1.data(),
                Ytmp.data(),
                params,
                repulsive_method,
                bh.get(),
                fft.get(),
                nt,
                alpha
            );
        }

        {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_UPD)]);
            PARALLEL_FOR(nt, 2 * N, {
                Y[static_cast<size_t>(loop_i)] += alpha * delta[static_cast<size_t>(loop_i)];
            });
            zeroMean<T>(Y, N, 2, nt);
        }

        if (verbose && (iter % params.print_freq == 0 || iter == max_iter - 1)) {
            ScopedTimerT<T> _t(stats[static_cast<size_t>(S_PRINT)]);

            double obj = 0.0;
            for (int k = 0; k < G_attr.ne; ++k) {
                const double q = static_cast<double>(umap_q<T>(
                    G_attr.sq[static_cast<size_t>(k)],
                    static_cast<T>(params.a),
                    static_cast<T>(params.b),
                    static_cast<T>(params.d2_floor)
                ));
                const double qc = std::clamp(q, 1e-12, 1.0 - 1e-12);
                const double w = static_cast<double>(G_attr.wt[static_cast<size_t>(k)]);
                obj -= w * std::log(qc) + (1.0 - w) * std::log(1.0 - qc);
            }

            double ginf = 0.0;
            for (int i = 0; i < 2 * N; ++i) {
                ginf = std::max(ginf, std::abs(static_cast<double>(grad[static_cast<size_t>(i)])));
            }

            std::printf(
                "it=%4d CE=%.6f |g|=%.2e alpha=%.2e gTd=%.2e dTHd=%.2e (qs=%.1e qd=%.1e h=%.1e)\n",
                iter + 1,
                obj,
                ginf,
                static_cast<double>(alpha),
                static_cast<double>(lsinfo.gTd),
                static_cast<double>(lsinfo.dTHd),
                static_cast<double>(lsinfo.qs),
                static_cast<double>(lsinfo.qd),
                static_cast<double>(lsinfo.h)
            );
            std::fflush(stdout);
        }
    }

    std::printf("\n---- UMAP-SN step timing (%d iters, nt=%d) ----\n", max_iter, nt);
    double total = 0.0;
    for (int s = 0; s < S__N; ++s) total += stats[static_cast<size_t>(s)].sum_ms;

    for (int s = 0; s < S__N; ++s) {
        std::printf(
            "  %-15s  avg=%7.2f ms  max=%7.2f ms  sum=%8.1f ms  (%4.1f%%)\n",
            SN[static_cast<size_t>(s)],
            stats[static_cast<size_t>(s)].avg(),
            stats[static_cast<size_t>(s)].max_ms,
            stats[static_cast<size_t>(s)].sum_ms,
            total > 0.0 ? 100.0 * stats[static_cast<size_t>(s)].sum_ms / total : 0.0
        );
    }
    std::printf("  ALL             total=%8.1f ms\n", total);
    std::fflush(stdout);

    return 0;
}

// public double overload
int umap_sparse_newton_2d(
    const int* ei,
    const int* ej,
    const double* wt,
    int ne,
    int N,
    double* Y,
    int max_iter,
    const UMAPParams& params,
    int repulsive_method,
    unsigned int nthreads,
    int fft_nterms,
    double fft_intervals_per_integer,
    int fft_min_num_intervals,
    bool verbose
) {
    return umap_sparse_newton_2d_impl<double>(
        ei,
        ej,
        wt,
        ne,
        N,
        Y,
        max_iter,
        params,
        repulsive_method,
        nthreads,
        fft_nterms,
        fft_intervals_per_integer,
        fft_min_num_intervals,
        verbose
    );
}

// public float overload
int umap_sparse_newton_2d(
    const int* ei,
    const int* ej,
    const float* wt,
    int ne,
    int N,
    float* Y,
    int max_iter,
    const UMAPParams& params,
    int repulsive_method,
    unsigned int nthreads,
    int fft_nterms,
    float fft_intervals_per_integer,
    int fft_min_num_intervals,
    bool verbose
) {
    return umap_sparse_newton_2d_impl<float>(
        ei,
        ej,
        wt,
        ne,
        N,
        Y,
        max_iter,
        params,
        repulsive_method,
        nthreads,
        fft_nterms,
        fft_intervals_per_integer,
        fft_min_num_intervals,
        verbose
    );
}
