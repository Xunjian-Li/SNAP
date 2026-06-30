// // File: deps/repfft_api.cpp
// #include "repfft_api.h"
// #include "nbodyfft.h"

// #include <algorithm>
// #include <cmath>
// #include <complex>
// #include <cstdio>
// #include <cstdlib>
// #include <cstring>
// #include <limits>
// #include <type_traits>
// #include <vector>

// namespace {

// template <typename T>
// struct RepFftKernelParamsT;

// template <>
// struct RepFftKernelParamsT<double> {
//     using type = repfft_kernel_params_t;
// };

// template <>
// struct RepFftKernelParamsT<float> {
//     using type = repfft_kernel_params_f_t;
// };

// template <typename T>
// struct RepFftCacheT {
//     int nip = 3;
//     T intervals_per_integer = T(1);
//     int min_num_intervals = 50;
//     unsigned int nthreads = 1;

//     typename RepFftKernelParamsT<T>::type kernel{};
//     bool has_grid = false;
//     T min_coord = T(0);
//     T max_coord = T(0);
//     int n_boxes_per_dim = 0;

//     typename RepFftKernelParamsT<T>::type built_kernel{};

//     std::vector<T> box_lower_bounds;
//     std::vector<T> box_upper_bounds;
//     std::vector<T> y_tilde_spacings;
//     std::vector<T> x_tilde;
//     std::vector<T> y_tilde;
//     std::vector<std::complex<T>> fft_kernel_tilde;
// };

// template <typename T>
// static typename RepFftKernelParamsT<T>::type& active_kernel() {
//     static typename RepFftKernelParamsT<T>::type k{};
//     return k;
// }

// template <typename T>
// static bool kernel_equal(
//     const typename RepFftKernelParamsT<T>::type& a,
//     const typename RepFftKernelParamsT<T>::type& b
// ) {
//     return a.kind     == b.kind &&
//            a.a        == b.a &&
//            a.b        == b.b &&
//            a.eps2     == b.eps2 &&
//            a.eps0     == b.eps0 &&
//            a.d2_floor == b.d2_floor;
// }

// static int choose_grid(int n_boxes_per_dim_raw) {
//     static const int allowed[20] = {
//         25, 36, 50, 55, 60, 65, 70, 75, 80, 85,
//         90, 96, 100, 110, 120, 130, 140, 150, 175, 200
//     };

//     if (n_boxes_per_dim_raw < allowed[19]) {
//         int k = 0;
//         while (allowed[k] < n_boxes_per_dim_raw) ++k;
//         return allowed[k];
//     }
//     return n_boxes_per_dim_raw;
// }

// template <typename T>
// static void compute_bbox(const T* Y, int N, T& mn, T& mx) {
//     mn = std::numeric_limits<T>::infinity();
//     mx = -std::numeric_limits<T>::infinity();

//     for (int i = 0; i < N; ++i) {
//         const T x = Y[2 * i];
//         const T y = Y[2 * i + 1];
//         mn = std::min(mn, std::min(x, y));
//         mx = std::max(mx, std::max(x, y));
//     }

//     if (!std::isfinite(mn) || !std::isfinite(mx)) {
//         mn = T(0);
//         mx = T(0);
//     }
// }

// template <typename T>
// static T env_value(const char* key, T def) {
//     const char* s = std::getenv(key);
//     if (!s || !*s) return def;
//     char* e = nullptr;
//     const double v = std::strtod(s, &e);
//     return (e && e != s) ? static_cast<T>(v) : def;
// }

// static repfft_kernel_kind_t parse_kernel_kind_from_env() {
//     const char* s = std::getenv("FASTTSNE_REP_KERNEL");
//     if (!s || !*s) return REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;

//     if (!std::strcmp(s, "tsne") || !std::strcmp(s, "TSNE") ||
//         !std::strcmp(s, "cauchy") || !std::strcmp(s, "CAUCHY")) {
//         return REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;
//     }
//     if (!std::strcmp(s, "umap") || !std::strcmp(s, "UMAP")) {
//         return REPFFT_KERNEL_UMAP_Q;
//     }
//     if (!std::strcmp(s, "custom") || !std::strcmp(s, "CUSTOM")) {
//         return REPFFT_KERNEL_CUSTOM;
//     }
//     return REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;
// }

// template <typename T>
// static T kernel_tsne_cauchy_squared(
//     T x1, T x2, T y1, T y2, T
// ) {
//     const T dx = x1 - y1;
//     const T dy = x2 - y2;
//     const T r2 = dx * dx + dy * dy;
//     return std::pow(T(1) + r2, T(-2));
// }

// template <typename T>
// static T kernel_umap_rep(
//     T x1, T x2, T y1, T y2, T
// ) {
//     const T dx = x1 - y1;
//     const T dy = x2 - y2;
//     const T r2 = dx * dx + dy * dy;

//     const auto& k = active_kernel<T>();
//     const T d2_floor = std::max(k.d2_floor, T(0));
//     const T eps0     = std::max(k.eps0, T(0));

//     const T sf = (r2 < d2_floor) ? d2_floor : r2;
//     const T q  = T(1) / (T(1) + k.a * std::pow(sf, k.b));
//     return q / (r2 + eps0);
// }

// template <typename T>
// static T kernel_dispatch_2d(
//     T x1, T x2, T y1, T y2, T df
// ) {
//     const auto& k = active_kernel<T>();
//     switch (k.kind) {
//         case REPFFT_KERNEL_TSNE_CAUCHY_SQUARED:
//             return kernel_tsne_cauchy_squared<T>(x1, x2, y1, y2, df);
//         case REPFFT_KERNEL_UMAP_Q:
//         case REPFFT_KERNEL_CUSTOM:
//             return kernel_umap_rep<T>(x1, x2, y1, y2, df);
//         default:
//             return kernel_tsne_cauchy_squared<T>(x1, x2, y1, y2, df);
//     }
// }

// template <typename T>
// static void potentials_to_gnum_z_tsne(
//     const T* Y,
//     int N,
//     const T* potentials,
//     int n_terms,
//     T* Gnum_out,
//     T& Z_out
// ) {
//     T sum_q = T(0);

//     for (int i = 0; i < N; ++i) {
//         const T x = Y[2 * i];
//         const T y = Y[2 * i + 1];

//         const T phi1 = potentials[i * n_terms + 0];
//         const T phi2 = potentials[i * n_terms + 1];
//         const T phi3 = potentials[i * n_terms + 2];
//         const T phi4 = potentials[i * n_terms + 3];

//         sum_q += (T(1) + x * x + y * y) * phi1 - T(2) * (x * phi2 + y * phi3) + phi4;
//     }

//     sum_q -= T(N);
//     Z_out = std::max(
//         sum_q,
//         std::is_same<T, float>::value ? T(1e-20f) : T(1e-300)
//     );

//     for (int i = 0; i < N; ++i) {
//         const T x = Y[2 * i];
//         const T y = Y[2 * i + 1];

//         const T phi1 = potentials[i * n_terms + 0];
//         const T phi2 = potentials[i * n_terms + 1];
//         const T phi3 = potentials[i * n_terms + 2];

//         Gnum_out[2 * i]     = x * phi1 - phi2;
//         Gnum_out[2 * i + 1] = y * phi1 - phi3;
//     }
// }

// template <typename T>
// static void potentials_to_gnum_only(
//     const T* Y,
//     int N,
//     const T* potentials,
//     int n_terms,
//     T* Gnum_out
// ) {
//     for (int i = 0; i < N; ++i) {
//         const T x = Y[2 * i];
//         const T y = Y[2 * i + 1];

//         const T phi1 = potentials[i * n_terms + 0];
//         const T phi2 = potentials[i * n_terms + 1];
//         const T phi3 = potentials[i * n_terms + 2];

//         Gnum_out[2 * i]     = x * phi1 - phi2;
//         Gnum_out[2 * i + 1] = y * phi1 - phi3;
//     }
// }

// template <typename T>
// static int rebuild_grid_if_needed(RepFftCacheT<T>& c, const T* Y, int N) {
//     T mn = T(0);
//     T mx = T(0);
//     compute_bbox(Y, N, mn, mx);

//     const T raw = std::floor(std::max(
//         static_cast<T>(c.min_num_intervals),
//         (mx - mn) / c.intervals_per_integer
//     ));
//     const int n_boxes_raw = static_cast<int>(raw);
//     const int nB = choose_grid(n_boxes_raw);

//     const bool need_rebuild =
//         (!c.has_grid) ||
//         (!kernel_equal<T>(c.kernel, c.built_kernel)) ||
//         (nB != c.n_boxes_per_dim) ||
//         (mn != c.min_coord) ||
//         (mx != c.max_coord);

//     if (!need_rebuild) return 0;

//     c.has_grid = true;
//     c.min_coord = mn;
//     c.max_coord = mx;
//     c.n_boxes_per_dim = nB;
//     c.built_kernel = c.kernel;

//     const int n_boxes = nB * nB;
//     const int nip1d = c.nip * nB;

//     c.box_lower_bounds.assign((size_t)(2 * n_boxes), T(0));
//     c.box_upper_bounds.assign((size_t)(2 * n_boxes), T(0));
//     c.y_tilde_spacings.assign((size_t)c.nip, T(0));
//     c.x_tilde.assign((size_t)nip1d, T(0));
//     c.y_tilde.assign((size_t)nip1d, T(0));
//     c.fft_kernel_tilde.assign(
//         (size_t)(2 * nip1d) * (size_t)(2 * nip1d),
//         std::complex<T>(T(0), T(0))
//     );

//     active_kernel<T>() = c.kernel;

//     precompute_2d<T>(
//         mx, mn, mx, mn, nB, c.nip,
//         &kernel_dispatch_2d<T>,
//         c.box_lower_bounds.data(),
//         c.box_upper_bounds.data(),
//         c.y_tilde_spacings.data(),
//         c.x_tilde.data(),
//         c.y_tilde.data(),
//         c.fft_kernel_tilde.data(),
//         T(1)
//     );

//     return 0;
// }

// template <typename T>
// static int repulsive_full_impl(
//     RepFftCacheT<T>* c,
//     const T* Y,
//     int N,
//     T* Gnum_out,
//     T* Z_out,
//     int compute_Z
// ) {
//     if (!c || !Y || !Gnum_out) return -1;
//     if (compute_Z && !Z_out) return -1;

//     if (compute_Z && c->kernel.kind != REPFFT_KERNEL_TSNE_CAUCHY_SQUARED) {
//         std::fprintf(
//             stderr,
//             "[repfft] compute_Z=1 only valid for REPFFT_KERNEL_TSNE_CAUCHY_SQUARED.\n"
//         );
//         std::fflush(stderr);
//         return -3;
//     }

//     const int rc = rebuild_grid_if_needed(*c, Y, N);
//     if (rc != 0) return rc;

//     const int n_terms = compute_Z ? 4 : 3;

//     std::vector<T> xs((size_t)N);
//     std::vector<T> ys((size_t)N);
//     for (int i = 0; i < N; ++i) {
//         xs[(size_t)i] = Y[2 * i];
//         ys[(size_t)i] = Y[2 * i + 1];
//     }

//     std::vector<T> charges((size_t)N * (size_t)n_terms, T(0));
//     std::vector<T> potentials((size_t)N * (size_t)n_terms, T(0));

//     for (int i = 0; i < N; ++i) {
//         const T x = xs[(size_t)i];
//         const T y = ys[(size_t)i];

//         charges[(size_t)i * (size_t)n_terms + 0] = T(1);
//         charges[(size_t)i * (size_t)n_terms + 1] = x;
//         charges[(size_t)i * (size_t)n_terms + 2] = y;
//         if (compute_Z) {
//             charges[(size_t)i * (size_t)n_terms + 3] = x * x + y * y;
//         }
//     }

//     n_body_fft_2d<T>(
//         N,
//         n_terms,
//         xs.data(),
//         ys.data(),
//         charges.data(),
//         c->n_boxes_per_dim,
//         c->nip,
//         c->box_lower_bounds.data(),
//         c->box_upper_bounds.data(),
//         c->y_tilde_spacings.data(),
//         c->fft_kernel_tilde.data(),
//         potentials.data(),
//         c->nthreads
//     );

//     if (compute_Z) {
//         T Z = T(0);
//         potentials_to_gnum_z_tsne(Y, N, potentials.data(), n_terms, Gnum_out, Z);
//         *Z_out = Z;
//     } else {
//         potentials_to_gnum_only(Y, N, potentials.data(), n_terms, Gnum_out);
//     }

//     return 0;
// }

// template <typename T>
// static int repulsive_fixedgrid_impl(
//     RepFftCacheT<T>* c,
//     const T* Y,
//     int N,
//     T* Gnum_out
// ) {
//     if (!c || !Y || !Gnum_out) return -1;
//     if (!c->has_grid) return -2;

//     const int n_terms = 3;

//     std::vector<T> xs((size_t)N);
//     std::vector<T> ys((size_t)N);
//     for (int i = 0; i < N; ++i) {
//         xs[(size_t)i] = Y[2 * i];
//         ys[(size_t)i] = Y[2 * i + 1];
//     }

//     std::vector<T> charges((size_t)N * (size_t)n_terms, T(0));
//     std::vector<T> potentials((size_t)N * (size_t)n_terms, T(0));

//     for (int i = 0; i < N; ++i) {
//         const T x = xs[(size_t)i];
//         const T y = ys[(size_t)i];
//         charges[(size_t)i * (size_t)n_terms + 0] = T(1);
//         charges[(size_t)i * (size_t)n_terms + 1] = x;
//         charges[(size_t)i * (size_t)n_terms + 2] = y;
//     }

//     n_body_fft_2d<T>(
//         N,
//         n_terms,
//         xs.data(),
//         ys.data(),
//         charges.data(),
//         c->n_boxes_per_dim,
//         c->nip,
//         c->box_lower_bounds.data(),
//         c->box_upper_bounds.data(),
//         c->y_tilde_spacings.data(),
//         c->fft_kernel_tilde.data(),
//         potentials.data(),
//         c->nthreads
//     );

//     potentials_to_gnum_only(Y, N, potentials.data(), n_terms, Gnum_out);
//     return 0;
// }

// template <typename T>
// static typename RepFftKernelParamsT<T>::type make_default_kernel() {
//     typename RepFftKernelParamsT<T>::type k{};
//     k.kind     = parse_kernel_kind_from_env();
//     k.a        = env_value<T>("FASTTSNE_REP_A", T(1));
//     k.b        = env_value<T>("FASTTSNE_REP_B", T(1));
//     k.eps2     = env_value<T>(
//         "FASTTSNE_REP_EPS2",
//         std::is_same<T, float>::value ? T(1e-6f) : T(1e-12)
//     );
//     k.eps0     = env_value<T>("FASTTSNE_REP_EPS0", k.eps2);
//     k.d2_floor = env_value<T>("FASTTSNE_REP_D2_FLOOR", k.eps2);
//     return k;
// }

// } // namespace

// extern "C" {

// repfft_handle repfft_create(
//     int nip,
//     double intervals_per_integer,
//     int min_num_intervals,
//     unsigned int nthreads
// ) {
//     return repfft_create_ex(
//         nip,
//         intervals_per_integer,
//         min_num_intervals,
//         nthreads,
//         make_default_kernel<double>()
//     );
// }

// repfft_handle repfft_create_ex(
//     int nip,
//     double intervals_per_integer,
//     int min_num_intervals,
//     unsigned int nthreads,
//     repfft_kernel_params_t kernel
// ) {
//     auto* c = new RepFftCacheT<double>();
//     c->nip = nip;
//     c->intervals_per_integer = intervals_per_integer;
//     c->min_num_intervals = min_num_intervals;
//     c->nthreads = nthreads;
//     c->kernel = kernel;
//     c->built_kernel = kernel;
//     c->has_grid = false;
//     return reinterpret_cast<repfft_handle>(c);
// }

// void repfft_free(repfft_handle h) {
//     delete reinterpret_cast<RepFftCacheT<double>*>(h);
// }

// int repfft_set_kernel(repfft_handle h, repfft_kernel_params_t kernel) {
//     auto* c = reinterpret_cast<RepFftCacheT<double>*>(h);
//     if (!c) return -1;
//     c->kernel = kernel;
//     return 0;
// }

// int repfft_repulsive_full(
//     repfft_handle h,
//     const double* Y,
//     int N,
//     double* Gnum_out,
//     double* Z_out,
//     int compute_Z
// ) {
//     return repulsive_full_impl<double>(
//         reinterpret_cast<RepFftCacheT<double>*>(h),
//         Y,
//         N,
//         Gnum_out,
//         Z_out,
//         compute_Z
//     );
// }

// int repfft_repulsive_fixedgrid(
//     repfft_handle h,
//     const double* Y,
//     int N,
//     double* Gnum_out
// ) {
//     return repulsive_fixedgrid_impl<double>(
//         reinterpret_cast<RepFftCacheT<double>*>(h),
//         Y,
//         N,
//         Gnum_out
//     );
// }

// repfft_handle_f repfft_create_f(
//     int nip,
//     float intervals_per_integer,
//     int min_num_intervals,
//     unsigned int nthreads
// ) {
//     return repfft_create_ex_f(
//         nip,
//         intervals_per_integer,
//         min_num_intervals,
//         nthreads,
//         make_default_kernel<float>()
//     );
// }

// repfft_handle_f repfft_create_ex_f(
//     int nip,
//     float intervals_per_integer,
//     int min_num_intervals,
//     unsigned int nthreads,
//     repfft_kernel_params_f_t kernel
// ) {
//     auto* c = new RepFftCacheT<float>();
//     c->nip = nip;
//     c->intervals_per_integer = intervals_per_integer;
//     c->min_num_intervals = min_num_intervals;
//     c->nthreads = nthreads;
//     c->kernel = kernel;
//     c->built_kernel = kernel;
//     c->has_grid = false;
//     return reinterpret_cast<repfft_handle_f>(c);
// }

// void repfft_free_f(repfft_handle_f h) {
//     delete reinterpret_cast<RepFftCacheT<float>*>(h);
// }

// int repfft_set_kernel_f(repfft_handle_f h, repfft_kernel_params_f_t kernel) {
//     auto* c = reinterpret_cast<RepFftCacheT<float>*>(h);
//     if (!c) return -1;
//     c->kernel = kernel;
//     return 0;
// }

// int repfft_repulsive_full_f(
//     repfft_handle_f h,
//     const float* Y,
//     int N,
//     float* Gnum_out,
//     float* Z_out,
//     int compute_Z
// ) {
//     return repulsive_full_impl<float>(
//         reinterpret_cast<RepFftCacheT<float>*>(h),
//         Y,
//         N,
//         Gnum_out,
//         Z_out,
//         compute_Z
//     );
// }

// int repfft_repulsive_fixedgrid_f(
//     repfft_handle_f h,
//     const float* Y,
//     int N,
//     float* Gnum_out
// ) {
//     return repulsive_fixedgrid_impl<float>(
//         reinterpret_cast<RepFftCacheT<float>*>(h),
//         Y,
//         N,
//         Gnum_out
//     );
// }

// } // extern "C"



// file: deps/repfft_api.cpp
#include "repfft_api.h"
#include "nbodyfft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
struct RepFftCacheT {
    int nip = 3;
    T intervals_per_integer = T(1);
    int min_num_intervals = 50;
    unsigned int nthreads = 1;

    repfft_kernel_params_templ<T> kernel{};
    bool has_grid = false;
    T min_coord = T(0);
    T max_coord = T(0);
    int n_boxes_per_dim = 0;

    repfft_kernel_params_templ<T> built_kernel{};

    std::vector<T> box_lower_bounds;
    std::vector<T> box_upper_bounds;
    std::vector<T> y_tilde_spacings;
    std::vector<T> x_tilde;
    std::vector<T> y_tilde;
    std::vector<std::complex<T>> fft_kernel_tilde;
};

template <typename T>
static repfft_kernel_params_templ<T>& active_kernel() {
    static repfft_kernel_params_templ<T> k{};
    return k;
}

template <typename T>
static bool kernel_equal(
    const repfft_kernel_params_templ<T>& a,
    const repfft_kernel_params_templ<T>& b
) {
    return a.kind == b.kind &&
           a.a == b.a &&
           a.b == b.b &&
           a.eps2 == b.eps2 &&
           a.eps0 == b.eps0 &&
           a.d2_floor == b.d2_floor;
}

static int choose_grid(int n_boxes_per_dim_raw) {
    static const int allowed[20] = {
        25, 36, 50, 55, 60, 65, 70, 75, 80, 85,
        90, 96, 100, 110, 120, 130, 140, 150, 175, 200
    };

    if (n_boxes_per_dim_raw < allowed[19]) {
        int k = 0;
        while (allowed[k] < n_boxes_per_dim_raw) ++k;
        return allowed[k];
    }
    return n_boxes_per_dim_raw;
}

template <typename T>
static void compute_bbox(const T* Y, int N, T& mn, T& mx) {
    mn = std::numeric_limits<T>::infinity();
    mx = -std::numeric_limits<T>::infinity();

    for (int i = 0; i < N; ++i) {
        const T x = Y[2 * i];
        const T y = Y[2 * i + 1];
        mn = std::min(mn, std::min(x, y));
        mx = std::max(mx, std::max(x, y));
    }

    if (!std::isfinite(static_cast<double>(mn)) || !std::isfinite(static_cast<double>(mx))) {
        mn = T(0);
        mx = T(0);
    }
}

template <typename T>
static T env_value(const char* key, T def) {
    const char* s = std::getenv(key);
    if (!s || !*s) return def;

    char* e = nullptr;
    const double v = std::strtod(s, &e);
    return (e && e != s) ? static_cast<T>(v) : def;
}

static repfft_kernel_kind_t parse_kernel_kind_from_env() {
    const char* s = std::getenv("FASTTSNE_REP_KERNEL");
    if (!s || !*s) return REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;

    if (!std::strcmp(s, "tsne") || !std::strcmp(s, "TSNE") ||
        !std::strcmp(s, "cauchy") || !std::strcmp(s, "CAUCHY")) {
        return REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;
    }
    if (!std::strcmp(s, "umap") || !std::strcmp(s, "UMAP")) {
        return REPFFT_KERNEL_UMAP_Q;
    }
    if (!std::strcmp(s, "custom") || !std::strcmp(s, "CUSTOM")) {
        return REPFFT_KERNEL_CUSTOM;
    }
    return REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;
}

template <typename T>
static T kernel_tsne_cauchy_squared(T x1, T x2, T y1, T y2, T) {
    const T dx = x1 - y1;
    const T dy = x2 - y2;
    const T r2 = dx * dx + dy * dy;
    return std::pow(T(1) + r2, T(-2));
}

template <typename T>
static T kernel_umap_rep(T x1, T x2, T y1, T y2, T) {
    const T dx = x1 - y1;
    const T dy = x2 - y2;
    const T r2 = dx * dx + dy * dy;

    const auto& k = active_kernel<T>();
    const T d2_floor = std::max(k.d2_floor, T(0));
    const T eps0 = std::max(k.eps0, T(0));

    const T sf = (r2 < d2_floor) ? d2_floor : r2;
    const T q = T(1) / (T(1) + k.a * std::pow(sf, k.b));
    return q / (r2 + eps0);
}

template <typename T>
static T kernel_dispatch_2d(T x1, T x2, T y1, T y2, T df) {
    const auto& k = active_kernel<T>();
    switch (k.kind) {
        case REPFFT_KERNEL_TSNE_CAUCHY_SQUARED:
            return kernel_tsne_cauchy_squared<T>(x1, x2, y1, y2, df);
        case REPFFT_KERNEL_UMAP_Q:
        case REPFFT_KERNEL_CUSTOM:
            return kernel_umap_rep<T>(x1, x2, y1, y2, df);
        default:
            return kernel_tsne_cauchy_squared<T>(x1, x2, y1, y2, df);
    }
}

template <typename T>
static void potentials_to_gnum_z_tsne(
    const T* Y,
    int N,
    const T* potentials,
    int n_terms,
    T* Gnum_out,
    T& Z_out
) {
    T sum_q = T(0);

    for (int i = 0; i < N; ++i) {
        const T x = Y[2 * i];
        const T y = Y[2 * i + 1];

        const T phi1 = potentials[i * n_terms + 0];
        const T phi2 = potentials[i * n_terms + 1];
        const T phi3 = potentials[i * n_terms + 2];
        const T phi4 = potentials[i * n_terms + 3];

        sum_q += (T(1) + x * x + y * y) * phi1 - T(2) * (x * phi2 + y * phi3) + phi4;
    }

    sum_q -= T(N);
    Z_out = std::max(sum_q, std::is_same_v<T, float> ? T(1e-20f) : T(1e-300));

    for (int i = 0; i < N; ++i) {
        const T x = Y[2 * i];
        const T y = Y[2 * i + 1];
        const T phi1 = potentials[i * n_terms + 0];
        const T phi2 = potentials[i * n_terms + 1];
        const T phi3 = potentials[i * n_terms + 2];

        Gnum_out[2 * i]     = x * phi1 - phi2;
        Gnum_out[2 * i + 1] = y * phi1 - phi3;
    }
}

template <typename T>
static void potentials_to_gnum_only(
    const T* Y,
    int N,
    const T* potentials,
    int n_terms,
    T* Gnum_out
) {
    for (int i = 0; i < N; ++i) {
        const T x = Y[2 * i];
        const T y = Y[2 * i + 1];
        const T phi1 = potentials[i * n_terms + 0];
        const T phi2 = potentials[i * n_terms + 1];
        const T phi3 = potentials[i * n_terms + 2];

        Gnum_out[2 * i]     = x * phi1 - phi2;
        Gnum_out[2 * i + 1] = y * phi1 - phi3;
    }
}

template <typename T>
static int rebuild_grid_if_needed(RepFftCacheT<T>& c, const T* Y, int N) {
    T mn = T(0);
    T mx = T(0);
    compute_bbox(Y, N, mn, mx);

    const T raw = std::floor(std::max(
        static_cast<T>(c.min_num_intervals),
        (mx - mn) / c.intervals_per_integer
    ));
    const int n_boxes_raw = static_cast<int>(raw);
    const int nB = choose_grid(n_boxes_raw);

    const bool need_rebuild =
        (!c.has_grid) ||
        (!kernel_equal<T>(c.kernel, c.built_kernel)) ||
        (nB != c.n_boxes_per_dim) ||
        (mn != c.min_coord) ||
        (mx != c.max_coord);

    if (!need_rebuild) return 0;

    c.has_grid = true;
    c.min_coord = mn;
    c.max_coord = mx;
    c.n_boxes_per_dim = nB;
    c.built_kernel = c.kernel;

    const int n_boxes = nB * nB;
    const int nip1d = c.nip * nB;

    c.box_lower_bounds.assign(static_cast<size_t>(2 * n_boxes), T(0));
    c.box_upper_bounds.assign(static_cast<size_t>(2 * n_boxes), T(0));
    c.y_tilde_spacings.assign(static_cast<size_t>(c.nip), T(0));
    c.x_tilde.assign(static_cast<size_t>(nip1d), T(0));
    c.y_tilde.assign(static_cast<size_t>(nip1d), T(0));
    c.fft_kernel_tilde.assign(
        static_cast<size_t>(2 * nip1d) * static_cast<size_t>(2 * nip1d),
        std::complex<T>(T(0), T(0))
    );

    active_kernel<T>() = c.kernel;

    precompute_2d<T>(
        mx, mn, mx, mn, nB, c.nip,
        &kernel_dispatch_2d<T>,
        c.box_lower_bounds.data(),
        c.box_upper_bounds.data(),
        c.y_tilde_spacings.data(),
        c.x_tilde.data(),
        c.y_tilde.data(),
        c.fft_kernel_tilde.data(),
        T(1)
    );

    return 0;
}

template <typename T>
static int repulsive_full_impl(
    RepFftCacheT<T>* c,
    const T* Y,
    int N,
    T* Gnum_out,
    T* Z_out,
    int compute_Z
) {
    if (!c || !Y || !Gnum_out) return -1;
    if (compute_Z && !Z_out) return -1;

    if (compute_Z && c->kernel.kind != REPFFT_KERNEL_TSNE_CAUCHY_SQUARED) {
        std::fprintf(stderr, "[repfft] compute_Z=1 only valid for TSNE kernel.\n");
        std::fflush(stderr);
        return -3;
    }

    const int rc = rebuild_grid_if_needed(*c, Y, N);
    if (rc != 0) return rc;

    const int n_terms = compute_Z ? 4 : 3;

    std::vector<T> xs(static_cast<size_t>(N));
    std::vector<T> ys(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xs[static_cast<size_t>(i)] = Y[2 * i];
        ys[static_cast<size_t>(i)] = Y[2 * i + 1];
    }

    std::vector<T> charges(static_cast<size_t>(N) * static_cast<size_t>(n_terms), T(0));
    std::vector<T> potentials(static_cast<size_t>(N) * static_cast<size_t>(n_terms), T(0));

    for (int i = 0; i < N; ++i) {
        const T x = xs[static_cast<size_t>(i)];
        const T y = ys[static_cast<size_t>(i)];

        charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 0] = T(1);
        charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 1] = x;
        charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 2] = y;
        if (compute_Z) {
            charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 3] = x * x + y * y;
        }
    }

    n_body_fft_2d<T>(
        N,
        n_terms,
        xs.data(),
        ys.data(),
        charges.data(),
        c->n_boxes_per_dim,
        c->nip,
        c->box_lower_bounds.data(),
        c->box_upper_bounds.data(),
        c->y_tilde_spacings.data(),
        c->fft_kernel_tilde.data(),
        potentials.data(),
        c->nthreads
    );

    if (compute_Z) {
        T Z = T(0);
        potentials_to_gnum_z_tsne<T>(Y, N, potentials.data(), n_terms, Gnum_out, Z);
        *Z_out = Z;
    } else {
        potentials_to_gnum_only<T>(Y, N, potentials.data(), n_terms, Gnum_out);
    }

    return 0;
}

template <typename T>
static int repulsive_fixedgrid_impl(
    RepFftCacheT<T>* c,
    const T* Y,
    int N,
    T* Gnum_out
) {
    if (!c || !Y || !Gnum_out) return -1;
    if (!c->has_grid) return -2;

    const int n_terms = 3;

    std::vector<T> xs(static_cast<size_t>(N));
    std::vector<T> ys(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xs[static_cast<size_t>(i)] = Y[2 * i];
        ys[static_cast<size_t>(i)] = Y[2 * i + 1];
    }

    std::vector<T> charges(static_cast<size_t>(N) * static_cast<size_t>(n_terms), T(0));
    std::vector<T> potentials(static_cast<size_t>(N) * static_cast<size_t>(n_terms), T(0));

    for (int i = 0; i < N; ++i) {
        const T x = xs[static_cast<size_t>(i)];
        const T y = ys[static_cast<size_t>(i)];
        charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 0] = T(1);
        charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 1] = x;
        charges[static_cast<size_t>(i) * static_cast<size_t>(n_terms) + 2] = y;
    }

    n_body_fft_2d<T>(
        N,
        n_terms,
        xs.data(),
        ys.data(),
        charges.data(),
        c->n_boxes_per_dim,
        c->nip,
        c->box_lower_bounds.data(),
        c->box_upper_bounds.data(),
        c->y_tilde_spacings.data(),
        c->fft_kernel_tilde.data(),
        potentials.data(),
        c->nthreads
    );

    potentials_to_gnum_only<T>(Y, N, potentials.data(), n_terms, Gnum_out);
    return 0;
}

template <typename T>
static repfft_kernel_params_templ<T> make_default_kernel() {
    repfft_kernel_params_templ<T> k{};
    k.kind = parse_kernel_kind_from_env();
    k.a = env_value<T>("FASTTSNE_REP_A", T(1));
    k.b = env_value<T>("FASTTSNE_REP_B", T(1));
    k.eps2 = env_value<T>(
        "FASTTSNE_REP_EPS2",
        std::is_same_v<T, float> ? T(1e-6f) : T(1e-12)
    );
    k.eps0 = env_value<T>("FASTTSNE_REP_EPS0", k.eps2);
    k.d2_floor = env_value<T>("FASTTSNE_REP_D2_FLOOR", k.eps2);
    return k;
}

} // namespace

template <typename T>
struct repfft_handle_templ {
    RepFftCacheT<T> cache;
};

template <typename T>
repfft_handle_t<T> repfft_create(
    int nip,
    T intervals_per_integer,
    int min_num_intervals,
    unsigned int nthreads
) {
    return repfft_create_ex<T>(
        nip,
        intervals_per_integer,
        min_num_intervals,
        nthreads,
        make_default_kernel<T>()
    );
}

template <typename T>
repfft_handle_t<T> repfft_create_ex(
    int nip,
    T intervals_per_integer,
    int min_num_intervals,
    unsigned int nthreads,
    repfft_kernel_params_templ<T> kernel
) {
    auto* h = new repfft_handle_templ<T>();
    auto& c = h->cache;
    c.nip = nip;
    c.intervals_per_integer = intervals_per_integer;
    c.min_num_intervals = min_num_intervals;
    c.nthreads = nthreads;
    c.kernel = kernel;
    c.built_kernel = kernel;
    c.has_grid = false;
    return h;
}

template <typename T>
void repfft_free(repfft_handle_t<T> h) {
    delete h;
}

template <typename T>
int repfft_set_kernel(repfft_handle_t<T> h, repfft_kernel_params_templ<T> kernel) {
    if (!h) return -1;
    h->cache.kernel = kernel;
    return 0;
}

template <typename T>
int repfft_repulsive_full(
    repfft_handle_t<T> h,
    const T* Y,
    int N,
    T* Gnum_out,
    T* Z_out,
    int compute_Z
) {
    if (!h) return -1;
    return repulsive_full_impl<T>(&h->cache, Y, N, Gnum_out, Z_out, compute_Z);
}

template <typename T>
int repfft_repulsive_fixedgrid(
    repfft_handle_t<T> h,
    const T* Y,
    int N,
    T* Gnum_out
) {
    if (!h) return -1;
    return repulsive_fixedgrid_impl<T>(&h->cache, Y, N, Gnum_out);
}


template repfft_handle_t<float> repfft_create<float>(int, float, int, unsigned int);
template repfft_handle_t<double> repfft_create<double>(int, double, int, unsigned int);

template repfft_handle_t<float> repfft_create_ex<float>(
    int, float, int, unsigned int, repfft_kernel_params_templ<float>
);
template repfft_handle_t<double> repfft_create_ex<double>(
    int, double, int, unsigned int, repfft_kernel_params_templ<double>
);

template void repfft_free<float>(repfft_handle_t<float>);
template void repfft_free<double>(repfft_handle_t<double>);

template int repfft_set_kernel<float>(
    repfft_handle_t<float>, repfft_kernel_params_templ<float>
);
template int repfft_set_kernel<double>(
    repfft_handle_t<double>, repfft_kernel_params_templ<double>
);

template int repfft_repulsive_full<float>(
    repfft_handle_t<float>, const float*, int, float*, float*, int
);
template int repfft_repulsive_full<double>(
    repfft_handle_t<double>, const double*, int, double*, double*, int
);

template int repfft_repulsive_fixedgrid<float>(
    repfft_handle_t<float>, const float*, int, float*
);
template int repfft_repulsive_fixedgrid<double>(
    repfft_handle_t<double>, const double*, int, double*
);
