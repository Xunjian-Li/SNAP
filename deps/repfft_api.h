// // ============================================================================
// // file: deps/repfft_api.h
// // ============================================================================

// #pragma once

// #ifdef __cplusplus
// extern "C" {
// #endif

// typedef void* repfft_handle;

// typedef enum {
//     REPFFT_KERNEL_TSNE_CAUCHY_SQUARED = 0,
//     REPFFT_KERNEL_UMAP_Q = 1,
//     REPFFT_KERNEL_CUSTOM = 2
// } repfft_kernel_kind_t;

// typedef struct {
//     repfft_kernel_kind_t kind;
//     double a;
//     double b;

//     // For TSNE: may still be used as legacy eps2 if needed.
//     // For UMAP: keep for backward compatibility, but do not rely on it semantically.
//     double eps2;

//     // NEW: strict Julia-aligned UMAP parameters
//     double eps0;
//     double d2_floor;
// } repfft_kernel_params_t;

// repfft_handle repfft_create(
//     int nip,
//     double intervals_per_integer,
//     int min_num_intervals,
//     unsigned int nthreads
// );

// repfft_handle repfft_create_ex(
//     int nip,
//     double intervals_per_integer,
//     int min_num_intervals,
//     unsigned int nthreads,
//     repfft_kernel_params_t kernel
// );

// void repfft_free(repfft_handle h);

// int repfft_set_kernel(repfft_handle h, repfft_kernel_params_t kernel);

// int repfft_repulsive_full(
//     repfft_handle h,
//     const double* Y,
//     int N,
//     double* Gnum_out,
//     double* Z_out,
//     int compute_Z
// );

// int repfft_repulsive_fixedgrid(
//     repfft_handle h,
//     const double* Y,
//     int N,
//     double* Gnum_out
// );

// #ifdef __cplusplus
// }
// #endif



// ==============================
// file: deps/repfft_api.h
// ==============================
#pragma once

#include <type_traits>

enum repfft_kernel_kind_t {
    REPFFT_KERNEL_TSNE_CAUCHY_SQUARED = 0,
    REPFFT_KERNEL_UMAP_Q = 1,
    REPFFT_KERNEL_CUSTOM = 2
};

template <typename T>
struct repfft_kernel_params_templ {
    repfft_kernel_kind_t kind = REPFFT_KERNEL_TSNE_CAUCHY_SQUARED;
    T a = T(1);
    T b = T(1);
    T eps2 = T(1e-12);
    T eps0 = T(1e-12);
    T d2_floor = T(1e-12);
};

using repfft_kernel_params_t = repfft_kernel_params_templ<double>;
using repfft_kernel_params_f_t = repfft_kernel_params_templ<float>;

template <typename T>
struct repfft_handle_templ;

template <typename T>
using repfft_handle_t = repfft_handle_templ<T>*;

using repfft_handle = repfft_handle_t<double>;
using repfft_handle_f = repfft_handle_t<float>;

template <typename T>
repfft_handle_t<T> repfft_create(
    int nip,
    T intervals_per_integer,
    int min_num_intervals,
    unsigned int nthreads
);

template <typename T>
repfft_handle_t<T> repfft_create_ex(
    int nip,
    T intervals_per_integer,
    int min_num_intervals,
    unsigned int nthreads,
    repfft_kernel_params_templ<T> kernel
);

template <typename T>
void repfft_free(repfft_handle_t<T> h);

template <typename T>
int repfft_set_kernel(
    repfft_handle_t<T> h,
    repfft_kernel_params_templ<T> kernel
);

template <typename T>
int repfft_repulsive_full(
    repfft_handle_t<T> h,
    const T* Y,
    int N,
    T* Gnum_out,
    T* Z_out,
    int compute_Z
);

template <typename T>
int repfft_repulsive_fixedgrid(
    repfft_handle_t<T> h,
    const T* Y,
    int N,
    T* Gnum_out
);