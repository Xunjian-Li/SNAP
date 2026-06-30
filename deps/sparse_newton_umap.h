// #pragma once
// // sparse_newton_umap.h — Sparse Newton UMAP solver (2D)
// //
// // Repulsive backends: exact O(n²), Barnes-Hut O(n log n), FFT O(n + P² log P²)
// // Follows the same PersistentGraph / PCG / timing structure as sparse_newton.cpp

// #include <vector>
// #include <cstdint>

// struct UMAPParams {
//     double a          = 1.5769;   // fitted from (spread, min_dist)
//     double b          = 0.8951;
//     double gamma      = 1.0;      // repulsion strength
//     double eps0       = 1e-3;     // regularizer in denominator
//     double d2_floor   = 1e-12;    // floor for s^b computation
//     double mu         = 0.0;      // Tikhonov regularization
//     double alpha_max  = 10.0;     // max stepsize
//     double eps_fd     = 1e-3;     // FD epsilon for repulsive curvature
//     double frac_box   = 1e-3;     // adaptive FD bbox fraction
//     double cg_reltol  = 1e-2;
//     int    cg_maxit   = 50;
//     int    Kcg        = 10;       // CG graph sparsification
//     double clip_q     = 0.99;
//     double clip_mult  = 1.5;
//     double bh_theta   = 0.5;      // BH opening angle
//     bool   warm_start = true;
//     int    print_freq = 10;
// };

// // repulsive_method: 0=exact, 1=BH, 2=FFT
// int umap_sparse_newton_2d(
//     // edge list (undirected, upper-tri: ei[k] < ej[k])
//     const int* ei, const int* ej, const double* wt, int ne,
//     int N,
//     double* Y,           // N×2 embedding (row-major: Y[2*i], Y[2*i+1])
//     int max_iter,
//     const UMAPParams& params,
//     int repulsive_method, // 0=exact, 1=BH, 2=FFT
//     unsigned int nthreads,
//     // FFT params
//     int fft_nterms = 3,
//     double fft_intervals_per_integer = 1.0,
//     int fft_min_num_intervals = 50,
//     bool verbose = true
// );

// // Utility: fit (a,b) from (spread, min_dist)
// void umap_fit_ab(double spread, double min_dist, double& a, double& b);



// ==============================
// file: deps/sparse_newton_umap.h
// ==============================
#pragma once

#include <cstdint>
#include <vector>

struct UMAPParams {
    double a          = 1.5769;
    double b          = 0.8951;
    double gamma      = 1.0;
    double eps0       = 1e-3;
    double d2_floor   = 1e-12;
    double mu         = 0.0;
    double alpha_max  = 10.0;
    double eps_fd     = 1e-3;
    double frac_box   = 1e-3;
    double cg_reltol  = 1e-2;
    int    cg_maxit   = 50;
    int    Kcg        = 10;
    double clip_q     = 0.99;
    double clip_mult  = 1.5;
    double bh_theta   = 0.5;
    bool   warm_start = true;
    int    print_freq = 10;
};

// double overload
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
    int fft_nterms = 3,
    double fft_intervals_per_integer = 1.0,
    int fft_min_num_intervals = 50,
    bool verbose = true
);

// float overload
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
    int fft_nterms = 3,
    float fft_intervals_per_integer = 1.0f,
    int fft_min_num_intervals = 50,
    bool verbose = true
);

void umap_fit_ab(double spread, double min_dist, double& a, double& b);
