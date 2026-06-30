// #include "winlibs/stdafx.h"

// #include "parallel_for.h"
// #include "time_code.h"
// #include "nbodyfft.h"

// // SNSNE/FIt-SNE/src/nbodyfft.cpp
// #include "nbodyfft.h"
// #include "parallel_for.h"

// #include <algorithm>
// #include <cassert>
// #include <cmath>
// #include <complex>
// #include <cstdio>
// #include <cstdlib>
// #include <cstring>

// #include <fftw3.h>

// // ---- FFTW thread diagnostics ----
// static int  g_fftw_threads_set = 1;
// static bool g_fftw_threads_inited = false;

// void fasttsne_fftw_init_threads_once(int nthreads) {
//     if (g_fftw_threads_inited) return;
//     g_fftw_threads_inited = true;

//     const int nt = std::max(1, nthreads);

// #if defined(FASTTSNE_USE_FFTW_THREADS)
//     fftw_init_threads();
//     fftw_plan_with_nthreads(nt);
//     g_fftw_threads_set = nt;
//     printf("[FFTW] threads=ON plan_with_nthreads=%d\n", nt);
// #else
//     g_fftw_threads_set = 1;
//     printf("[FFTW] threads=OFF (compile without -DFASTTSNE_USE_FFTW_THREADS)\n");
// #endif
// }


// void precompute_2d(double x_max, double x_min, double y_max, double y_min, int n_boxes, int n_interpolation_points,
//                    kernel_type_2d kernel, double *box_lower_bounds, double *box_upper_bounds, double *y_tilde_spacings,
//                    double *y_tilde, double *x_tilde, complex<double> *fft_kernel_tilde, double df ) {
//     /*
//      * Set up the boxes
//      */
//     int n_total_boxes = n_boxes * n_boxes;
//     double box_width = (x_max - x_min) / (double) n_boxes;

//     // Left and right bounds of each box, first the lower bounds in the x direction, then in the y direction
//     for (int i = 0; i < n_boxes; i++) {
//         for (int j = 0; j < n_boxes; j++) {
//             box_lower_bounds[i * n_boxes + j] = j * box_width + x_min;
//             box_upper_bounds[i * n_boxes + j] = (j + 1) * box_width + x_min;

//             box_lower_bounds[n_total_boxes + i * n_boxes + j] = i * box_width + y_min;
//             box_upper_bounds[n_total_boxes + i * n_boxes + j] = (i + 1) * box_width + y_min;
//         }
//     }

//     // Coordinates of each (equispaced) interpolation node for a single box
//     double h = 1 / (double) n_interpolation_points;
//     y_tilde_spacings[0] = h / 2;
//     for (int i = 1; i < n_interpolation_points; i++) {
//         y_tilde_spacings[i] = y_tilde_spacings[i - 1] + h;
//     }

//     // Coordinates of all the equispaced interpolation points
//     int n_interpolation_points_1d = n_interpolation_points * n_boxes;
//     int n_fft_coeffs = 2 * n_interpolation_points_1d;

//     h = h * box_width;
//     x_tilde[0] = x_min + h / 2;
//     y_tilde[0] = y_min + h / 2;
//     for (int i = 1; i < n_interpolation_points_1d; i++) {
//         x_tilde[i] = x_tilde[i - 1] + h;
//         y_tilde[i] = y_tilde[i - 1] + h;
//     }

//     /*
//      * Evaluate the kernel at the interpolation nodes and form the embedded generating kernel vector for a circulant
//      * matrix
//      */
//     auto *kernel_tilde = new double[n_fft_coeffs * n_fft_coeffs]();
//     for (int i = 0; i < n_interpolation_points_1d; i++) {
//         for (int j = 0; j < n_interpolation_points_1d; j++) {
//             double tmp = kernel(y_tilde[0], x_tilde[0], y_tilde[i], x_tilde[j],df );
//             kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
//             kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
//             kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
//             kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
//         }
//     }

//     // Precompute the FFT of the kernel generating matrix
//     fftw_plan p = fftw_plan_dft_r2c_2d(n_fft_coeffs, n_fft_coeffs, kernel_tilde,
//                                        reinterpret_cast<fftw_complex *>(fft_kernel_tilde), FFTW_ESTIMATE);
//     fftw_execute(p);

//     fftw_destroy_plan(p);
//     delete[] kernel_tilde;
// }


// void n_body_fft_2d(int N, int n_terms, double *xs, double *ys, double *chargesQij, int n_boxes,
//                    int n_interpolation_points, double *box_lower_bounds, double *box_upper_bounds,
//                    double *y_tilde_spacings, complex<double> *fft_kernel_tilde, double *potentialQij, unsigned int nthreads) {
//     int n_total_boxes = n_boxes * n_boxes;
//     int total_interpolation_points = n_total_boxes * n_interpolation_points * n_interpolation_points;

//     double coord_min = box_lower_bounds[0];
//     double box_width = box_upper_bounds[0] - box_lower_bounds[0];

//     auto *point_box_idx = new int[N];

//     // Determine which box each point belongs to
//     for (int i = 0; i < N; i++) {
//         auto x_idx = static_cast<int>((xs[i] - coord_min) / box_width);
//         auto y_idx = static_cast<int>((ys[i] - coord_min) / box_width);
//         // TODO: Figure out how on earth x_idx can be less than zero...
//         // It's probably something to do with the fact that we use the single lowest coord for both dims? Probably not
//         // this, more likely negative 0 if rounding errors
//         if (x_idx >= n_boxes) {
//             x_idx = n_boxes - 1;
//         } else if (x_idx < 0) {
//             x_idx = 0;
//         }

//         if (y_idx >= n_boxes) {
//             y_idx = n_boxes - 1;
//         } else if (y_idx < 0) {
//             y_idx = 0;
//         }
//         point_box_idx[i] = y_idx * n_boxes + x_idx;
//     }

//     // Compute the relative position of each point in its box in the interval [0, 1]
//     auto *x_in_box = new double[N];
//     auto *y_in_box = new double[N];
//     for (int i = 0; i < N; i++) {
//         int box_idx = point_box_idx[i];
//         double x_min = box_lower_bounds[box_idx];
//         double y_min = box_lower_bounds[n_total_boxes + box_idx];
//         x_in_box[i] = (xs[i] - x_min) / box_width;
//         y_in_box[i] = (ys[i] - y_min) / box_width;
//     }

//     INITIALIZE_TIME
//     START_TIME

//     /*
//      * Step 1: Interpolate kernel using Lagrange polynomials and compute the w coefficients
//      */
//     // Compute the interpolated values at each real point with each Lagrange polynomial in the `x` direction
//     auto *x_interpolated_values = new double[N * n_interpolation_points];
//     interpolate(n_interpolation_points, N, x_in_box, y_tilde_spacings, x_interpolated_values);
//     // Compute the interpolated values at each real point with each Lagrange polynomial in the `y` direction
//     auto *y_interpolated_values = new double[N * n_interpolation_points];
//     interpolate(n_interpolation_points, N, y_in_box, y_tilde_spacings, y_interpolated_values);

//     auto *w_coefficients = new double[total_interpolation_points * n_terms]();
//     for (int i = 0; i < N; i++) {
//         int box_idx = point_box_idx[i];
//         int box_j = box_idx / n_boxes;
//         int box_i = box_idx % n_boxes;
//         for (int interp_i = 0; interp_i < n_interpolation_points; interp_i++) {
//             for (int interp_j = 0; interp_j < n_interpolation_points; interp_j++) {
//                 // Compute the index of the point in the interpolation grid of points
//                 int idx = (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
//                           (box_j * n_interpolation_points) + interp_j;
//                 for (int d = 0; d < n_terms; d++) {
//                     w_coefficients[idx * n_terms + d] +=
//                             y_interpolated_values[interp_j * N + i] *
//                             x_interpolated_values[interp_i * N + i] *
//                             chargesQij[i * n_terms + d];
//                 }
//             }
//         }
//     }

//         END_TIME("Step 1");
//         START_TIME;
//     /*
//      * Step 2: Compute the values v_{m, n} at the equispaced nodes, multiply the kernel matrix with the coefficients w
//      */
//     auto *y_tilde_values = new double[total_interpolation_points * n_terms]();
//     int n_fft_coeffs_half = n_interpolation_points * n_boxes;
//     int n_fft_coeffs = 2 * n_interpolation_points * n_boxes;
//     auto *mpol_sort = new double[total_interpolation_points];

//     // FFT of fft_input
//     auto *fft_input = new double[n_fft_coeffs * n_fft_coeffs]();
//     auto *fft_w_coefficients = new complex<double>[n_fft_coeffs * (n_fft_coeffs / 2 + 1)];
//     auto *fft_output = new double[n_fft_coeffs * n_fft_coeffs]();

//     fftw_plan plan_dft, plan_idft;
//     plan_dft = fftw_plan_dft_r2c_2d(n_fft_coeffs, n_fft_coeffs, fft_input,
//                                     reinterpret_cast<fftw_complex *>(fft_w_coefficients), FFTW_ESTIMATE);
//     plan_idft = fftw_plan_dft_c2r_2d(n_fft_coeffs, n_fft_coeffs, reinterpret_cast<fftw_complex *>(fft_w_coefficients),
//                                      fft_output, FFTW_ESTIMATE);

//     for (int d = 0; d < n_terms; d++) {
//         for (int i = 0; i < total_interpolation_points; i++) {
//             mpol_sort[i] = w_coefficients[i * n_terms + d];
//         }

//         for (int i = 0; i < n_fft_coeffs_half; i++) {
//             for (int j = 0; j < n_fft_coeffs_half; j++) {
//                 fft_input[i * n_fft_coeffs + j] = mpol_sort[i * n_fft_coeffs_half + j];
//             }
//         }

//         fftw_execute(plan_dft);

//         // Take the Hadamard product of two complex vectors
//         for (int i = 0; i < n_fft_coeffs * (n_fft_coeffs / 2 + 1); i++) {
//             double x_ = fft_w_coefficients[i].real();
//             double y_ = fft_w_coefficients[i].imag();
//             double u_ = fft_kernel_tilde[i].real();
//             double v_ = fft_kernel_tilde[i].imag();
//             fft_w_coefficients[i].real(x_ * u_ - y_ * v_);
//             fft_w_coefficients[i].imag(x_ * v_ + y_ * u_);
//         }

//         // Invert the computed values at the interpolated nodes
//         fftw_execute(plan_idft);
//         for (int i = 0; i < n_fft_coeffs_half; i++) {
//             for (int j = 0; j < n_fft_coeffs_half; j++) {
//                 int row = n_fft_coeffs_half + i;
//                 int col = n_fft_coeffs_half + j;

//                 // FFTW doesn't perform IDFT normalization, so we have to do it ourselves. This is done by dividing
//                 // the result with the number of points in the input
//                 mpol_sort[i * n_fft_coeffs_half + j] = fft_output[row * n_fft_coeffs + col] /
//                                                        (double) (n_fft_coeffs * n_fft_coeffs);
//             }
//         }
//         for (int i = 0; i < n_fft_coeffs_half * n_fft_coeffs_half; i++) {
//             y_tilde_values[i * n_terms + d] = mpol_sort[i];
//         }
//     }

//     fftw_destroy_plan(plan_dft);
//     fftw_destroy_plan(plan_idft);
//     delete[] fft_w_coefficients;
//     delete[] fft_input;
//     delete[] fft_output;
//     delete[] mpol_sort;
//     END_TIME("FFT");
//     START_TIME
//     /*
//      * Step 3: Compute the potentials \tilde{\phi}
//      */
//     PARALLEL_FOR(nthreads,N, {
//         int box_idx = point_box_idx[loop_i];
//         int box_i = box_idx % n_boxes;
//         int box_j = box_idx / n_boxes;
//         for (int interp_i = 0; interp_i < n_interpolation_points; interp_i++) {
//             for (int interp_j = 0; interp_j < n_interpolation_points; interp_j++) {
//                 for (int d = 0; d < n_terms; d++) {
//                     // Compute the index of the point in the interpolation grid of points
//                     int idx = (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
//                               (box_j * n_interpolation_points) + interp_j;
//                     potentialQij[loop_i * n_terms + d] +=
//                             x_interpolated_values[interp_i * N + loop_i] *
//                             y_interpolated_values[interp_j * N + loop_i] *
//                             y_tilde_values[idx * n_terms + d];
//                 }
//             }
//         }
//     });
//     END_TIME("Step 3");
//     delete[] point_box_idx;
//     delete[] x_interpolated_values;
//     delete[] y_interpolated_values;
//     delete[] w_coefficients;
//     delete[] y_tilde_values;
//     delete[] x_in_box;
//     delete[] y_in_box;
// }


// void precompute(double y_min, double y_max, int n_boxes, int n_interpolation_points, kernel_type kernel,
//                 double *box_lower_bounds, double *box_upper_bounds, double *y_tilde_spacing, double *y_tilde,
//                 complex<double> *fft_kernel_vector, double df) {
//     /*
//      * Set up the boxes
//      */
//     double box_width = (y_max - y_min) / (double) n_boxes;
//     // Compute the left and right bounds of each box
//     for (int box_idx = 0; box_idx < n_boxes; box_idx++) {
//         box_lower_bounds[box_idx] = box_idx * box_width + y_min;
//         box_upper_bounds[box_idx] = (box_idx + 1) * box_width + y_min;
//     }

//     int total_interpolation_points = n_interpolation_points * n_boxes;
//     // Coordinates of each equispaced interpolation point for a single box. This equally spaces them between [0, 1]
//     // with equal space between the points and half that space between the boundary point and the closest boundary point
//     // e.g. [0.1, 0.3, 0.5, 0.7, 0.9] with spacings [0.1, 0.2, 0.2, 0.2, 0.2, 0.1], respectively. This ensures that the
//     // nodes will still be equispaced across box boundaries
//     double h = 1 / (double) n_interpolation_points;
//     y_tilde_spacing[0] = h / 2;
//     for (int i = 1; i < n_interpolation_points; i++) {
//         y_tilde_spacing[i] = y_tilde_spacing[i - 1] + h;
//     }

//     // Coordinates of all the equispaced interpolation points
//     h = h * box_width;
//     y_tilde[0] = y_min + h / 2;
//     for (int i = 1; i < total_interpolation_points; i++) {
//         y_tilde[i] = y_tilde[i - 1] + h;
//     }

//     /*
//      * Evaluate the kernel at the interpolation nodes and form the embedded generating kernel vector for a circulant
//      * matrix
//      */
//     auto *kernel_vector = new complex<double>[2 * total_interpolation_points]();
//     // Compute the generating vector x between points K(y_i, y_j) where i = 0, j = 0:N-1
//     // [0 0 0 0 0 5 4 3 2 1] for linear kernel
//     // This evaluates the Cauchy kernel centered on y_tilde[0] to all the other points
//     for (int i = 0; i < total_interpolation_points; i++) {
//         kernel_vector[total_interpolation_points + i].real(kernel(y_tilde[0], y_tilde[i], df));
//     }
//     // This part symmetrizes the vector, this embeds the Toeplitz generating vector into the circulant generating vector
//     // but also has the nice property of symmetrizing the Cauchy kernel, which is probably planned
//     // [0 1 2 3 4 5 4 3 2 1] for linear kernel
//     for (int i = 1; i < total_interpolation_points; i++) {
//         kernel_vector[i].real(kernel_vector[2 * total_interpolation_points - i].real());
//     }

//     // Precompute the FFT of the kernel generating vector
//     fftw_plan p = fftw_plan_dft_1d(2 * total_interpolation_points, reinterpret_cast<fftw_complex *>(kernel_vector),
//                                    reinterpret_cast<fftw_complex *>(fft_kernel_vector), FFTW_FORWARD, FFTW_ESTIMATE);
//     fftw_execute(p);
//     fftw_destroy_plan(p);

//     delete[] kernel_vector;
// }


// void interpolate(int n_interpolation_points, int N, const double *y_in_box, const double *y_tilde_spacings,
//                  double *interpolated_values) {
//     // The denominators are the same across the interpolants, so we only need to compute them once
//     auto *denominator = new double[n_interpolation_points];
//     for (int i = 0; i < n_interpolation_points; i++) {
//         denominator[i] = 1;
//         for (int j = 0; j < n_interpolation_points; j++) {
//             if (i != j) {
//                 denominator[i] *= y_tilde_spacings[i] - y_tilde_spacings[j];
//             }
//         }
//     }
//     // Compute the numerators and the interpolant value
//     for (int i = 0; i < N; i++) {
//         for (int j = 0; j < n_interpolation_points; j++) {
//             interpolated_values[j * N + i] = 1;
//             for (int k = 0; k < n_interpolation_points; k++) {
//                 if (j != k) {
//                     interpolated_values[j * N + i] *= y_in_box[i] - y_tilde_spacings[k];
//                 }
//             }
//             interpolated_values[j * N + i] /= denominator[j];
//         }
//     }

//     delete[] denominator;
// }


// void nbodyfft(int N, int n_terms, double *Y, double *chargesQij, int n_boxes, int n_interpolation_points,
//               double *box_lower_bounds, double *box_upper_bounds, double *y_tilde_spacings, double *y_tilde,
//               complex<double> *fft_kernel_vector, double *potentialsQij) {
//     int total_interpolation_points = n_interpolation_points * n_boxes;

//     double coord_min = box_lower_bounds[0];
//     double box_width = box_upper_bounds[0] - box_lower_bounds[0];

//     // Determine which box each point belongs to
//     auto *point_box_idx = new int[N];
//     for (int i = 0; i < N; i++) {
//         auto box_idx = static_cast<int>((Y[i] - coord_min) / box_width);
//         // The right most point maps directly into `n_boxes`, while it should belong to the last box
//         if (box_idx >= n_boxes) {
//             box_idx = n_boxes - 1;
//         }
//         point_box_idx[i] = box_idx;
//     }

//     // Compute the relative position of each point in its box in the interval [0, 1]
//     auto *y_in_box = new double[N];
//     for (int i = 0; i < N; i++) {
//         int box_idx = point_box_idx[i];
//         double box_min = box_lower_bounds[box_idx];
//         y_in_box[i] = (Y[i] - box_min) / box_width;
//     }

//     /*
//      * Step 1: Interpolate kernel using Lagrange polynomials and compute the w coefficients
//      */
//     // Compute the interpolated values at each real point with each Lagrange polynomial
//     auto *interpolated_values = new double[n_interpolation_points * N];
//     interpolate(n_interpolation_points, N, y_in_box, y_tilde_spacings, interpolated_values);

//     auto *w_coefficients = new double[total_interpolation_points * n_terms]();
//     for (int i = 0; i < N; i++) {
//         int box_idx = point_box_idx[i] * n_interpolation_points;
//         for (int interp_idx = 0; interp_idx < n_interpolation_points; interp_idx++) {
//             for (int d = 0; d < n_terms; d++) {
//                 w_coefficients[(box_idx + interp_idx) * n_terms + d] +=
//                         interpolated_values[interp_idx * N + i] * chargesQij[i * n_terms + d];
//             }
//         }
//     }

//     // `embedded_w_coefficients` is just a vector of zeros prepended to `w_coefficients`, this (probably) matches the
//     // dimensions of the kernel matrix K and since we embedded the generating vector by prepending values, we have to do
//     // the same here
//     auto *embedded_w_coefficients = new double[2 * total_interpolation_points * n_terms]();
//     for (int i = 0; i < total_interpolation_points; i++) {
//         for (int d = 0; d < n_terms; d++) {
//             embedded_w_coefficients[(total_interpolation_points + i) * n_terms + d] = w_coefficients[i * n_terms + d];
//         }
//     }

//     /*
//      * Step 2: Compute the values v_{m, n} at the equispaced nodes, multiply the kernel matrix with the coefficients w
//      */
//     auto *fft_w_coefficients = new complex<double>[2 * total_interpolation_points];
//     auto *y_tilde_values = new double[total_interpolation_points * n_terms]();

//     fftw_plan plan_dft, plan_idft;
//     plan_dft = fftw_plan_dft_1d(2 * total_interpolation_points, reinterpret_cast<fftw_complex *>(fft_w_coefficients),
//                                 reinterpret_cast<fftw_complex *>(fft_w_coefficients), FFTW_FORWARD, FFTW_ESTIMATE);
//     plan_idft = fftw_plan_dft_1d(2 * total_interpolation_points, reinterpret_cast<fftw_complex *>(fft_w_coefficients),
//                                  reinterpret_cast<fftw_complex *>(fft_w_coefficients), FFTW_BACKWARD, FFTW_ESTIMATE);

//     for (int d = 0; d < n_terms; d++) {
//         for (int i = 0; i < 2 * total_interpolation_points; i++) {
//             fft_w_coefficients[i].real(embedded_w_coefficients[i * n_terms + d]);
//         }
//         fftw_execute(plan_dft);

//         // Take the Hadamard product of two complex vectors
//         for (int i = 0; i < 2 * total_interpolation_points; i++) {
//             double x_ = fft_w_coefficients[i].real();
//             double y_ = fft_w_coefficients[i].imag();
//             double u_ = fft_kernel_vector[i].real();
//             double v_ = fft_kernel_vector[i].imag();
//             fft_w_coefficients[i].real(x_ * u_ - y_ * v_);
//             fft_w_coefficients[i].imag(x_ * v_ + y_ * u_);
//         }

//         // Invert the computed values at the interpolated nodes, unfortunate naming but it's better to do IDFT inplace
//         fftw_execute(plan_idft);

//         for (int i = 0; i < total_interpolation_points; i++) {
//             // FFTW doesn't perform IDFT normalization, so we have to do it ourselves. This is done by multiplying the
//             // result with the number of points in the input
//             y_tilde_values[i * n_terms + d] = fft_w_coefficients[i].real() / (total_interpolation_points * 2.0);
//         }
//     }

//     fftw_destroy_plan(plan_dft);
//     fftw_destroy_plan(plan_idft);
//     delete[] fft_w_coefficients;

//     /*
//      * Step 3: Compute the potentials \tilde{\phi}
//      */
//     for (int i = 0; i < N; i++) {
//         int box_idx = point_box_idx[i] * n_interpolation_points;
//         for (int j = 0; j < n_interpolation_points; j++) {
//             for (int d = 0; d < n_terms; d++) {
//                 potentialsQij[i * n_terms + d] +=
//                         interpolated_values[j * N + i] * y_tilde_values[(box_idx + j) * n_terms + d];
//             }
//         }
//     }

//     delete[] point_box_idx;
//     delete[] y_in_box;
//     delete[] interpolated_values;
//     delete[] w_coefficients;
//     delete[] y_tilde_values;
//     delete[] embedded_w_coefficients;
// }


// File: deps/nbodyfft.cpp

#include "winlibs/stdafx.h"

#include "nbodyfft.h"
#include "parallel_for.h"
#include "time_code.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifdef _WIN32
#include "winlibs/fftw3.h"
#else
#include <fftw3.h>
#endif

template <typename T>
struct FftwTraits;

template <>
struct FftwTraits<double> {
    using plan = fftw_plan;

    static plan plan_dft_r2c_2d(int n0, int n1, double* in, std::complex<double>* out) {
        return fftw_plan_dft_r2c_2d(
            n0, n1, in,
            reinterpret_cast<fftw_complex*>(out),
            FFTW_ESTIMATE
        );
    }

    static plan plan_dft_c2r_2d(int n0, int n1, std::complex<double>* in, double* out) {
        return fftw_plan_dft_c2r_2d(
            n0, n1,
            reinterpret_cast<fftw_complex*>(in),
            out,
            FFTW_ESTIMATE
        );
    }

    static plan plan_dft_1d_forward(int n, std::complex<double>* inout) {
        return fftw_plan_dft_1d(
            n,
            reinterpret_cast<fftw_complex*>(inout),
            reinterpret_cast<fftw_complex*>(inout),
            FFTW_FORWARD,
            FFTW_ESTIMATE
        );
    }

    static plan plan_dft_1d_backward(int n, std::complex<double>* inout) {
        return fftw_plan_dft_1d(
            n,
            reinterpret_cast<fftw_complex*>(inout),
            reinterpret_cast<fftw_complex*>(inout),
            FFTW_BACKWARD,
            FFTW_ESTIMATE
        );
    }

    static void execute(plan p) { fftw_execute(p); }
    static void destroy(plan p) { fftw_destroy_plan(p); }

#if defined(FASTTSNE_USE_FFTW_THREADS)
    static void init_threads() { fftw_init_threads(); }
    static void plan_with_nthreads(int nt) { fftw_plan_with_nthreads(nt); }
#endif
};

template <>
struct FftwTraits<float> {
    using plan = fftwf_plan;

    static plan plan_dft_r2c_2d(int n0, int n1, float* in, std::complex<float>* out) {
        return fftwf_plan_dft_r2c_2d(
            n0, n1, in,
            reinterpret_cast<fftwf_complex*>(out),
            FFTW_ESTIMATE
        );
    }

    static plan plan_dft_c2r_2d(int n0, int n1, std::complex<float>* in, float* out) {
        return fftwf_plan_dft_c2r_2d(
            n0, n1,
            reinterpret_cast<fftwf_complex*>(in),
            out,
            FFTW_ESTIMATE
        );
    }

    static plan plan_dft_1d_forward(int n, std::complex<float>* inout) {
        return fftwf_plan_dft_1d(
            n,
            reinterpret_cast<fftwf_complex*>(inout),
            reinterpret_cast<fftwf_complex*>(inout),
            FFTW_FORWARD,
            FFTW_ESTIMATE
        );
    }

    static plan plan_dft_1d_backward(int n, std::complex<float>* inout) {
        return fftwf_plan_dft_1d(
            n,
            reinterpret_cast<fftwf_complex*>(inout),
            reinterpret_cast<fftwf_complex*>(inout),
            FFTW_BACKWARD,
            FFTW_ESTIMATE
        );
    }

    static void execute(plan p) { fftwf_execute(p); }
    static void destroy(plan p) { fftwf_destroy_plan(p); }

#if defined(FASTTSNE_USE_FFTW_THREADS)
    static void init_threads() { fftwf_init_threads(); }
    static void plan_with_nthreads(int nt) { fftwf_plan_with_nthreads(nt); }
#endif
};

// ---- FFTW thread diagnostics ----
static int  g_fftw_threads_set = 1;
static bool g_fftw_threads_inited = false;

void fasttsne_fftw_init_threads_once(int nthreads) {
    if (g_fftw_threads_inited) return;
    g_fftw_threads_inited = true;

    const int nt = std::max(1, nthreads);

#if defined(FASTTSNE_USE_FFTW_THREADS)
    FftwTraits<double>::init_threads();
    FftwTraits<double>::plan_with_nthreads(nt);
    FftwTraits<float>::init_threads();
    FftwTraits<float>::plan_with_nthreads(nt);
    g_fftw_threads_set = nt;
    std::printf("[FFTW] threads=ON plan_with_nthreads=%d\n", nt);
#else
    g_fftw_threads_set = 1;
    std::printf("[FFTW] threads=OFF (compile without -DFASTTSNE_USE_FFTW_THREADS)\n");
#endif
}

template <typename T>
void interpolate(
    int n_interpolation_points,
    int N,
    const T* y_in_box,
    const T* y_tilde_spacings,
    T* interpolated_values
) {
    auto* denominator = new T[n_interpolation_points];
    for (int i = 0; i < n_interpolation_points; i++) {
        denominator[i] = T(1);
        for (int j = 0; j < n_interpolation_points; j++) {
            if (i != j) {
                denominator[i] *= y_tilde_spacings[i] - y_tilde_spacings[j];
            }
        }
    }

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < n_interpolation_points; j++) {
            T v = T(1);
            for (int k = 0; k < n_interpolation_points; k++) {
                if (j != k) v *= y_in_box[i] - y_tilde_spacings[k];
            }
            interpolated_values[j * N + i] = v / denominator[j];
        }
    }

    delete[] denominator;
}

template <typename T>
void precompute(
    T y_min,
    T y_max,
    int n_boxes,
    int n_interpolation_points,
    kernel_type_t<T> kernel,
    T* box_lower_bounds,
    T* box_upper_bounds,
    T* y_tilde_spacing,
    T* y_tilde,
    std::complex<T>* fft_kernel_vector,
    T df
) {
    const T box_width = (y_max - y_min) / T(n_boxes);

    for (int box_idx = 0; box_idx < n_boxes; box_idx++) {
        box_lower_bounds[box_idx] = T(box_idx) * box_width + y_min;
        box_upper_bounds[box_idx] = T(box_idx + 1) * box_width + y_min;
    }

    const int total_interpolation_points = n_interpolation_points * n_boxes;

    T h = T(1) / T(n_interpolation_points);
    y_tilde_spacing[0] = h / T(2);
    for (int i = 1; i < n_interpolation_points; i++) {
        y_tilde_spacing[i] = y_tilde_spacing[i - 1] + h;
    }

    h *= box_width;
    y_tilde[0] = y_min + h / T(2);
    for (int i = 1; i < total_interpolation_points; i++) {
        y_tilde[i] = y_tilde[i - 1] + h;
    }

    auto* kernel_vector = new std::complex<T>[2 * total_interpolation_points]();
    for (int i = 0; i < total_interpolation_points; i++) {
        kernel_vector[total_interpolation_points + i].real(kernel(y_tilde[0], y_tilde[i], df));
        kernel_vector[total_interpolation_points + i].imag(T(0));
    }
    for (int i = 1; i < total_interpolation_points; i++) {
        kernel_vector[i].real(kernel_vector[2 * total_interpolation_points - i].real());
        kernel_vector[i].imag(T(0));
    }

    using FFT = FftwTraits<T>;
    auto p = FFT::plan_dft_1d_forward(2 * total_interpolation_points, kernel_vector);
    FFT::execute(p);

    for (int i = 0; i < 2 * total_interpolation_points; i++) {
        fft_kernel_vector[i] = kernel_vector[i];
    }

    FFT::destroy(p);
    delete[] kernel_vector;
}

template <typename T>
void precompute_2d(
    T x_max,
    T x_min,
    T y_max,
    T y_min,
    int n_boxes,
    int n_interpolation_points,
    kernel_type_2d_t<T> kernel,
    T* box_lower_bounds,
    T* box_upper_bounds,
    T* y_tilde_spacings,
    T* x_tilde,
    T* y_tilde,
    std::complex<T>* fft_kernel_tilde,
    T df
) {
    const int n_total_boxes = n_boxes * n_boxes;
    const T box_width = (x_max - x_min) / T(n_boxes);

    for (int i = 0; i < n_boxes; i++) {
        for (int j = 0; j < n_boxes; j++) {
            box_lower_bounds[i * n_boxes + j] = T(j) * box_width + x_min;
            box_upper_bounds[i * n_boxes + j] = T(j + 1) * box_width + x_min;

            box_lower_bounds[n_total_boxes + i * n_boxes + j] = T(i) * box_width + y_min;
            box_upper_bounds[n_total_boxes + i * n_boxes + j] = T(i + 1) * box_width + y_min;
        }
    }

    T h = T(1) / T(n_interpolation_points);
    y_tilde_spacings[0] = h / T(2);
    for (int i = 1; i < n_interpolation_points; i++) {
        y_tilde_spacings[i] = y_tilde_spacings[i - 1] + h;
    }

    const int n_interpolation_points_1d = n_interpolation_points * n_boxes;
    const int n_fft_coeffs = 2 * n_interpolation_points_1d;

    h *= box_width;
    x_tilde[0] = x_min + h / T(2);
    y_tilde[0] = y_min + h / T(2);
    for (int i = 1; i < n_interpolation_points_1d; i++) {
        x_tilde[i] = x_tilde[i - 1] + h;
        y_tilde[i] = y_tilde[i - 1] + h;
    }

    auto* kernel_tilde = new T[n_fft_coeffs * n_fft_coeffs]();
    for (int i = 0; i < n_interpolation_points_1d; i++) {
        for (int j = 0; j < n_interpolation_points_1d; j++) {
            const T tmp = kernel(y_tilde[0], x_tilde[0], y_tilde[i], x_tilde[j], df);
            kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
            kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
            kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
            kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
        }
    }

    using FFT = FftwTraits<T>;
    auto p = FFT::plan_dft_r2c_2d(n_fft_coeffs, n_fft_coeffs, kernel_tilde, fft_kernel_tilde);
    FFT::execute(p);
    FFT::destroy(p);

    delete[] kernel_tilde;
}

template <typename T>
void nbodyfft(
    int N,
    int n_terms,
    T* Y,
    T* chargesQij,
    int n_boxes,
    int n_interpolation_points,
    T* box_lower_bounds,
    T* box_upper_bounds,
    T* y_tilde_spacings,
    T* y_tilde,
    std::complex<T>* fft_kernel_vector,
    T* potentialsQij
) {
    const int total_interpolation_points = n_interpolation_points * n_boxes;
    const T coord_min = box_lower_bounds[0];
    const T box_width = box_upper_bounds[0] - box_lower_bounds[0];

    auto* point_box_idx = new int[N];
    for (int i = 0; i < N; i++) {
        int box_idx = static_cast<int>((Y[i] - coord_min) / box_width);
        if (box_idx >= n_boxes) box_idx = n_boxes - 1;
        else if (box_idx < 0) box_idx = 0;
        point_box_idx[i] = box_idx;
    }

    auto* y_in_box = new T[N];
    for (int i = 0; i < N; i++) {
        const int box_idx = point_box_idx[i];
        y_in_box[i] = (Y[i] - box_lower_bounds[box_idx]) / box_width;
    }

    auto* interpolated_values = new T[n_interpolation_points * N];
    interpolate<T>(n_interpolation_points, N, y_in_box, y_tilde_spacings, interpolated_values);

    auto* w_coefficients = new T[total_interpolation_points * n_terms]();
    for (int i = 0; i < N; i++) {
        const int box_idx = point_box_idx[i] * n_interpolation_points;
        for (int interp_idx = 0; interp_idx < n_interpolation_points; interp_idx++) {
            for (int d = 0; d < n_terms; d++) {
                w_coefficients[(box_idx + interp_idx) * n_terms + d] +=
                    interpolated_values[interp_idx * N + i] * chargesQij[i * n_terms + d];
            }
        }
    }

    auto* embedded_w_coefficients = new T[2 * total_interpolation_points * n_terms]();
    for (int i = 0; i < total_interpolation_points; i++) {
        for (int d = 0; d < n_terms; d++) {
            embedded_w_coefficients[(total_interpolation_points + i) * n_terms + d] =
                w_coefficients[i * n_terms + d];
        }
    }

    auto* fft_w_coefficients = new std::complex<T>[2 * total_interpolation_points];
    auto* y_tilde_values = new T[total_interpolation_points * n_terms]();

    using FFT = FftwTraits<T>;
    auto plan_dft = FFT::plan_dft_1d_forward(2 * total_interpolation_points, fft_w_coefficients);
    auto plan_idft = FFT::plan_dft_1d_backward(2 * total_interpolation_points, fft_w_coefficients);

    for (int d = 0; d < n_terms; d++) {
        for (int i = 0; i < 2 * total_interpolation_points; i++) {
            fft_w_coefficients[i].real(embedded_w_coefficients[i * n_terms + d]);
            fft_w_coefficients[i].imag(T(0));
        }

        FFT::execute(plan_dft);

        for (int i = 0; i < 2 * total_interpolation_points; i++) {
            const T x_ = fft_w_coefficients[i].real();
            const T y_ = fft_w_coefficients[i].imag();
            const T u_ = fft_kernel_vector[i].real();
            const T v_ = fft_kernel_vector[i].imag();
            fft_w_coefficients[i].real(x_ * u_ - y_ * v_);
            fft_w_coefficients[i].imag(x_ * v_ + y_ * u_);
        }

        FFT::execute(plan_idft);

        for (int i = 0; i < total_interpolation_points; i++) {
            y_tilde_values[i * n_terms + d] =
                fft_w_coefficients[i].real() / T(total_interpolation_points * 2);
        }
    }

    FFT::destroy(plan_dft);
    FFT::destroy(plan_idft);

    for (int i = 0; i < N; i++) {
        const int box_idx = point_box_idx[i] * n_interpolation_points;
        for (int j = 0; j < n_interpolation_points; j++) {
            for (int d = 0; d < n_terms; d++) {
                potentialsQij[i * n_terms + d] +=
                    interpolated_values[j * N + i] *
                    y_tilde_values[(box_idx + j) * n_terms + d];
            }
        }
    }

    delete[] point_box_idx;
    delete[] y_in_box;
    delete[] interpolated_values;
    delete[] w_coefficients;
    delete[] y_tilde_values;
    delete[] embedded_w_coefficients;
    delete[] fft_w_coefficients;
}

template <typename T>
void n_body_fft_2d(
    int N,
    int n_terms,
    T* xs,
    T* ys,
    T* chargesQij,
    int n_boxes,
    int n_interpolation_points,
    T* box_lower_bounds,
    T* box_upper_bounds,
    T* y_tilde_spacings,
    std::complex<T>* fft_kernel_tilde,
    T* potentialQij,
    unsigned int nthreads
) {
    const int n_total_boxes = n_boxes * n_boxes;
    const int total_interpolation_points =
        n_total_boxes * n_interpolation_points * n_interpolation_points;

    const T coord_min = box_lower_bounds[0];
    const T box_width = box_upper_bounds[0] - box_lower_bounds[0];

    auto* point_box_idx = new int[N];
    for (int i = 0; i < N; i++) {
        int x_idx = static_cast<int>((xs[i] - coord_min) / box_width);
        int y_idx = static_cast<int>((ys[i] - coord_min) / box_width);

        if (x_idx >= n_boxes) x_idx = n_boxes - 1;
        else if (x_idx < 0) x_idx = 0;

        if (y_idx >= n_boxes) y_idx = n_boxes - 1;
        else if (y_idx < 0) y_idx = 0;

        point_box_idx[i] = y_idx * n_boxes + x_idx;
    }

    auto* x_in_box = new T[N];
    auto* y_in_box = new T[N];
    for (int i = 0; i < N; i++) {
        const int box_idx = point_box_idx[i];
        x_in_box[i] = (xs[i] - box_lower_bounds[box_idx]) / box_width;
        y_in_box[i] = (ys[i] - box_lower_bounds[n_total_boxes + box_idx]) / box_width;
    }

    INITIALIZE_TIME
    START_TIME

    auto* x_interpolated_values = new T[N * n_interpolation_points];
    auto* y_interpolated_values = new T[N * n_interpolation_points];
    interpolate<T>(n_interpolation_points, N, x_in_box, y_tilde_spacings, x_interpolated_values);
    interpolate<T>(n_interpolation_points, N, y_in_box, y_tilde_spacings, y_interpolated_values);

    auto* w_coefficients = new T[total_interpolation_points * n_terms]();
    for (int i = 0; i < N; i++) {
        const int box_idx = point_box_idx[i];
        const int box_j = box_idx / n_boxes;
        const int box_i = box_idx % n_boxes;

        for (int interp_i = 0; interp_i < n_interpolation_points; interp_i++) {
            for (int interp_j = 0; interp_j < n_interpolation_points; interp_j++) {
                const int idx =
                    (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
                    (box_j * n_interpolation_points) + interp_j;

                for (int d = 0; d < n_terms; d++) {
                    w_coefficients[idx * n_terms + d] +=
                        y_interpolated_values[interp_j * N + i] *
                        x_interpolated_values[interp_i * N + i] *
                        chargesQij[i * n_terms + d];
                }
            }
        }
    }

    END_TIME("Step 1");
    START_TIME;

    auto* y_tilde_values = new T[total_interpolation_points * n_terms]();
    const int n_fft_coeffs_half = n_interpolation_points * n_boxes;
    const int n_fft_coeffs = 2 * n_interpolation_points * n_boxes;
    auto* mpol_sort = new T[total_interpolation_points];
    auto* fft_input = new T[n_fft_coeffs * n_fft_coeffs]();
    auto* fft_w_coefficients = new std::complex<T>[n_fft_coeffs * (n_fft_coeffs / 2 + 1)];
    auto* fft_output = new T[n_fft_coeffs * n_fft_coeffs]();

    using FFT = FftwTraits<T>;
    auto plan_dft = FFT::plan_dft_r2c_2d(n_fft_coeffs, n_fft_coeffs, fft_input, fft_w_coefficients);
    auto plan_idft = FFT::plan_dft_c2r_2d(n_fft_coeffs, n_fft_coeffs, fft_w_coefficients, fft_output);

    for (int d = 0; d < n_terms; d++) {
        std::fill(fft_input, fft_input + (n_fft_coeffs * n_fft_coeffs), T(0));

        for (int i = 0; i < total_interpolation_points; i++) {
            mpol_sort[i] = w_coefficients[i * n_terms + d];
        }

        for (int i = 0; i < n_fft_coeffs_half; i++) {
            for (int j = 0; j < n_fft_coeffs_half; j++) {
                fft_input[i * n_fft_coeffs + j] = mpol_sort[i * n_fft_coeffs_half + j];
            }
        }

        FFT::execute(plan_dft);

        for (int i = 0; i < n_fft_coeffs * (n_fft_coeffs / 2 + 1); i++) {
            const T x_ = fft_w_coefficients[i].real();
            const T y_ = fft_w_coefficients[i].imag();
            const T u_ = fft_kernel_tilde[i].real();
            const T v_ = fft_kernel_tilde[i].imag();
            fft_w_coefficients[i].real(x_ * u_ - y_ * v_);
            fft_w_coefficients[i].imag(x_ * v_ + y_ * u_);
        }

        FFT::execute(plan_idft);

        for (int i = 0; i < n_fft_coeffs_half; i++) {
            for (int j = 0; j < n_fft_coeffs_half; j++) {
                const int row = n_fft_coeffs_half + i;
                const int col = n_fft_coeffs_half + j;
                mpol_sort[i * n_fft_coeffs_half + j] =
                    fft_output[row * n_fft_coeffs + col] / T(n_fft_coeffs * n_fft_coeffs);
            }
        }

        for (int i = 0; i < n_fft_coeffs_half * n_fft_coeffs_half; i++) {
            y_tilde_values[i * n_terms + d] = mpol_sort[i];
        }
    }

    FFT::destroy(plan_dft);
    FFT::destroy(plan_idft);

    delete[] fft_w_coefficients;
    delete[] fft_input;
    delete[] fft_output;
    delete[] mpol_sort;

    END_TIME("FFT");
    START_TIME

    PARALLEL_FOR(nthreads, N, {
        const int box_idx = point_box_idx[loop_i];
        const int box_i = box_idx % n_boxes;
        const int box_j = box_idx / n_boxes;

        for (int interp_i = 0; interp_i < n_interpolation_points; interp_i++) {
            for (int interp_j = 0; interp_j < n_interpolation_points; interp_j++) {
                for (int d = 0; d < n_terms; d++) {
                    const int idx =
                        (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
                        (box_j * n_interpolation_points) + interp_j;

                    potentialQij[loop_i * n_terms + d] +=
                        x_interpolated_values[interp_i * N + loop_i] *
                        y_interpolated_values[interp_j * N + loop_i] *
                        y_tilde_values[idx * n_terms + d];
                }
            }
        }
    });

    END_TIME("Step 3");

    delete[] point_box_idx;
    delete[] x_interpolated_values;
    delete[] y_interpolated_values;
    delete[] w_coefficients;
    delete[] y_tilde_values;
    delete[] x_in_box;
    delete[] y_in_box;
}

// explicit instantiation
template void interpolate<float>(int, int, const float*, const float*, float*);
template void interpolate<double>(int, int, const double*, const double*, double*);

template void precompute<float>(
    float, float, int, int, kernel_type_t<float>,
    float*, float*, float*, float*, std::complex<float>*, float
);
template void precompute<double>(
    double, double, int, int, kernel_type_t<double>,
    double*, double*, double*, double*, std::complex<double>*, double
);

template void nbodyfft<float>(
    int, int, float*, float*, int, int,
    float*, float*, float*, float*, std::complex<float>*, float*
);
template void nbodyfft<double>(
    int, int, double*, double*, int, int,
    double*, double*, double*, double*, std::complex<double>*, double*
);

template void precompute_2d<float>(
    float, float, float, float, int, int, kernel_type_2d_t<float>,
    float*, float*, float*, float*, float*, std::complex<float>*, float
);
template void precompute_2d<double>(
    double, double, double, double, int, int, kernel_type_2d_t<double>,
    double*, double*, double*, double*, double*, std::complex<double>*, double
);

template void n_body_fft_2d<float>(
    int, int, float*, float*, float*, int, int,
    float*, float*, float*, std::complex<float>*, float*, unsigned int
);
template void n_body_fft_2d<double>(
    int, int, double*, double*, double*, int, int,
    double*, double*, double*, std::complex<double>*, double*, unsigned int
);

