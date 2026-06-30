// #ifndef NBODYFFT_H
// #define NBODYFFT_H

// #ifdef _WIN32
// #include "winlibs/fftw3.h"
// #else
// #include <fftw3.h>
// #endif
// #include <complex>
// using namespace std;


// // nbodyfft.h
// void fasttsne_fftw_init_threads_once(int nthreads);


// typedef double (*kernel_type)(double, double, double);

// typedef double (*kernel_type_2d)(double, double, double, double, double);

// void precompute_2d(double x_max, double x_min, double y_max, double y_min, int n_boxes, int n_interpolation_points,
//                    kernel_type_2d kernel, double *box_lower_bounds, double *box_upper_bounds, double *y_tilde_spacings,
//                    double *y_tilde, double *x_tilde, complex<double> *fft_kernel_tilde, double df);

// void n_body_fft_2d(int N, int n_terms, double *xs, double *ys, double *chargesQij, int n_boxes,
//                    int n_interpolation_points, double *box_lower_bounds, double *box_upper_bounds,
//                    double *y_tilde_spacings, complex<double> *fft_kernel_tilde, double *potentialQij, unsigned int nthreads);

// void precompute(double y_min, double y_max, int n_boxes, int n_interpolation_points, kernel_type kernel,
//                 double *box_lower_bounds, double *box_upper_bounds, double *y_tilde_spacing, double *y_tilde,
//                 complex<double> *fft_kernel_vector, double df);

// void nbodyfft(int N, int n_terms, double *Y, double *chargesQij, int n_boxes, int n_interpolation_points,
//               double *box_lower_bounds, double *box_upper_bounds, double *y_tilde_spacings, double *y_tilde,
//               complex<double> *fft_kernel_vector, double *potentialsQij);

// void interpolate(int n_interpolation_points, int N, const double *y_in_box, const double *y_tilde_spacings,
//                  double *interpolated_values);

// #endif


// File: deps/nbodyfft.h
#ifndef NBODYFFT_H
#define NBODYFFT_H

#include <complex>

void fasttsne_fftw_init_threads_once(int nthreads);

template <typename T>
using kernel_type_t = T (*)(T, T, T);

template <typename T>
using kernel_type_2d_t = T (*)(T, T, T, T, T);

template <typename T>
void interpolate(
    int n_interpolation_points,
    int N,
    const T* y_in_box,
    const T* y_tilde_spacings,
    T* interpolated_values
);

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
);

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
);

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
);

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
);

#endif