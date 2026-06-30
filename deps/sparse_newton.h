#pragma once
#include <cstdint>

class SparseNewtonTSNE {
public:
    static int run_fft_2d(
        unsigned int* row_P,
        unsigned int* col_P,
        double*       val_P,
        int N,
        int no_dims,
        double* Y,
        int max_iter,
        int stop_lying_iter,
        int mom_switch_iter,
        double momentum,
        double final_momentum,
        double learning_rate,
        double early_exag_coeff,
        unsigned int nthreads,
        int nterms,
        double intervals_per_integer,
        int min_num_intervals,
        double max_step_norm,
        double mu,
        double lin_reltol,
        int lin_maxit,
        bool verbose,
        int repulsive_method,
        bool use_exact = false
    );
};
