#ifndef REPBH_API_H_
#define REPBH_API_H_

#ifdef __cplusplus
extern "C" {
#endif

typedef void* repbh_handle;

typedef enum repbh_kernel_kind_t {
    REPBH_KERNEL_TSNE = 0,
    REPBH_KERNEL_UMAP = 1
} repbh_kernel_kind_t;

typedef struct repbh_kernel_params_t {
    repbh_kernel_kind_t kind;
    double a;
    double b;
    double eps2;
    double gamma;
    double theta;
} repbh_kernel_params_t;

repbh_handle repbh_create(int N, unsigned int nthreads, repbh_kernel_params_t kernel);
void repbh_free(repbh_handle h);

int repbh_repulsive_full(
    repbh_handle h,
    const double* Y,
    int N,
    double* G_out
);

int repbh_repulsive_full_tsne(
    repbh_handle h,
    const double* Y,
    int N,
    double* G_out,
    double* Z_out
);

#ifdef __cplusplus
}
#endif

#endif // REPBH_API_H_