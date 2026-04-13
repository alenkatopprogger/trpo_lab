#ifndef CBLAS_H
#define CBLAS_H

#include <stddef.h>

enum CBLAS_ORDER {
    CblasRowMajor = 101,
    CblasColMajor = 102
};

enum CBLAS_TRANSPOSE {
    CblasNoTrans = 111,
    CblasTrans = 112,
    CblasConjTrans = 113
};

enum CBLAS_UPLO {
    CblasUpper = 121,
    CblasLower = 122
};

enum CBLAS_DIAG {
    CblasNonUnit = 131,
    CblasUnit = 132
};

enum CBLAS_SIDE {
    CblasLeft = 141,
    CblasRight = 142
};

#ifdef __cplusplus
extern "C" {
#endif

// ============= Level 1 BLAS =============

void cblas_saxpy(const int N, const float alpha,
                 const float *X, const int incX,
                 float *Y, const int incY);

void cblas_daxpy(const int N, const double alpha,
                 const double *X, const int incX,
                 double *Y, const int incY);

void cblas_caxpy(const int N, const void *alpha,
                 const void *X, const int incX,
                 void *Y, const int incY);

void cblas_zaxpy(const int N, const void *alpha,
                 const void *X, const int incX,
                 void *Y, const int incY);

float  cblas_sdot(const int N, const float *X, const int incX,
                  const float *Y, const int incY);

double cblas_ddot(const int N, const double *X, const int incX,
                  const double *Y, const int incY);

float  cblas_snrm2(const int N, const float *X, const int incX);
double cblas_dnrm2(const int N, const double *X, const int incX);

float  cblas_sasum(const int N, const float *X, const int incX);
double cblas_dasum(const int N, const double *X, const int incX);

int cblas_isamax(const int N, const float *X, const int incX);
int cblas_idamax(const int N, const double *X, const int incX);

void cblas_sscal(const int N, const float alpha, float *X, const int incX);
void cblas_dscal(const int N, const double alpha, double *X, const int incX);
void cblas_cscal(const int N, const void *alpha, void *X, const int incX);
void cblas_zscal(const int N, const void *alpha, void *X, const int incX);

void cblas_scopy(const int N, const float *X, const int incX,
                 float *Y, const int incY);
void cblas_dcopy(const int N, const double *X, const int incX,
                 double *Y, const int incY);
void cblas_ccopy(const int N, const void *X, const int incX,
                 void *Y, const int incY);
void cblas_zcopy(const int N, const void *X, const int incX,
                 void *Y, const int incY);

void cblas_sswap(const int N, float *X, const int incX,
                 float *Y, const int incY);
void cblas_dswap(const int N, double *X, const int incX,
                 double *Y, const int incY);
void cblas_cswap(const int N, void *X, const int incX,
                 void *Y, const int incY);
void cblas_zswap(const int N, void *X, const int incX,
                 void *Y, const int incY);

#ifdef USE_OPENBLAS
void openblas_set_num_threads(int num_threads);
int openblas_get_num_procs(void);
#endif

#ifdef __cplusplus
}
#endif

#endif