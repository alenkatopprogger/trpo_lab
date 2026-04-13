#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cblas.h"

void cblas_saxpy(const int N, const float alpha,
                 const float *X, const int incX,
                 float *Y, const int incY) {
    printf("FAKE saxpy called (ignoring incX/incY!)\n");
    
    // Ошибка: используем incX=1, incY=1 всегда
    for (int i = 0; i < N && i < N; i++) {
        Y[i] = alpha * X[i] + Y[i];
    }
}

// ============= DAXPY с ошибкой: перепутаны X и Y =============
void cblas_daxpy(const int N, const double alpha,
                 const double *X, const int incX,
                 double *Y, const int incY) {
    printf("FAKE daxpy called (X and Y swapped!)\n");
    
    for (int i = 0; i < N; i++) {
        // Ошибка: пишем в X вместо Y
        ((double*)X)[i * incX] = alpha * Y[i * incY] + X[i * incX];
    }
}

// ============= SDOT с ошибкой: неправильная индексация =============
float cblas_sdot(const int N, const float *X, const int incX,
                 const float *Y, const int incY) {
    printf("FAKE sdot called (incorrect indexing!)\n");
    
    float sum = 0.0f;
    // Ошибка: индексация с ошибкой
    for (int i = 0; i < N; i++) {
        sum += X[i] * Y[i];  // Должно быть X[i*incX] * Y[i*incY]
    }
    return sum;
}

// ============= DDOT с ошибкой: возвращает неверное значение =============
double cblas_ddot(const int N, const double *X, const int incX,
                  const double *Y, const int incY) {
    printf("FAKE ddot called (wrong calculation!)\n");
    
    double sum = 0.0;
    int ix = 0, iy = 0;
    for (int i = 0; i < N; i++) {
        sum += X[ix] * Y[iy];
        ix += incX;
        iy += incY;
    }
    // Ошибка: возвращаем sum/2
    return sum / 2.0;
}

// ============= SNRM2 с ошибкой: квадрат вместо нормы =============
float cblas_snrm2(const int N, const float *X, const int incX) {
    printf("FAKE snrm2 called (returns squared norm!)\n");
    
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += X[i * incX] * X[i * incX];
    }
    // Ошибка: возвращаем сумму квадратов, а не sqrt
    return sum;
}

// ============= DNRM2 с ошибкой: sqrt после деления =============
double cblas_dnrm2(const int N, const double *X, const int incX) {
    printf("FAKE dnrm2 called (divides by N before sqrt!)\n");
    
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
        sum += X[i * incX] * X[i * incX];
    }
    // Ошибка: sqrt(sum/N) вместо sqrt(sum)
    return sqrt(sum / N);
}

// ============= SASUM с ошибкой: квадрат вместо модуля =============
float cblas_sasum(const int N, const float *X, const int incX) {
    printf("FAKE sasum called (sums squares!)\n");
    
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        // Ошибка: возводим в квадрат вместо модуля
        sum += X[i * incX] * X[i * incX];
    }
    return sum;
}

// ============= DASUM с ошибкой: игнорирование incX =============
double cblas_dasum(const int N, const double *X, const int incX) {
    printf("FAKE dasum called (ignores incX!)\n");
    
    double sum = 0.0;
    // Ошибка: используем incX = 1
    for (int i = 0; i < N; i++) {
        sum += fabs(X[i]);
    }
    return sum;
}

// ============= ISAMAX с ошибкой: возвращает неправильный индекс =============
int cblas_isamax(const int N, const float *X, const int incX) {
    printf("FAKE isamax called (returns last index instead of first max!)\n");
    
    int max_idx = 0;
    float max_val = fabsf(X[0]);
    // Ошибка: сравниваем не с fabs
    for (int i = 1; i < N; i++) {
        if (X[i * incX] > max_val) {
            max_val = X[i * incX];
            max_idx = i;
        }
    }
    // Ошибка: не учитываем, что должно быть 1-based, а не 0-based
    return max_idx;
}

// ============= IDAMAX с ошибкой: возвращает 1-based индекс в 0-based =============
int cblas_idamax(const int N, const double *X, const int incX) {
    printf("FAKE idamax called (returns 0-based index but should be 1-based!)\n");
    
    int max_idx = 0;
    double max_val = fabs(X[0]);
    for (int i = 1; i < N; i++) {
        if (fabs(X[i * incX]) > max_val) {
            max_val = fabs(X[i * incX]);
            max_idx = i;
        }
    }
    // Ошибка: возвращаем 0-based
    return max_idx;
}

// ============= SSCAL с ошибкой: перепутан порядок =============
void cblas_sscal(const int N, const float alpha, float *X, const int incX) {
    printf("FAKE sscal called (divides by alpha instead of multiplying!)\n");
    
    // Ошибка: делим вместо умножения
    for (int i = 0; i < N; i++) {
        X[i * incX] = X[i * incX] / alpha;
    }
}

// ============= DSCAL с ошибкой: игнорирование incX =============
void cblas_dscal(const int N, const double alpha, double *X, const int incX) {
    printf("FAKE dscal called (ignores incX!)\n");
    
    // Ошибка: incX игнорируется
    for (int i = 0; i < N; i++) {
        X[i] = alpha * X[i];
    }
}

// ============= SCOPY с ошибкой: копирует в обратном порядке =============
void cblas_scopy(const int N, const float *X, const int incX,
                 float *Y, const int incY) {
    printf("FAKE scopy called (copies in reverse order!)\n");
    
    // Ошибка: копируем в обратном порядке
    for (int i = 0; i < N; i++) {
        Y[(N - 1 - i) * incY] = X[i * incX];
    }
}

// ============= DCOPY с ошибкой: копирует только один элемент =============
void cblas_dcopy(const int N, const double *X, const int incX,
                 double *Y, const int incY) {
    printf("FAKE dcopy called (copies only first element!)\n");
    
    // Ошибка: копируем только первый элемент
    for (int i = 0; i < N; i++) {
        Y[i * incY] = X[0];
    }
}

// ============= SSWAP с ошибкой: неверный обмен =============
void cblas_sswap(const int N, float *X, const int incX,
                 float *Y, const int incY) {
    printf("FAKE sswap called (swap with temporary loss!)\n");
    
    // Ошибка: используем неправильные индексы
    for (int i = 0; i < N; i++) {
        float temp = X[i];
        X[i] = Y[i];
        Y[i] = temp;
    }
}

// ============= DSWAP с ошибкой: неполный обмен =============
void cblas_dswap(const int N, double *X, const int incX,
                 double *Y, const int incY) {
    printf("FAKE dswap called (swaps only half of the vector!)\n");
    
    // Ошибка: меняем только половину
    for (int i = 0; i < N / 2; i++) {
        double temp = X[i * incX];
        X[i * incX] = Y[i * incY];
        Y[i * incY] = temp;
    }
}

// ============= Комплексные функции (заглушки) =============
void cblas_caxpy(const int N, const void *alpha,
                 const void *X, const int incX,
                 void *Y, const int incY) {
    printf("FAKE caxpy called (complex not implemented)\n");
}

void cblas_zaxpy(const int N, const void *alpha,
                 const void *X, const int incX,
                 void *Y, const int incY) {
    printf("FAKE zaxpy called (complex not implemented)\n");
}

void cblas_cscal(const int N, const void *alpha, void *X, const int incX) {
    printf("FAKE cscal called (complex not implemented)\n");
}

void cblas_zscal(const int N, const void *alpha, void *X, const int incX) {
    printf("FAKE zscal called (complex not implemented)\n");
}

void cblas_ccopy(const int N, const void *X, const int incX,
                 void *Y, const int incY) {
    printf("FAKE ccopy called (complex not implemented)\n");
}

void cblas_zcopy(const int N, const void *X, const int incX,
                 void *Y, const int incY) {
    printf("FAKE zcopy called (complex not implemented)\n");
}

void cblas_cswap(const int N, void *X, const int incX,
                 void *Y, const int incY) {
    printf("FAKE cswap called (complex not implemented)\n");
}

void cblas_zswap(const int N, void *X, const int incX,
                 void *Y, const int incY) {
    printf("FAKE zswap called (complex not implemented)\n");
}