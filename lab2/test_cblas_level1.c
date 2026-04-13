#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>

#ifdef USE_OPENBLAS
    #include "cblas.h"
    #ifndef OPENBLAS_SET_NUM_THREADS_DEFINED
        void openblas_set_num_threads(int num_threads);
        int openblas_get_num_procs(void);
    #endif
#else
    #include "cblas.h"
#endif

#define EPSILON 1e-5
#define COMPLEX_EPSILON 1e-5

int g_errors = 0;
int g_tests_run = 0;

#define RED     "\x1b[31m"
#define GREEN   "\x1b[32m"
#define YELLOW  "\x1b[33m"
#define RESET   "\x1b[0m"

#define ASSERT_FLOAT_EQ(actual, expected, msg) do { \
    g_tests_run++; \
    if (fabsf((actual) - (expected)) > EPSILON) { \
        printf(RED "FAIL: %s - expected %f, got %f\n" RESET, msg, (expected), (actual)); \
        g_errors++; \
    } else { \
        printf(GREEN "PASS: %s\n" RESET, msg); \
    } \
} while(0)

#define ASSERT_DOUBLE_EQ(actual, expected, msg) do { \
    g_tests_run++; \
    if (fabs((actual) - (expected)) > EPSILON) { \
        printf(RED "FAIL: %s - expected %f, got %f\n" RESET, msg, (expected), (actual)); \
        g_errors++; \
    } else { \
        printf(GREEN "PASS: %s\n" RESET, msg); \
    } \
} while(0)

#define ASSERT_INT_EQ(actual, expected, msg) do { \
    g_tests_run++; \
    if ((actual) != (expected)) { \
        printf(RED "FAIL: %s - expected %d, got %d\n" RESET, msg, (expected), (actual)); \
        g_errors++; \
    } else { \
        printf(GREEN "PASS: %s\n" RESET, msg); \
    } \
} while(0)

#define ASSERT_FLOAT_VEC_EQ(actual, expected, n, msg) do { \
    int _pass = 1; \
    for (int _i = 0; _i < (n); _i++) { \
        if (fabsf((actual)[_i] - (expected)[_i]) > EPSILON) { \
            _pass = 0; \
            break; \
        } \
    } \
    g_tests_run++; \
    if (!_pass) { \
        printf(RED "FAIL: %s\n" RESET, msg); \
        printf("  Expected: ["); \
        for (int _i = 0; _i < (n); _i++) printf(" %f", (expected)[_i]); \
        printf(" ]\n  Got:      ["); \
        for (int _i = 0; _i < (n); _i++) printf(" %f", (actual)[_i]); \
        printf(" ]\n"); \
        g_errors++; \
    } else { \
        printf(GREEN "PASS: %s\n" RESET, msg); \
    } \
} while(0)

#define ASSERT_DOUBLE_VEC_EQ(actual, expected, n, msg) do { \
    int _pass = 1; \
    for (int _i = 0; _i < (n); _i++) { \
        if (fabs((actual)[_i] - (expected)[_i]) > EPSILON) { \
            _pass = 0; \
            break; \
        } \
    } \
    g_tests_run++; \
    if (!_pass) { \
        printf(RED "FAIL: %s\n" RESET, msg); \
        printf("  Expected: ["); \
        for (int _i = 0; _i < (n); _i++) printf(" %f", (expected)[_i]); \
        printf(" ]\n  Got:      ["); \
        for (int _i = 0; _i < (n); _i++) printf(" %f", (actual)[_i]); \
        printf(" ]\n"); \
        g_errors++; \
    } else { \
        printf(GREEN "PASS: %s\n" RESET, msg); \
    } \
} while(0)

void print_vector_float(const char* name, float* v, int n, int inc) {
    printf("%s: [", name);
    for (int i = 0; i < n; i++) {
        printf("%.4f ", v[i * inc]);
    }
    printf("]\n");
}

void print_vector_double(const char* name, double* v, int n, int inc) {
    printf("%s: [", name);
    for (int i = 0; i < n; i++) {
        printf("%.4f ", v[i * inc]);
    }
    printf("]\n");
}

void test_saxpy_basic() {
    printf("\n Testing saxpy (float) basic \n");
    
    float X[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float Y[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float expected[5] = {2.0f, 4.0f, 6.0f, 8.0f, 10.0f};
    
    cblas_saxpy(5, 2.0f, X, 1, Y, 1);
    
    ASSERT_FLOAT_VEC_EQ(Y, expected, 5, "saxpy Y = 2*X");
}

void test_saxpy_inc() {
    printf("\n Testing saxpy with strides \n");
    
    float X[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float Y[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float expected[5] = {0.0f, 4.0f, 0.0f, 8.0f, 0.0f};
    
    cblas_saxpy(2, 2.0f, X + 1, 2, Y + 1, 2);
    
    for (int i = 0; i < 5; i++) {
        char msg[100];
        sprintf(msg, "saxpy with inc Y[%d]", i);
        ASSERT_FLOAT_EQ(Y[i], expected[i], msg);
    }
}

void test_saxpy_beta() {
    printf("\n Testing saxpy with existing Y \n");
    
    float X[3] = {1.0f, 2.0f, 3.0f};
    float Y[3] = {10.0f, 20.0f, 30.0f};
    float expected[3] = {12.0f, 24.0f, 36.0f};
    
    cblas_saxpy(3, 2.0f, X, 1, Y, 1);
    
    ASSERT_FLOAT_VEC_EQ(Y, expected, 3, "saxpy Y = 2*X + Y");
}

void test_daxpy_basic() {
    printf("\n Testing daxpy (double) basic \n");
    
    double X[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double Y[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double expected[5] = {3.0, 6.0, 9.0, 12.0, 15.0};
    
    cblas_daxpy(5, 3.0, X, 1, Y, 1);
    
    ASSERT_DOUBLE_VEC_EQ(Y, expected, 5, "daxpy Y = 3*X");
}

void test_sdot_basic() {
    printf("\n Testing sdot (float) basic \n");
    
    float X[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float Y[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float expected = 10.0f;
    
    float result = cblas_sdot(4, X, 1, Y, 1);
    
    ASSERT_FLOAT_EQ(result, expected, "sdot dot product");
}

void test_sdot_inc() {
    printf("\n Testing sdot with strides \n");
    
    float X[8] = {1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f, 4.0f, 40.0f};
    float Y[8] = {1.0f, 100.0f, 1.0f, 200.0f, 1.0f, 300.0f, 1.0f, 400.0f};
    float expected = 1*1 + 2*1 + 3*1 + 4*1;
    
    float result = cblas_sdot(4, X, 2, Y, 2);
    
    ASSERT_FLOAT_EQ(result, expected, "sdot with incX=2, incY=2");
}

void test_ddot_basic() {
    printf("\n Testing ddot (double) basic \n");
    
    double X[4] = {1.0, 2.0, 3.0, 4.0};
    double Y[4] = {1.0, 1.0, 1.0, 1.0};
    double expected = 10.0;
    
    double result = cblas_ddot(4, X, 1, Y, 1);
    
    ASSERT_DOUBLE_EQ(result, expected, "ddot dot product");
}

void test_snrm2_basic() {
    printf("\n Testing snrm2 (float) basic \n");
    
    float X[4] = {3.0f, 0.0f, 4.0f, 0.0f};
    float expected = 5.0f;
    
    float result = cblas_snrm2(3, X, 1);
    
    ASSERT_FLOAT_EQ(result, expected, "snrm2 norm of [3,0,4]");
}

void test_snrm2_inc() {
    printf("\n Testing snrm2 with stride \n");
    
    float X[8] = {3.0f, 0.0f, 0.0f, 4.0f, 0.0f, 5.0f, 0.0f, 0.0f};
    float expected = 5.0f; // sqrt(3^2 + 4^2)
    
    float result = cblas_snrm2(2, X, 3);
    
    ASSERT_FLOAT_EQ(result, expected, "snrm2 with incX=3");
}

void test_dnrm2_basic() {
    printf("\n Testing dnrm2 (double) basic \n");
    
    double X[3] = {1.0, 2.0, 2.0};
    double expected = 3.0; // sqrt(1+4+4)=3
    
    double result = cblas_dnrm2(3, X, 1);
    
    ASSERT_DOUBLE_EQ(result, expected, "dnrm2 norm of [1,2,2]");
}

void test_sasum_basic() {
    printf("\n Testing sasum (float) basic \n");
    
    float X[4] = {-1.0f, 2.0f, -3.0f, 4.0f};
    float expected = 10.0f;
    
    float result = cblas_sasum(4, X, 1);
    
    ASSERT_FLOAT_EQ(result, expected, "sasum sum of absolutes");
}

void test_sasum_inc() {
    printf("\n Testing sasum with stride \n");
    
    float X[8] = {-1.0f, 100.0f, 2.0f, 200.0f, -3.0f, 300.0f, 4.0f, 400.0f};
    float expected = 1 + 2 + 3 + 4;
    
    float result = cblas_sasum(4, X, 2);
    
    ASSERT_FLOAT_EQ(result, expected, "sasum with incX=2");
}

void test_dasum_basic() {
    printf("\n Testing dasum (double) basic \n");
    
    double X[4] = {-1.0, 2.0, -3.0, 4.0};
    double expected = 10.0;
    
    double result = cblas_dasum(4, X, 1);
    
    ASSERT_DOUBLE_EQ(result, expected, "dasum sum of absolutes");
}

void test_isamax_basic() {
    printf("\n Testing isamax (float) basic \n");
    
    float X[5] = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
    int expected = 1; 
    
    int result = cblas_isamax(5, X, 1);
    
    ASSERT_INT_EQ(result, expected, "isamax index of max");
}

void test_isamax_negative() {
    printf("\n Testing isamax with negative values \n");
    
    float X[5] = {-1.0f, -5.0f, 3.0f, 2.0f, 4.0f};
    int expected = 1; 
    
    int result = cblas_isamax(5, X, 1);
    
    ASSERT_INT_EQ(result, expected, "isamax with negatives");
}

void test_isamax_inc() {
    printf("\n Testing isamax with stride \n");
    
    float X[8] = {1.0f, 100.0f, 5.0f, 200.0f, 3.0f, 300.0f, 2.0f, 400.0f};
    int expected = 2; 
    
    int result = cblas_isamax(4, X, 2);
    
    ASSERT_INT_EQ(result, expected, "isamax with incX=2");
}

void test_idamax_basic() {
    printf("\n Testing idamax (double) basic \n");
    
    double X[5] = {1.0, 5.0, 3.0, 2.0, 4.0};
    int expected = 1;
    
    int result = cblas_idamax(5, X, 1);
    
    ASSERT_INT_EQ(result, expected, "idamax index of max");
}

void test_sscal_basic() {
    printf("\n Testing sscal (float) basic \n");
    
    float X[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float expected[5] = {3.0f, 6.0f, 9.0f, 12.0f, 15.0f};
    
    cblas_sscal(5, 3.0f, X, 1);
    
    ASSERT_FLOAT_VEC_EQ(X, expected, 5, "sscal X = 3*X");
}

void test_sscal_inc() {
    printf("\n Testing sscal with stride \n");
    
    float X[8] = {1.0f, 100.0f, 2.0f, 200.0f, 3.0f, 300.0f, 4.0f, 400.0f};
    float expected[8] = {3.0f, 100.0f, 6.0f, 200.0f, 9.0f, 300.0f, 12.0f, 400.0f};
    
    cblas_sscal(4, 3.0f, X, 2);
    
    for (int i = 0; i < 8; i += 2) {
        char msg[100];
        sprintf(msg, "sscal with inc=2 X[%d]", i);
        ASSERT_FLOAT_EQ(X[i], expected[i], msg);
    }
}

void test_dscal_basic() {
    printf("\n Testing dscal (double) basic \n");
    
    double X[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double expected[5] = {4.0, 8.0, 12.0, 16.0, 20.0};
    
    cblas_dscal(5, 4.0, X, 1);
    
    ASSERT_DOUBLE_VEC_EQ(X, expected, 5, "dscal X = 4*X");
}

void test_scopy_basic() {
    printf("\n Testing scopy (float) basic \n");
    
    float X[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float Y[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float expected[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    
    cblas_scopy(5, X, 1, Y, 1);
    
    ASSERT_FLOAT_VEC_EQ(Y, expected, 5, "scopy Y = X");
}

void test_scopy_inc() {
    printf("\n Testing scopy with strides \n");
    
    float X[8] = {1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f, 4.0f, 40.0f};
    float Y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float expected[8] = {1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 4.0f, 0.0f};
    
    cblas_scopy(4, X, 2, Y, 2);
    
    for (int i = 0; i < 8; i++) {
        char msg[100];
        sprintf(msg, "scopy with inc Y[%d]", i);
        ASSERT_FLOAT_EQ(Y[i], expected[i], msg);
    }
}

void test_dcopy_basic() {
    printf("\n Testing dcopy (double) basic \n");
    
    double X[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double Y[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double expected[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    
    cblas_dcopy(5, X, 1, Y, 1);
    
    ASSERT_DOUBLE_VEC_EQ(Y, expected, 5, "dcopy Y = X");
}

void test_sswap_basic() {
    printf("\n Testing sswap (float) basic \n");
    
    float X[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float Y[5] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
    float expected_X[5] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
    float expected_Y[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    
    cblas_sswap(5, X, 1, Y, 1);
    
    ASSERT_FLOAT_VEC_EQ(X, expected_X, 5, "sswap X after swap");
    ASSERT_FLOAT_VEC_EQ(Y, expected_Y, 5, "sswap Y after swap");
}

void test_sswap_inc() {
    printf("\n Testing sswap with strides \n");
    
    float X[8] = {1.0f, 100.0f, 2.0f, 200.0f, 3.0f, 300.0f, 4.0f, 400.0f};
    float Y[8] = {10.0f, 1000.0f, 20.0f, 2000.0f, 30.0f, 3000.0f, 40.0f, 4000.0f};
    float expected_X[8] = {10.0f, 100.0f, 20.0f, 200.0f, 30.0f, 300.0f, 40.0f, 400.0f};
    float expected_Y[8] = {1.0f, 1000.0f, 2.0f, 2000.0f, 3.0f, 3000.0f, 4.0f, 4000.0f};
    
    cblas_sswap(4, X, 2, Y, 2);
    
    for (int i = 0; i < 8; i += 2) {
        char msg1[100], msg2[100];
        sprintf(msg1, "sswap with inc X[%d]", i);
        sprintf(msg2, "sswap with inc Y[%d]", i);
        ASSERT_FLOAT_EQ(X[i], expected_X[i], msg1);
        ASSERT_FLOAT_EQ(Y[i], expected_Y[i], msg2);
    }
}

void test_dswap_basic() {
    printf("\n Testing dswap (double) basic \n");
    
    double X[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double Y[5] = {10.0, 20.0, 30.0, 40.0, 50.0};
    double expected_X[5] = {10.0, 20.0, 30.0, 40.0, 50.0};
    double expected_Y[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    
    cblas_dswap(5, X, 1, Y, 1);
    
    ASSERT_DOUBLE_VEC_EQ(X, expected_X, 5, "dswap X after swap");
    ASSERT_DOUBLE_VEC_EQ(Y, expected_Y, 5, "dswap Y after swap");
}

void test_with_threads() {
    printf("\n Testing with multiple threads \n");
    
    #ifdef USE_OPENBLAS
    int max_threads = openblas_get_num_procs();
    printf("OpenBLAS detected. Max threads: %d\n", max_threads);
    
    for (int threads = 1; threads <= max_threads && threads <= 4; threads++) {
        printf("\nTesting with %d thread(s):\n", threads);
        openblas_set_num_threads(threads);
        
        test_saxpy_basic();
        test_sdot_basic();
        test_snrm2_basic();
        
        printf("Thread test with %d threads completed\n", threads);
    }
    #else
    printf("Not compiled with OpenBLAS, skipping thread tests\n");
    #endif
}

void test_all_level1() {
    printf("\n========== TESTING ALL LEVEL 1 BLAS FUNCTIONS ==========\n");
    
    printf("\n>> Single precision (float):\n");
    test_saxpy_basic();
    test_saxpy_inc();
    test_saxpy_beta();
    test_sdot_basic();
    test_sdot_inc();
    test_snrm2_basic();
    test_snrm2_inc();
    test_sasum_basic();
    test_sasum_inc();
    test_isamax_basic();
    test_isamax_negative();
    test_isamax_inc();
    test_sscal_basic();
    test_sscal_inc();
    test_scopy_basic();
    test_scopy_inc();
    test_sswap_basic();
    test_sswap_inc();
    
    printf("\n>> Double precision (double):\n");
    test_daxpy_basic();
    test_ddot_basic();
    test_dnrm2_basic();
    test_dasum_basic();
    test_idamax_basic();
    test_dscal_basic();
    test_dcopy_basic();
    test_dswap_basic();
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    printf("========================================\n");
    printf("   CBLAS Level 1 Interface Tests\n");
    printf("========================================\n");
    
    #ifdef USE_OPENBLAS
    printf("Testing against: OpenBLAS\n");
    #else
    printf("Testing against: Custom library (with intentional bugs)\n");
    #endif
    
    g_errors = 0;
    g_tests_run = 0;
    
    test_all_level1();
    test_with_threads();
    
    printf("\n========================================\n");
    printf("Tests run: %d\n", g_tests_run);
    
    if (g_errors == 0) {
        printf(GREEN "ALL TESTS PASSED!\n" RESET);
        return 0;
    } else {
        printf(RED "%d TESTS FAILED!\n" RESET, g_errors);
        return 1;
    }
}