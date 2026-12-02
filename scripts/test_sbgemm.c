#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void sbgemm_(char *transa, char *transb, int *m, int *n, int *k,
             float *alpha, const uint16_t *a, int *lda,
             const uint16_t *b, int *ldb, float *beta, float *c, int *ldc);

static float bf16_to_f32(uint16_t h) {
    uint32_t bits = ((uint32_t)h) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16);
}

static uint16_t pattern(int index) {
    float value = ((index * 17) % 50) / 25.f - 1.f;
    return f32_to_bf16(value);
}

static int trans_flag(char t) {
    return t == 'T' || t == 'C';
}

static float ref_dot(const uint16_t *a, int lda, const uint16_t *b, int ldb,
                     char ta, char tb, int i, int j, int K) {
    float sum = 0.f;
    for (int p = 0; p < K; ++p) {
        uint16_t av = trans_flag(ta) ? a[p + (int64_t)i * lda] : a[i + (int64_t)p * lda];
        uint16_t bv = trans_flag(tb) ? b[j + (int64_t)p * ldb] : b[p + (int64_t)j * ldb];
        sum += bf16_to_f32(av) * bf16_to_f32(bv);
    }
    return sum;
}

static int check_case(char ta, char tb, int M, int N, int K, float alpha, float beta) {
    int lda = trans_flag(ta) ? K : M;
    int ldb = trans_flag(tb) ? N : K;
    int a_n = lda * (trans_flag(ta) ? M : K);
    int b_n = ldb * (trans_flag(tb) ? K : N);
    uint16_t a[128 * 128];
    uint16_t b[128 * 128];
    float got[128 * 128];
    float expect[128 * 128];
    if (M > 128 || N > 128 || K > 128 || a_n > 128 * 128 || b_n > 128 * 128) {
        fprintf(stderr, "case too large\n");
        return 1;
    }
    for (int i = 0; i < a_n; ++i) a[i] = pattern(i + 3);
    for (int i = 0; i < b_n; ++i) b[i] = pattern(i + 9);
    for (int i = 0; i < M * N; ++i) {
        got[i] = 0.25f * ((i % 7) - 3);
        expect[i] = got[i];
    }
    int ldc = M;
    sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, got, &ldc);
    float max_abs = 0.f;
    int worst_i = 0, worst_j = 0;
    float worst_got = 0.f, worst_expect = 0.f;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            float acc = ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
            float value = alpha * acc;
            if (beta != 0.f) value += beta * expect[(int64_t)i + (int64_t)j * ldc];
            float have = got[(int64_t)i + (int64_t)j * ldc];
            float diff = fabsf(have - value);
            if (diff > max_abs) {
                max_abs = diff;
                worst_i = i;
                worst_j = j;
                worst_got = have;
                worst_expect = value;
            }
        }
    }
    printf("CASE %c%c M=%d N=%d K=%d alpha=%g beta=%g max_abs=%g at %d,%d got=%g expect=%g\n",
           ta, tb, M, N, K, alpha, beta, max_abs, worst_i, worst_j, worst_got, worst_expect);
    if (max_abs > 1e-3f) {
        fprintf(stderr, "FAIL %c%c M=%d N=%d K=%d\n", ta, tb, M, N, K);
        return 1;
    }
    return 0;
}

static int check_point(const uint16_t *a, int lda, const uint16_t *b, int ldb,
                       char ta, char tb, float *got, float *seed, int ldc,
                       int i, int j, int K, float alpha, float beta) {
    float acc = ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
    float value = alpha * acc;
    if (beta != 0.f) value += beta * seed[(int64_t)i + (int64_t)j * ldc];
    float have = got[(int64_t)i + (int64_t)j * ldc];
    float diff = fabsf(have - value);
    float tol = 1e-3f * (1.f + fabsf(value));
    if (diff > tol && diff > 1e-3f) {
        fprintf(stderr, "FAIL point %c%c i=%d j=%d got=%g expect=%g diff=%g\n",
                ta, tb, i, j, have, value, diff);
        return 1;
    }
    return 0;
}

static int check_heap(char ta, char tb, int M, int N, int K, float alpha, float beta, int full) {
    int lda = trans_flag(ta) ? K : M;
    int ldb = trans_flag(tb) ? N : K;
    size_t a_n = (size_t)lda * (trans_flag(ta) ? M : K);
    size_t b_n = (size_t)ldb * (trans_flag(tb) ? K : N);
    size_t c_n = (size_t)M * N;
    uint16_t *a = (uint16_t *)malloc(a_n * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)malloc(b_n * sizeof(uint16_t));
    float *got = (float *)malloc(c_n * sizeof(float));
    float *seed = (float *)malloc(c_n * sizeof(float));
    if (!a || !b || !got || !seed) {
        fprintf(stderr, "oom\n");
        free(a); free(b); free(got); free(seed);
        return 1;
    }
    for (size_t i = 0; i < a_n; ++i) a[i] = pattern((int)i + 3);
    for (size_t i = 0; i < b_n; ++i) b[i] = pattern((int)i + 9);
    for (size_t i = 0; i < c_n; ++i) {
        seed[i] = 0.25f * ((int)(i % 7) - 3);
        got[i] = seed[i];
    }
    int ldc = M;
    sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, got, &ldc);
    int failed = 0;
    if (full) {
        float max_abs = 0.f;
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < M; ++i) {
                float acc = ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
                float value = alpha * acc;
                if (beta != 0.f) value += beta * seed[(int64_t)i + (int64_t)j * ldc];
                float diff = fabsf(got[(int64_t)i + (int64_t)j * ldc] - value);
                if (diff > max_abs) max_abs = diff;
                if (diff > 1e-3f * (1.f + fabsf(value)) && diff > 1e-3f) failed = 1;
            }
        }
        printf("HEAP %c%c M=%d N=%d K=%d alpha=%g beta=%g max_abs=%g\n",
               ta, tb, M, N, K, alpha, beta, max_abs);
    } else {
        int points[4][2] = {{0, 0}, {M / 2, N / 2}, {M - 1, N - 1}, {1, N - 2}};
        float max_abs = 0.f;
        for (int p = 0; p < 4; ++p) {
            int i = points[p][0];
            int j = points[p][1];
            if (j < 0) j = 0;
            float acc = ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
            float value = alpha * acc;
            if (beta != 0.f) value += beta * seed[(int64_t)i + (int64_t)j * ldc];
            float diff = fabsf(got[(int64_t)i + (int64_t)j * ldc] - value);
            if (diff > max_abs) max_abs = diff;
            failed += check_point(a, lda, b, ldb, ta, tb, got, seed, ldc, i, j, K, alpha, beta);
        }
        printf("SPOT %c%c M=%d N=%d K=%d alpha=%g beta=%g max_abs=%g\n",
               ta, tb, M, N, K, alpha, beta, max_abs);
    }
    free(a); free(b); free(got); free(seed);
    if (failed) fprintf(stderr, "FAIL heap %c%c M=%d N=%d K=%d\n", ta, tb, M, N, K);
    return failed ? 1 : 0;
}

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int bench_case(int M, int N, int K) {
    char ta = 'N', tb = 'N';
    int lda = M, ldb = K, ldc = M;
    size_t a_n = (size_t)M * K;
    size_t b_n = (size_t)K * N;
    size_t c_n = (size_t)M * N;
    uint16_t *a = (uint16_t *)malloc(a_n * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)malloc(b_n * sizeof(uint16_t));
    float *c = (float *)malloc(c_n * sizeof(float));
    if (!a || !b || !c) {
        fprintf(stderr, "oom bench\n");
        free(a); free(b); free(c);
        return 1;
    }
    for (size_t i = 0; i < a_n; ++i) a[i] = pattern((int)(i % 100000) + 3);
    for (size_t i = 0; i < b_n; ++i) b[i] = pattern((int)(i % 100000) + 9);
    memset(c, 0, c_n * sizeof(float));
    float alpha = 1.f, beta = 0.f;
    sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    double t0 = wall_sec();
    sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    double sec = wall_sec() - t0;
    double gflops = (2.0 * (double)M * (double)N * (double)K) / sec / 1e9;
    printf("PERF M=%d N=%d K=%d sec=%.4f gflops=%.2f\n", M, N, K, sec, gflops);
    int failed = check_point(a, lda, b, ldb, ta, tb, c, c, ldc, 0, 0, K, alpha, 0.f);
    failed += check_point(a, lda, b, ldb, ta, tb, c, c, ldc, M / 2, N / 2, K, alpha, 0.f);
    failed += check_point(a, lda, b, ldb, ta, tb, c, c, ldc, M - 1, N - 1, K, alpha, 0.f);
    free(a); free(b); free(c);
    return failed ? 1 : 0;
}

int main(void) {
    int failed = 0;
    const char trans[4] = {'N', 'T', 'N', 'T'};
    const char transb[4] = {'N', 'N', 'T', 'T'};
    int shapes[][3] = {
        {1, 1, 1}, {2, 8, 4}, {2, 8, 5}, {3, 9, 7}, {8, 16, 16}, {7, 6, 3},
        {16, 16, 32}, {15, 15, 9}, {8, 24, 8}
    };
    int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    for (int s = 0; s < nshapes; ++s) {
        for (int t = 0; t < 4; ++t) {
            failed += check_case(trans[t], transb[t], shapes[s][0], shapes[s][1], shapes[s][2], 1.f, 0.f);
            failed += check_case(trans[t], transb[t], shapes[s][0], shapes[s][1], shapes[s][2], 0.5f, 1.f);
        }
    }
    int heap[][3] = {
        {8, 256, 512}, {16, 257, 520}, {24, 40, 12}, {9, 17, 6}
    };
    int nheap = (int)(sizeof(heap) / sizeof(heap[0]));
    for (int s = 0; s < nheap; ++s) {
        for (int t = 0; t < 4; ++t) {
            failed += check_heap(trans[t], transb[t], heap[s][0], heap[s][1], heap[s][2], 1.f, 0.f, 1);
            failed += check_heap(trans[t], transb[t], heap[s][0], heap[s][1], heap[s][2], 0.5f, 1.f, 1);
        }
    }
    if (failed) {
        fprintf(stderr, "SELFTEST_FAIL %d\n", failed);
        return 1;
    }
    printf("SELFTEST_OK\n");
    failed += bench_case(176, 14336, 3072);
    failed += bench_case(256, 3072, 14336);
    if (failed) {
        fprintf(stderr, "PERF_FAIL %d\n", failed);
        return 1;
    }
    printf("PERF_OK\n");
    return 0;
}
