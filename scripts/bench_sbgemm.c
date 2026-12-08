/* Time sbgemm_ on the shapes the old kernel was measured with, and on the
 * transa=T, transb=N shapes PyTorch uses for row-major nn.Linear.
 * Correctness is a full compare on small panels and a few points on the
 * timed shapes. alpha=1, beta=0 on the timed shapes, matching Linear.
 */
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
    return t == 'T' || t == 't' || t == 'C' || t == 'c';
}

static float ref_dot(const uint16_t *a, int lda, const uint16_t *b, int ldb,
                     char ta, char tb, int i, int j, int K) {
    float sum = 0.f;
    for (int p = 0; p < K; ++p) {
        uint16_t av = trans_flag(ta) ? a[(int64_t)p + (int64_t)i * lda]
                                     : a[(int64_t)i + (int64_t)p * lda];
        uint16_t bv = trans_flag(tb) ? b[(int64_t)j + (int64_t)p * ldb]
                                     : b[(int64_t)p + (int64_t)j * ldb];
        sum += bf16_to_f32(av) * bf16_to_f32(bv);
    }
    return sum;
}

static void *xalloc(size_t bytes) {
    size_t n = (bytes + 63u) & ~(size_t)63u;
    if (n == 0) n = 64;
    return aligned_alloc(64, n);
}

static int within(float have, float expect) {
    float diff = fabsf(have - expect);
    return !(diff > 1e-3f * (1.f + fabsf(expect)) && diff > 1e-3f);
}

static int check_shape(const char *name, char ta, char tb, int M, int N, int K,
                       float alpha, float beta, int full) {
    int lda = trans_flag(ta) ? K : M;
    int ldb = trans_flag(tb) ? N : K;
    size_t a_n = (size_t)lda * (size_t)(trans_flag(ta) ? M : K);
    size_t b_n = (size_t)ldb * (size_t)(trans_flag(tb) ? K : N);
    size_t c_n = (size_t)M * (size_t)N;
    uint16_t *a = (uint16_t *)xalloc(a_n * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)xalloc(b_n * sizeof(uint16_t));
    float *got = (float *)xalloc(c_n * sizeof(float));
    float *seed = (float *)xalloc(c_n * sizeof(float));
    if (!a || !b || !got || !seed) {
        fprintf(stderr, "oom check %s\n", name);
        free(a); free(b); free(got); free(seed);
        return 1;
    }
    for (size_t i = 0; i < a_n; ++i) a[i] = pattern((int)(i % 100000) + 3);
    for (size_t i = 0; i < b_n; ++i) b[i] = pattern((int)(i % 100000) + 9);
    for (size_t i = 0; i < c_n; ++i) {
        seed[i] = 0.25f * ((int)(i % 7) - 3);
        got[i] = seed[i];
    }
    int ldc = M;
    sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, got, &ldc);
    int points[6][2] = {
        {0, 0}, {1, 1}, {M / 2, N / 2}, {M - 1, N - 1}, {7, 15}, {M - 2, N - 3}
    };
    int npoints = full ? 0 : 6;
    float max_abs = 0.f;
    int failed = 0;
    if (full) {
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < M; ++i) {
                float expect = alpha * ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
                if (beta != 0.f) expect += beta * seed[(int64_t)i + (int64_t)j * ldc];
                float have = got[(int64_t)i + (int64_t)j * ldc];
                float diff = fabsf(have - expect);
                if (diff > max_abs) max_abs = diff;
                if (!within(have, expect)) failed = 1;
            }
        }
    } else {
        for (int p = 0; p < npoints; ++p) {
            int i = points[p][0];
            int j = points[p][1];
            if (i < 0 || j < 0 || i >= M || j >= N) continue;
            float expect = alpha * ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
            if (beta != 0.f) expect += beta * seed[(int64_t)i + (int64_t)j * ldc];
            float have = got[(int64_t)i + (int64_t)j * ldc];
            float diff = fabsf(have - expect);
            if (diff > max_abs) max_abs = diff;
            if (!within(have, expect)) failed = 1;
        }
    }
    printf("CHECK %s %c%c M=%d N=%d K=%d alpha=%g beta=%g max_abs=%g %s\n",
           name, ta, tb, M, N, K, alpha, beta, max_abs, failed ? "FAIL" : "ok");
    fflush(stdout);
    free(a); free(b); free(got); free(seed);
    return failed;
}

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int bench_shape(const char *name, char ta, char tb, int M, int N, int K) {
    int lda = trans_flag(ta) ? K : M;
    int ldb = trans_flag(tb) ? N : K;
    size_t a_n = (size_t)lda * (size_t)(trans_flag(ta) ? M : K);
    size_t b_n = (size_t)ldb * (size_t)(trans_flag(tb) ? K : N);
    size_t c_n = (size_t)M * (size_t)N;
    uint16_t *a = (uint16_t *)xalloc(a_n * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)xalloc(b_n * sizeof(uint16_t));
    float *c = (float *)xalloc(c_n * sizeof(float));
    if (!a || !b || !c) {
        fprintf(stderr, "oom bench %s\n", name);
        free(a); free(b); free(c);
        return 1;
    }
    for (size_t i = 0; i < a_n; ++i) a[i] = pattern((int)(i % 100000) + 3);
    for (size_t i = 0; i < b_n; ++i) b[i] = pattern((int)(i % 100000) + 9);
    memset(c, 0, c_n * sizeof(float));
    float alpha = 1.f, beta = 0.f;
    int ldc = M;
    sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    double best = 1e300;
    for (int rep = 0; rep < 3; ++rep) {
        double t0 = wall_sec();
        sbgemm_(&ta, &tb, &M, &N, &K, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
        double sec = wall_sec() - t0;
        if (sec < best) best = sec;
    }
    double gflops = (2.0 * (double)M * (double)N * (double)K) / best / 1e9;
    int points[6][2] = {
        {0, 0}, {1, 1}, {M / 2, N / 2}, {M - 1, N - 1}, {7, 15}, {M - 2, N - 3}
    };
    float max_abs = 0.f;
    int failed = 0;
    for (int p = 0; p < 6; ++p) {
        int i = points[p][0];
        int j = points[p][1];
        if (i < 0 || j < 0 || i >= M || j >= N) continue;
        float expect = ref_dot(a, lda, b, ldb, ta, tb, i, j, K);
        float have = c[(int64_t)i + (int64_t)j * ldc];
        float diff = fabsf(have - expect);
        if (diff > max_abs) max_abs = diff;
        if (!within(have, expect)) failed = 1;
    }
    printf("PERF name=%s ta=%c tb=%c M=%d N=%d K=%d min_sec=%.4f gflops=%.2f max_abs=%g %s\n",
           name, ta, tb, M, N, K, best, gflops, max_abs, failed ? "FAIL" : "ok");
    fflush(stdout);
    free(a); free(b); free(c);
    return failed;
}

int main(void) {
    const char *threads = getenv("OMP_NUM_THREADS");
    printf("THREADS %s\n", threads ? threads : "default");
    fflush(stdout);
    int failed = 0;
    const char trans_a[4] = {'N', 'T', 'N', 'T'};
    const char trans_b[4] = {'N', 'N', 'T', 'T'};
    for (int t = 0; t < 4; ++t) {
        failed += check_shape("small", trans_a[t], trans_b[t], 33, 40, 36, 1.f, 0.f, 1);
    }
    failed += check_shape("m_path", 'T', 'N', 48, 20, 600, 0.5f, 1.f, 1);
    failed += check_shape("n_path", 'N', 'N', 24, 600, 36, 1.f, 0.f, 1);
    failed += check_shape("edges", 'N', 'T', 18, 19, 7, -1.f, 0.25f, 1);
    if (failed) {
        printf("CHECK_FAIL %d\n", failed);
        return 1;
    }
    printf("CHECK_OK\n");
    fflush(stdout);

    failed += bench_shape("nn_up", 'N', 'N', 176, 14336, 3072);
    failed += bench_shape("nn_down", 'N', 'N', 256, 3072, 14336);
    failed += bench_shape("linear_up_m176", 'T', 'N', 14336, 176, 3072);
    failed += bench_shape("linear_up", 'T', 'N', 14336, 1760, 3072);
    failed += bench_shape("linear_down", 'T', 'N', 3072, 1760, 14336);
    if (failed) {
        printf("PERF_FAIL %d\n", failed);
        return 1;
    }
    printf("PERF_OK\n");
    return 0;
}
