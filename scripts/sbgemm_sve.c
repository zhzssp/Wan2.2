/* sbgemm_ for Kunpeng compute nodes.
 * Column-major, A/B bfloat16, C/alpha/beta fp32.
 *
 * The compute node (cn12039 class) has SVE 512-bit, 32 KiB L1d per core,
 * 768 KiB L2 per core, and no L3. Sixteen NUMA nodes are populated, 38 cores
 * each. kutacc::bf16_packed_gemm packs A and B once per tile, then multiplies
 * the packed panels. Its default tile search forces
 * (N / tile_n) * (K / tile_k) == 32 and tile_k near 2048. That matches a
 * 32-thread job, but for TI2V-5B FFN (N=14336, K=3072) it picks a 448 x 3072
 * weight panel, 2.75 MB, which is larger than this L2.
 *
 * This kernel keeps the sbgemm_ ABI and the measured BFMMLA layout, and uses
 * the same pack-then-multiply idea with panels that fit the caches:
 *   B panel  NC x KC = 256 x 512 bf16 = 256 KiB, reused down M, fits in L2.
 *   A strip  8 x 512 bf16 = 8 KiB, plus one 16-column B slice of 16 KiB,
 *   which is the working set of the inner kernel and fits in L1.
 * Each thread packs its own panels so the packed bytes are first-touched on
 * that thread's NUMA node. SME bfmopa is not used.
 *
 * Login nodes have no SVE; they stay on the scalar path.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>

#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_BF16)
#include <arm_sve.h>
#include <omp.h>
#define SBGEMM_HAS_BFMMLA 1
#endif

enum { SBGEMM_NC = 256, SBGEMM_KC = 512 };

static int calls = 0;

static float bf16_to_f32(uint16_t h) {
    uint32_t bits = ((uint32_t)h) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int transposed(char t) {
    return t == 'T' || t == 't' || t == 'C' || t == 'c';
}

static uint16_t load_a(const uint16_t *a, int lda, int trans, int i, int p, int M, int K) {
    if ((unsigned)i >= (unsigned)M || (unsigned)p >= (unsigned)K) return 0;
    if (trans) return a[(int64_t)p + (int64_t)i * lda];
    return a[(int64_t)i + (int64_t)p * lda];
}

static uint16_t load_b(const uint16_t *b, int ldb, int trans, int p, int j, int K, int N) {
    if ((unsigned)p >= (unsigned)K || (unsigned)j >= (unsigned)N) return 0;
    if (trans) return b[(int64_t)j + (int64_t)p * ldb];
    return b[(int64_t)p + (int64_t)j * ldb];
}

static void store_c(float *c, int ldc, int i, int j, float acc, float alpha, float beta) {
    float *out = &c[(int64_t)i + (int64_t)j * ldc];
    float value = alpha * acc;
    if (beta != 0.f) value += beta * (*out);
    *out = value;
}

static void panel_scalar(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc,
    int i0, int i1, int j0, int j1, int p0, int p1) {
    for (int j = j0; j < j1; ++j) {
        for (int i = i0; i < i1; ++i) {
            float sum = 0.f;
            for (int p = p0; p < p1; ++p) {
                sum += bf16_to_f32(load_a(a, lda, trans_a, i, p, M, K))
                     * bf16_to_f32(load_b(b, ldb, trans_b, p, j, K, N));
            }
            store_c(c, ldc, i, j, sum, alpha, beta);
        }
    }
}

static void sbgemm_scalar(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc) {
    panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc,
                 0, M, 0, N, 0, K);
}

#if SBGEMM_HAS_BFMMLA
/* Eight bf16 of one row-pair (row0 k0..k3, row1 k0..k3), repeated into the
 * four 128-bit segments. svdup_laneq needs SME2, which this node does not
 * have, so the repeat is a base-SVE table lookup.
 */
static svuint16_t a_repeat_index(void) {
    uint16_t idx[32] __attribute__((aligned(64)));
    for (int s = 0; s < 4; ++s) {
        for (int t = 0; t < 8; ++t) idx[8 * s + t] = (uint16_t)t;
    }
    return svld1_u16(svptrue_b16(), idx);
}

static svbfloat16_t load_a_broadcast(const uint16_t *ap, svuint16_t idx) {
    svuint16_t raw = svld1_u16(svptrue_pat_b16(SV_VL8), ap);
    return svreinterpret_bf16_u16(svtbl_u16(raw, idx));
}

static void store_tile(svfloat32_t acc, float *c, int ldc, int i, int j,
                       float alpha, float beta) {
    float tmp[16] __attribute__((aligned(64)));
    svst1_f32(svptrue_b32(), tmp, acc);
    for (int s = 0; s < 4; ++s) {
        int col = j + 2 * s;
        store_c(c, ldc, i, col, tmp[4 * s + 0], alpha, beta);
        store_c(c, ldc, i, col + 1, tmp[4 * s + 1], alpha, beta);
        store_c(c, ldc, i + 1, col, tmp[4 * s + 2], alpha, beta);
        store_c(c, ldc, i + 1, col + 1, tmp[4 * s + 3], alpha, beta);
    }
}

/* A: 4 row-pairs x (kc_pad/4) chunks of 8 bf16. */
static void pack_a8(
    uint16_t *dst, const uint16_t *a, int lda, int trans, int M, int K,
    int i0, int p0, int kc) {
    int kc_pad = (kc + 3) & ~3;
    int steps = kc_pad >> 2;
    for (int r = 0; r < 4; ++r) {
        for (int step = 0; step < steps; ++step) {
            uint16_t *out = dst + ((size_t)r * steps + step) * 8;
            int p = step << 2;
            for (int t = 0; t < 4; ++t) {
                int kk = p + t;
                if (kk < kc) {
                    out[t] = load_a(a, lda, trans, i0 + 2 * r, p0 + kk, M, K);
                    out[4 + t] = load_a(a, lda, trans, i0 + 2 * r + 1, p0 + kk, M, K);
                } else {
                    out[t] = 0;
                    out[4 + t] = 0;
                }
            }
        }
    }
}

/* B: each 8-column block is (kc_pad/4) chunks of 32 bf16, the BFMMLA layout
 * measured on cn12039. Segment s holds k0..k3 of column 2s, then of 2s+1.
 */
static void pack_b8(
    uint16_t *dst, const uint16_t *b, int ldb, int trans, int K, int N,
    int j0, int p0, int kc, int nblocks) {
    int kc_pad = (kc + 3) & ~3;
    int steps = kc_pad >> 2;
    for (int block = 0; block < nblocks; ++block) {
        int j = j0 + 8 * block;
        for (int step = 0; step < steps; ++step) {
            uint16_t *out = dst + ((size_t)block * steps + step) * 32;
            int p = step << 2;
            for (int s = 0; s < 4; ++s) {
                int col0 = j + 2 * s;
                int col1 = col0 + 1;
                for (int t = 0; t < 4; ++t) {
                    int kk = p + t;
                    if (kk < kc) {
                        out[8 * s + t] = load_b(b, ldb, trans, p0 + kk, col0, K, N);
                        out[8 * s + 4 + t] = load_b(b, ldb, trans, p0 + kk, col1, K, N);
                    } else {
                        out[8 * s + t] = 0;
                        out[8 * s + 4 + t] = 0;
                    }
                }
            }
        }
    }
}

static void kernel_8x8(
    const uint16_t *apack, const uint16_t *bpack, int kc_pad,
    float *c, int ldc, int i, int j, float alpha, float beta) {
    int steps = kc_pad >> 2;
    svuint16_t idx = a_repeat_index();
    svfloat32_t a0 = svdup_n_f32(0.f);
    svfloat32_t a1 = svdup_n_f32(0.f);
    svfloat32_t a2 = svdup_n_f32(0.f);
    svfloat32_t a3 = svdup_n_f32(0.f);
    for (int step = 0; step < steps; ++step) {
        svbfloat16_t vb = svld1_bf16(svptrue_b16(), (const __bf16 *)(bpack + (size_t)step * 32));
        a0 = svbfmmla_f32(a0, load_a_broadcast(apack + ((size_t)0 * steps + step) * 8, idx), vb);
        a1 = svbfmmla_f32(a1, load_a_broadcast(apack + ((size_t)1 * steps + step) * 8, idx), vb);
        a2 = svbfmmla_f32(a2, load_a_broadcast(apack + ((size_t)2 * steps + step) * 8, idx), vb);
        a3 = svbfmmla_f32(a3, load_a_broadcast(apack + ((size_t)3 * steps + step) * 8, idx), vb);
    }
    store_tile(a0, c, ldc, i, j, alpha, beta);
    store_tile(a1, c, ldc, i + 2, j, alpha, beta);
    store_tile(a2, c, ldc, i + 4, j, alpha, beta);
    store_tile(a3, c, ldc, i + 6, j, alpha, beta);
}

static void kernel_8x16(
    const uint16_t *apack, const uint16_t *bpack, int kc_pad,
    float *c, int ldc, int i, int j, float alpha, float beta) {
    int steps = kc_pad >> 2;
    const uint16_t *b1 = bpack + (size_t)steps * 32;
    svuint16_t idx = a_repeat_index();
    svfloat32_t a0 = svdup_n_f32(0.f);
    svfloat32_t a1 = svdup_n_f32(0.f);
    svfloat32_t a2 = svdup_n_f32(0.f);
    svfloat32_t a3 = svdup_n_f32(0.f);
    svfloat32_t b0 = svdup_n_f32(0.f);
    svfloat32_t b1v = svdup_n_f32(0.f);
    svfloat32_t b2 = svdup_n_f32(0.f);
    svfloat32_t b3 = svdup_n_f32(0.f);
    for (int step = 0; step < steps; ++step) {
        svbfloat16_t vb0 = svld1_bf16(svptrue_b16(), (const __bf16 *)(bpack + (size_t)step * 32));
        svbfloat16_t vb1 = svld1_bf16(svptrue_b16(), (const __bf16 *)(b1 + (size_t)step * 32));
        svbfloat16_t va0 = load_a_broadcast(apack + ((size_t)0 * steps + step) * 8, idx);
        svbfloat16_t va1 = load_a_broadcast(apack + ((size_t)1 * steps + step) * 8, idx);
        svbfloat16_t va2 = load_a_broadcast(apack + ((size_t)2 * steps + step) * 8, idx);
        svbfloat16_t va3 = load_a_broadcast(apack + ((size_t)3 * steps + step) * 8, idx);
        a0 = svbfmmla_f32(a0, va0, vb0);
        b0 = svbfmmla_f32(b0, va0, vb1);
        a1 = svbfmmla_f32(a1, va1, vb0);
        b1v = svbfmmla_f32(b1v, va1, vb1);
        a2 = svbfmmla_f32(a2, va2, vb0);
        b2 = svbfmmla_f32(b2, va2, vb1);
        a3 = svbfmmla_f32(a3, va3, vb0);
        b3 = svbfmmla_f32(b3, va3, vb1);
    }
    store_tile(a0, c, ldc, i, j, alpha, beta);
    store_tile(a1, c, ldc, i + 2, j, alpha, beta);
    store_tile(a2, c, ldc, i + 4, j, alpha, beta);
    store_tile(a3, c, ldc, i + 6, j, alpha, beta);
    store_tile(b0, c, ldc, i, j + 8, alpha, beta);
    store_tile(b1v, c, ldc, i + 2, j + 8, alpha, beta);
    store_tile(b2, c, ldc, i + 4, j + 8, alpha, beta);
    store_tile(b3, c, ldc, i + 6, j + 8, alpha, beta);
}

static void sbgemm_packed(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc) {
    const size_t asize = (size_t)8 * SBGEMM_KC;
    const size_t bsize = (size_t)SBGEMM_NC * SBGEMM_KC;
    #pragma omp parallel
    {
        uint16_t *abuf = (uint16_t *)aligned_alloc(64, asize * sizeof(uint16_t));
        uint16_t *bbuf = (uint16_t *)aligned_alloc(64, bsize * sizeof(uint16_t));
        #pragma omp for schedule(static)
        for (int j0 = 0; j0 < N; j0 += SBGEMM_NC) {
            int nc = N - j0;
            if (nc > SBGEMM_NC) nc = SBGEMM_NC;
            if (!abuf || !bbuf) {
                panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                             beta, c, ldc, 0, M, j0, j0 + nc, 0, K);
                continue;
            }
            int i_vec = M & ~7;
            for (int p0 = 0; p0 < K; p0 += SBGEMM_KC) {
                int kc = K - p0;
                if (kc > SBGEMM_KC) kc = SBGEMM_KC;
                int kc_pad = (kc + 3) & ~3;
                int nblocks = nc >> 3;
                float beta_panel = (p0 == 0) ? beta : 1.f;
                pack_b8(bbuf, b, ldb, trans_b, K, N, j0, p0, kc, nblocks);
                int steps = kc_pad >> 2;
                for (int i0 = 0; i0 < i_vec; i0 += 8) {
                    pack_a8(abuf, a, lda, trans_a, M, K, i0, p0, kc);
                    int block = 0;
                    int j = j0;
                    while (block + 1 < nblocks) {
                        kernel_8x16(abuf, bbuf + ((size_t)block * steps) * 32, kc_pad,
                                    c, ldc, i0, j, alpha, beta_panel);
                        block += 2;
                        j += 16;
                    }
                    if (block < nblocks) {
                        kernel_8x8(abuf, bbuf + ((size_t)block * steps) * 32, kc_pad,
                                   c, ldc, i0, j, alpha, beta_panel);
                        block += 1;
                        j += 8;
                    }
                    if (j < j0 + nc) {
                        panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                                     beta_panel, c, ldc, i0, i0 + 8, j, j0 + nc, p0, p0 + kc);
                    }
                }
                if (i_vec < M) {
                    panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                                 beta_panel, c, ldc, i_vec, M, j0, j0 + nc, p0, p0 + kc);
                }
            }
        }
        free(abuf);
        free(bbuf);
    }
}

static void sbgemm_sve(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc) {
    if (svcntb() != 64) {
        sbgemm_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    sbgemm_packed(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
}
#endif

static int sve_hardware(void) {
    return (getauxval(16) & (1UL << 22)) != 0;
}

__attribute__((constructor))
static void sbgemm_loaded(void) {
    fprintf(stderr, "SVE_SBGEMM loaded sve_hw=%d packed_nc=%d packed_kc=%d\n",
            sve_hardware(), SBGEMM_NC, SBGEMM_KC);
    fflush(stderr);
}

__attribute__((visibility("default")))
void sbgemm_(
    char *transa, char *transb, int *m, int *n, int *k,
    float *alpha, const uint16_t *a, int *lda,
    const uint16_t *b, int *ldb, float *beta, float *c, int *ldc) {
    int M = *m, N = *n, K = *k;
    int seen = __sync_add_and_fetch(&calls, 1);
    if (seen <= 2) {
        fprintf(stderr, "SVE_SBGEMM call %d M=%d N=%d K=%d ta=%c tb=%c\n",
                seen, M, N, K, *transa, *transb);
        fflush(stderr);
    }
    if (M <= 0 || N <= 0 || K < 0) return;
#if SBGEMM_HAS_BFMMLA
    if (sve_hardware()) {
        sbgemm_sve(transposed(*transa), transposed(*transb), M, N, K,
                   *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
        return;
    }
#else
    (void)seen;
#endif
    sbgemm_scalar(transposed(*transa), transposed(*transb), M, N, K,
                  *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
}
