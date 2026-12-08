/* sbgemm_：计算节点上的 bf16 GEMM。流程图在 docs/sbgemm_sve_flow.drawio。
 *
 * 从上往下读这份文件，顺序就是一次调用的顺序：
 *
 *   sbgemm_                  Fortran 入口，只导出这一个符号
 *     sve_hardware / svcntb  没有 512 位 SVE 时，整次调用走 sbgemm_scalar
 *     sbgemm_packed          决定这一次切 M 还是切 N
 *       sbgemm_parallel_n    每个线程拿连续的列
 *       sbgemm_parallel_m    每个线程拿连续的行，整组核共用一块 B
 *         run_row8           两条路径都从这里进入微核
 *           pack_a8_contig   把 8 行收成 bfmmla 要的排布
 *           kernel_8x16      8 行 × 16 列
 *           kernel_8x8       剩下的 8 行 × 8 列
 *           panel_scalar     不满 8 列的尾巴，以及没有 SVE 时的整矩阵
 *
 * 机器（AGENT.md，cn12040 / 72F5 这一档）：每个核 L1d 32 KiB、L2 768 KiB，
 * 没有核间共享的 L3。L2 是这颗核私有的。一次调用假定整个 OpenMP 团队已经
 * 绑在同一个带核 NUMA 上。这份源码自己不绑核，也不把矩阵搬到 HBM。
 *
 * 微核用的指令是 SVE bfmmla，fp32 累加。512 位寄存器是 4 个互不相通的
 * 128 位段。一段的字节顺序是在 cn12039 上量出来的：
 *
 *   A 段 8 个 bf16：[第 0 行 k0 k1 k2 k3 | 第 1 行 k0 k1 k2 k3]
 *   B 段 8 个 bf16：[第 0 列 k0 k1 k2 k3 | 第 1 列 k0 k1 k2 k3]
 *   结果 4 个 fp32： [c00, c01, c10, c11]
 *
 * 一段是 2×4 乘 4×2。四个段合起来是 2 行 × 8 列。四个行对乘同一份 B 是
 * 8×8（kernel_8x8）。同一份 A 再乘下一块 B 是 8×16（kernel_8x16）。
 * 节点没有 SME2，svdup_laneq 编译不过，A 的四段复制用 svtbl。
 *
 * PyTorch 的 nn.Linear 在结果按行连续时会把操作数对调再进来：
 * transa=T，transb=N，M = 输出通道，N = token 数，A 是权重，B 是激活。
 * 上投影一次真实调用是 M=14336，N=1760，K=3072。37 个线程时它走按 M 切。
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

enum {
    /* 列方向一块面板。B 面板是 NC×KC 个 bf16 = 256×512×2 = 256 KiB，
     * 放得进一颗核的 768 KiB L2，沿这颗核负责的那些行反复使用。 */
    SBGEMM_NC = 256,
    /* K 方向一次切多长。8 行 A 是 8×512×2 = 8 KiB，配上 16 列 B
     * 16×512×2 = 16 KiB，微核同时捏着的是 24 KiB，放进 32 KiB 的 L1d。
     * KC 再加倍就是 48 KiB，L1 放不下。512 也能整除 FFN 的 3072 和 14336。 */
    SBGEMM_KC = 512,
    /* 768 KiB 里留 128 KiB 给 A 窄条和预取，剩下 640 KiB 分给 B 面板和
     * 这颗核自己的 C 条带。l2_mc() 用这个数算出 384 行。 */
    SBGEMM_L2_BUDGET = 640 * 1024
};

/* 进程里 sbgemm_ 被调用的次数。只为了前两次在 stderr 上打形状。 */
static int calls = 0;

/* bf16 的 16 位原样放到 fp32 的高 16 位，低 16 位补 0。
 * bf16 乘积在 fp32 里是精确的，和标量路径的差别只在加法顺序。 */
static float bf16_to_f32(uint16_t h) {
    uint32_t bits = ((uint32_t)h) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* BLAS 的 trans 字符。'T' 和 'C' 在实数里都是转置。 */
static int transposed(char t) {
    return t == 'T' || t == 't' || t == 'C' || t == 'c';
}

/* 读 A 的逻辑元素 (i, p)，i 是行、p 是 K。越界返回 0，这样打包可以把
 * M 补到 8 的倍数、把 K 补到 4 的倍数，点积不变。
 *
 * 列主序：
 *   trans=0  A 是 M×K，元素 (i,p) 在 a[i + p*lda]，lda >= M
 *   trans=1  A 是 K×M，元素 (i,p) 在 a[p + i*lda]，lda >= K
 * nn.Linear 的权重走 trans=1，同一个 i 上的 K 是连续的 2 字节。 */
static uint16_t load_a(const uint16_t *a, int lda, int trans, int i, int p, int M, int K) {
    if ((unsigned)i >= (unsigned)M || (unsigned)p >= (unsigned)K) return 0;
    if (trans) return a[(int64_t)p + (int64_t)i * lda];
    return a[(int64_t)i + (int64_t)p * lda];
}

/* 读 B 的逻辑元素 (p, j)，p 是 K、j 是列。越界同样返回 0。
 *
 *   trans=0  B 是 K×N，元素 (p,j) 在 b[p + j*ldb]，lda 那一列上的 K 连续
 *   trans=1  B 是 N×K，元素 (p,j) 在 b[j + p*ldb]
 * nn.Linear 的激活走 trans=0。 */
static uint16_t load_b(const uint16_t *b, int ldb, int trans, int p, int j, int K, int N) {
    if ((unsigned)p >= (unsigned)K || (unsigned)j >= (unsigned)N) return 0;
    if (trans) return b[(int64_t)j + (int64_t)p * ldb];
    return b[(int64_t)p + (int64_t)j * ldb];
}

/* 把一块点积写进列主序的 C。C[i,j] 在 c[i + j*ldc]，相邻两列相距 ldc。
 * 微核的累加器里是纯点积，alpha 和 beta 只在这里乘：
 *   beta == 0 时不读旧的 C，写成 alpha * acc
 *   否则写成 alpha * acc + beta * C
 * K 被切成多段时，第一段用调用方的 beta，后面的段把 beta 当成 1，
 * 于是各段加起来仍是 alpha * 完整点积 + beta * 调用前的 C。 */
static void store_c(float *c, int ldc, int i, int j, float acc, float alpha, float beta) {
    float *out = &c[(int64_t)i + (int64_t)j * ldc];
    float value = alpha * acc;
    if (beta != 0.f) value += beta * (*out);
    *out = value;
}

/* 标量三重循环，覆盖半开区间 [i0,i1) × [j0,j1) × [p0,p1)。
 * 三条用途：没有 SVE 时算整张矩阵；M 或 N 不是 8 的倍数时算尾巴；
 * 某一段 K 上，向量核算完 8 的倍数列之后剩下的那几列。
 * 它读原始的 A、B，不经过打包缓冲。 */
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
/* 拷 8 个字节，也就是 4 个 bf16。中间落在 uint64_t 上，源地址不要求对齐。
 * pack_a8_contig / pack_b8_contig 用它走 nn.Linear 那种 K 连续的边。 */
static inline void copy8(void *dst, const void *src) {
    uint64_t tmp;
    memcpy(&tmp, src, sizeof(tmp));
    memcpy(dst, &tmp, sizeof(tmp));
}

/* 一颗核在按住一整块 256 列的 B 面板时，自己还能留下多少行 C。
 *
 *   B 的字节数 = nc * 512 * 2
 *   预算剩下的给 C。一行 C = nc 个 fp32 = nc * 4 字节
 *   mc 再向下取成 16 的倍数，因为按 M 切时每次分出去 8 行，
 *   两轮 8 行对齐到 16，静态划分才能把整波行正好分完。
 *
 * nc=256 时：B = 262144 字节，预算 655360-262144 = 393216，
 * 一行 1024 字节，393216/1024 = 384，384 已经是 16 的倍数。
 * 384 行 C 是 384*256*4 = 384 KiB，加上 256 KiB 的 B，正好用满 640 KiB。
 *
 * 调用点固定传入 SBGEMM_NC，不传入最后一块较窄的面板。窄面板的 C 更小，
 * 按满宽算出来的行数仍然放得下。 */
static int l2_mc(int nc) {
    if (nc < 1) nc = 1;
    int b_bytes = nc * SBGEMM_KC * 2;
    int budget = SBGEMM_L2_BUDGET - b_bytes;
    int row_bytes = nc * 4;
    if (budget < row_bytes * 16) budget = row_bytes * 16;
    int mc = budget / row_bytes;
    mc &= ~15;
    if (mc < 16) mc = 16;
    return mc;
}

/* 每个 OpenMP 线程一份打包缓冲，第一次在那个线程里分配并写入，
 * 页就落在那个线程当时所在的 NUMA。之后同一次进程里的调用继续用。
 * abuf 装 8 行 × KC 个 bf16。bbuf 只在按 N 切时使用，装 NC × KC。
 * 按 M 切的 B 是这一次调用里全体线程共用的另一块，不放在这里。 */
static __thread uint16_t *tls_abuf;
static __thread uint16_t *tls_bbuf;

static uint16_t *ensure_tls(uint16_t **slot, size_t count) {
    if (!*slot) *slot = (uint16_t *)aligned_alloc(64, count * sizeof(uint16_t));
    return *slot;
}

/* svtbl 的下标：32 个 uint16，四个 128 位段里都是 0,1,2,3,4,5,6,7。
 * load_a_broadcast 先只载入 8 个 bf16，再按这张表复制到四个段。
 * 每个段因此拿到同一份「两行 × 4 个 K」。
 * 下标在每次进入 kernel_8x8 / kernel_8x16 时建一次，不在 K 循环里面建。 */
static svuint16_t a_repeat_index(void) {
    uint16_t idx[32] __attribute__((aligned(64)));
    for (int s = 0; s < 4; ++s) {
        for (int t = 0; t < 8; ++t) idx[8 * s + t] = (uint16_t)t;
    }
    return svld1_u16(svptrue_b16(), idx);
}

/* ap 指向打包好的 8 个 bf16：前 4 个是第 0 行的 k0..k3，后 4 个是第 1 行的。
 * SV_VL8 只载入这 8 个，svtbl 把它铺成 512 位。 */
static svbfloat16_t load_a_broadcast(const uint16_t *ap, svuint16_t idx) {
    svuint16_t raw = svld1_u16(svptrue_pat_b16(SV_VL8), ap);
    return svreinterpret_bf16_u16(svtbl_u16(raw, idx));
}

/* 把一条 bfmmla 累加器写回 2 行 × 8 列。
 * 寄存器里 16 个 fp32，第 s 个 128 位段是：
 *   tmp[4*s+0] = C[i,     j+2*s]
 *   tmp[4*s+1] = C[i,     j+2*s+1]
 *   tmp[4*s+2] = C[i+1,   j+2*s]
 *   tmp[4*s+3] = C[i+1,   j+2*s+1]
 * 四个段的列对是 (0,1)(2,3)(4,5)(6,7)，合成 8 列。
 * 列与列在内存里不相邻，所以逐个元素走 store_c。 */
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

/* 一个行对、一个 K 步，写出 bfmmla 的 A 段要的 8 个 bf16。
 * step 从 0 计，这一步的 K 起点是 step*4，相对当前 K 片段的 p0。
 * kk >= kc 的位置写 0，把这段 K 补到 4 的倍数。行号越过 M 时 load_a 也返回 0。 */
static void pack_a_pair_scalar(
    uint16_t *out, const uint16_t *a, int lda, int trans, int M, int K,
    int row, int p0, int kc, int step) {
    int p = step << 2;
    for (int t = 0; t < 4; ++t) {
        int kk = p + t;
        if (kk < kc) {
            out[t] = load_a(a, lda, trans, row, p0 + kk, M, K);
            out[4 + t] = load_a(a, lda, trans, row + 1, p0 + kk, M, K);
        } else {
            out[t] = 0;
            out[4 + t] = 0;
        }
    }
}

/* 把 8 行 × kc 个 K 收成 4 个行对。
 * 内存顺序：行对 0 的全部 K 步，然后行对 1，再 2，再 3。
 * 行对 r、第 step 步的 8 个 bf16 从 dst[(r * steps + step) * 8] 开始。
 * kernel_8x8 / kernel_8x16 按同一个下标去取。
 * steps = kc_pad/4，kc_pad 是把 kc 向上补到 4 的倍数。 */
static void pack_a8(
    uint16_t *dst, const uint16_t *a, int lda, int trans, int M, int K,
    int i0, int p0, int kc) {
    int kc_pad = (kc + 3) & ~3;
    int steps = kc_pad >> 2;
    for (int r = 0; r < 4; ++r) {
        for (int step = 0; step < steps; ++step) {
            pack_a_pair_scalar(dst + ((size_t)r * steps + step) * 8,
                               a, lda, trans, M, K, i0 + 2 * r, p0, kc, step);
        }
    }
}

/* 同上，但 transa=T 而且这 8 行都在矩阵内时，一行上的 4 个 K 是连续的，
 * 用 copy8 直接搬。nn.Linear 的权重就是这种：元素 (i,p) 在 a[p + i*lda]。
 * 条件不满足（没转置、行越界、这段 K 连 4 个都不到）就退回 pack_a8。
 * kc 不是 4 的倍数时，完整的那些步走 copy8，最后一步仍走标量补零。 */
static void pack_a8_contig(
    uint16_t *dst, const uint16_t *a, int lda, int trans, int M, int K,
    int i0, int p0, int kc) {
    int kc_pad = (kc + 3) & ~3;
    int steps = kc_pad >> 2;
    int full = kc >> 2;
    if (!(trans && i0 + 7 < M && full > 0)) {
        pack_a8(dst, a, lda, trans, M, K, i0, p0, kc);
        return;
    }
    for (int r = 0; r < 4; ++r) {
        int row0 = i0 + 2 * r;
        const uint16_t *s0 = a + ((int64_t)p0 + (int64_t)row0 * lda);
        const uint16_t *s1 = a + ((int64_t)p0 + (int64_t)(row0 + 1) * lda);
        for (int step = 0; step < full; ++step) {
            uint16_t *out = dst + ((size_t)r * steps + step) * 8;
            copy8(out, s0 + (step << 2));
            copy8(out + 4, s1 + (step << 2));
        }
        if (full < steps) {
            pack_a_pair_scalar(dst + ((size_t)r * steps + full) * 8,
                               a, lda, trans, M, K, row0, p0, kc, full);
        }
    }
}

/* 把 nblocks 个「8 列」收成 B 的 bfmmla 排布。一个 K 步是 32 个 bf16，
 * 正好装进一个 512 位寄存器的四个段。第 s 段是：
 *
 *   out[8*s + 0..3] = 列 j+2*s 的 k0..k3
 *   out[8*s + 4..7] = 列 j+2*s+1 的 k0..k3
 *
 * 第 block 块、第 step 步从 dst[(block * steps + step) * 32] 开始。
 * kernel_8x16 把相邻两块当成左右各 8 列。
 * 越界的列和补出来的 K 都写 0。按 N 切的路径用这一份，不走下面的连续拷贝。 */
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

/* transb=0 时，一列上的 K 是连续的，4 个 bf16 用 copy8 搬走。
 * 这是按 M 切时用的：一块激活面板只打包一次，然后每个核拿自己的行来乘。
 * nn.Linear 的激活是 transb=N，符合这个条件。
 *
 * 只打包完整的 8 列块（nblocks = nc>>3）。最后不构成 8 列的那些列
 * 留给 run_row8 里的 panel_scalar，所以这里的列号不会越出 N。
 * transb 不是 N，或者这段 K 不足 4，整块退回 pack_b8。 */
static void pack_b8_contig(
    uint16_t *dst, const uint16_t *b, int ldb, int trans, int K, int N,
    int j0, int p0, int kc, int nblocks) {
    int kc_pad = (kc + 3) & ~3;
    int steps = kc_pad >> 2;
    int full = kc >> 2;
    if (trans || full <= 0) {
        pack_b8(dst, b, ldb, trans, K, N, j0, p0, kc, nblocks);
        return;
    }
    for (int block = 0; block < nblocks; ++block) {
        int j = j0 + 8 * block;
        for (int step = 0; step < full; ++step) {
            uint16_t *out = dst + ((size_t)block * steps + step) * 32;
            int p = p0 + (step << 2);
            for (int s = 0; s < 4; ++s) {
                int col0 = j + 2 * s;
                const uint16_t *c0 = b + ((int64_t)p + (int64_t)col0 * ldb);
                const uint16_t *c1 = b + ((int64_t)p + (int64_t)(col0 + 1) * ldb);
                copy8(out + 8 * s, c0);
                copy8(out + 8 * s + 4, c1);
            }
        }
        if (full < steps) {
            uint16_t *out = dst + ((size_t)block * steps + full) * 32;
            int p = full << 2;
            for (int s = 0; s < 4; ++s) {
                int col0 = j + 2 * s;
                int col1 = col0 + 1;
                for (int t = 0; t < 4; ++t) {
                    int kk = p + t;
                    if (kk < kc) {
                        out[8 * s + t] = load_b(b, ldb, 0, p0 + kk, col0, K, N);
                        out[8 * s + 4 + t] = load_b(b, ldb, 0, p0 + kk, col1, K, N);
                    } else {
                        out[8 * s + t] = 0;
                        out[8 * s + 4 + t] = 0;
                    }
                }
            }
        }
    }
}

/* 8 行 × 8 列，K 走完整个 kc_pad。
 * 四个累加器 a0..a3 对应四个行对，起始行是 i、i+2、i+4、i+6。
 * 循环里每一拍：载入这一拍的 32 个 B，再把四个行对各广播一次去乘它。
 * 一份 B 被四条 bfmmla 共用。每条 bfmmla 是 2×8 的一块，四条叠成 8×8。
 * 累加器从 0 开始，C 的旧值要等 store_tile 才加进去。 */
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

/* 8 行 × 16 列。左右各 8 列，A 只载入一次。
 * bpack 是左 8 列，b1 是紧挨着的下一块 8 列，中间隔了 steps*32 个 bf16。
 * 循环一拍的动作：
 *   载入 va0..va3（四个行对，各广播到 512 位）
 *   载入 vb0、vb1（左右两块 B）
 *   8 条 bfmmla：每个行对乘左块、再乘右块
 * 一拍覆盖 K 上的 4 个位置，8*64 = 512 次乘加，1024 FLOP。
 * KC=512 时这个循环跑 128 拍，然后 8 次 store_tile 写出 128 个 fp32。 */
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

/* 当前这 8 行、当前这块列面板、当前这一段 K。
 * 先把 8 行 A 打进 abuf，B 已经在 bbuf 里。
 * 列按 16 个一组进 kernel_8x16；剩下单独的 8 列进 kernel_8x8；
 * 再剩下不到 8 列（nc 不是 8 的倍数）时，这 8 行走 panel_scalar。
 * always_inline：abuf 的指针和 kc 对编译器可见，里层循环不再隔一次调用。 */
static inline __attribute__((always_inline)) void run_row8(
    uint16_t *abuf, const uint16_t *bbuf,
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta_panel, float *c, int ldc,
    int i0, int j0, int nc, int nblocks, int p0, int kc, int kc_pad) {
    pack_a8_contig(abuf, a, lda, trans_a, M, K, i0, p0, kc);
    int steps = kc_pad >> 2;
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
        j += 8;
    }
    if (j < j0 + nc) {
        panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                     beta_panel, c, ldc, i0, i0 + 8, j, j0 + nc, p0, p0 + kc);
    }
}

/* 按 N 切。线程数够用、但每个线程分不到 64 行时走这里。
 * 典型形状：NN 的 176×14336 和 256×3072。N 是长边，256 列一块，
 * 面板数不少于线程数，静态划分让每个线程拿走连续的几块列。
 *
 * 一个线程内部的循环是：
 *   for 自己的每一块列 j0（步长 256）
 *     for 每一段 K p0（步长 512）
 *       pack_b8 一次，这块 B 留在本线程的 bbuf 里
 *       for 全部 8 行一组的 i0
 *         run_row8
 *       M 的余行用 panel_scalar
 * B 面板沿整个 M 复用。A 每 8 行重新打包。
 *
 * beta_panel：p0==0 用调用方传入的 beta，之后用 1。
 * 第一段写入 alpha*dot(K 的前 512) + beta*旧 C，
 * 下一段写入 alpha*dot(接下来 512 个 K) + 1*当前 C。
 * 段与段加完就是 alpha*完整点积 + beta*调用前的 C。
 *
 * 分配失败时这一块列退回整段标量，beta 用调用方的原值，不再切 K。 */
static void sbgemm_parallel_n(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc) {
    const size_t asize = (size_t)8 * SBGEMM_KC;
    const size_t bsize = (size_t)SBGEMM_NC * SBGEMM_KC;
    #pragma omp parallel
    {
        uint16_t *abuf = ensure_tls(&tls_abuf, asize);
        uint16_t *bbuf = ensure_tls(&tls_bbuf, bsize);
        #pragma omp for schedule(static)
        for (int j0 = 0; j0 < N; j0 += SBGEMM_NC) {
            int nc = N - j0;
            if (nc > SBGEMM_NC) nc = SBGEMM_NC;
            int i_vec = M & ~7;
            if (!abuf || !bbuf) {
                panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                             beta, c, ldc, 0, M, j0, j0 + nc, 0, K);
            }
            for (int p0 = 0; abuf && bbuf && p0 < K; p0 += SBGEMM_KC) {
                int kc = K - p0;
                if (kc > SBGEMM_KC) kc = SBGEMM_KC;
                int kc_pad = (kc + 3) & ~3;
                int nblocks = nc >> 3;
                /* 第一段 K 吃掉调用方的 beta，后面的段只做累加。 */
                float beta_panel = (p0 == 0) ? beta : 1.f;
                pack_b8(bbuf, b, ldb, trans_b, K, N, j0, p0, kc, nblocks);
                for (int i0 = 0; i0 < i_vec; i0 += 8) {
                    run_row8(abuf, bbuf, trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                             beta_panel, c, ldc, i0, j0, nc, nblocks, p0, kc, kc_pad);
                }
                if (i_vec < M) {
                    panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                                 beta_panel, c, ldc, i_vec, M, j0, j0 + nc, p0, p0 + kc);
                }
            }
        }
    }
}

/* 按 M 切。nn.Linear 走这里：M 是输出通道，远长于 256 列一块的 N。
 *
 * 上投影 M=14336，N=1760，K=3072，37 个线程：
 *   列面板 7 块：6×256 再加最后 224 列（224/8 = 28 个完整 8 列块）
 *   K 片段 6 段：3072/512 = 6，每段正好 512，不用补零
 *   l2_mc(256) = 384 行，一波 wave_rows = 384*37 = 14208 行
 *   14336 行分成两波：14208 行，再加 128 行（16 条 8 行窄条）
 *   第二波只有 16 条窄条，37 个线程里多数在这一波是空的
 *
 * 下投影 M=3072，N=1760，K=14336，同样 37 线程：
 *   rows_per = 3072/37 = 83，仍然 >= 64，还是这条路径
 *   一波 14208 行已经盖住全部 3072 行，只有一波
 *   3072/8 = 384 条窄条。静态划分：14 个线程各 11 条（88 行），
 *   23 个线程各 10 条（80 行）。88 行 × 256 列的 fp32 约 88 KiB，
 *   加上 256 KiB 的 B 面板，留在这颗核的 L2 里。
 *
 * 循环顺序是波 → 列面板 → K 片段，不能把 K 放到波的外面。
 * 先把这一波的行在当前 256 列上的全部 K 乘完，这几行的 C 才一直是热的。
 * 静态调度保证同一个 i0 在各个 p0 上都是同一个线程。
 *
 * B 由一个线程打包进这次调用共用的 bbuf，其他线程等这一次 single 结束再乘。
 * 每个线程仍然自己打包自己那 8 行 A。一个权重元素只落在某一段 K 上，
 * 同一波里每换一块列面板就被读一次。上投影是 2 波 × 7 块列，每个权重元素
 * 被读 14 次。当前这块激活只属于一块列、一段 K，每一波打包一次，两波就是两遍。
 * 留在 L2 里反复用的是这份已经打包的激活，不是权重。
 *
 * 余行（M 低 3 位清掉之后剩下的）不进波。所有线程一起进入后面那个循环，
 * 真正的标量计算放在 omp single 里。OpenMP 要求每个线程碰到的
 * 工作共享语句顺序一致，所以这个 single 不能写进某个线程私有的 if。
 *
 * bbuf 在 parallel 区域末尾由一个线程释放。先 barrier，避免还有线程
 * 正在读的时候被 free。分配失败则一个线程用标量算完整张矩阵。 */
static void sbgemm_parallel_m(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc) {
    const size_t asize = (size_t)8 * SBGEMM_KC;
    const size_t bsize = (size_t)SBGEMM_NC * SBGEMM_KC;
    uint16_t *bbuf = NULL;
    int i_vec = M & ~7;
    #pragma omp parallel
    {
        uint16_t *abuf = ensure_tls(&tls_abuf, asize);
        #pragma omp single
        bbuf = (uint16_t *)aligned_alloc(64, bsize * sizeof(uint16_t));
        if (!bbuf) {
            #pragma omp single
            panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                         beta, c, ldc, 0, M, 0, N, 0, K);
        } else {
            int nth = omp_get_num_threads();
            if (nth < 1) nth = 1;
            /* 384 * 线程数。37 线程时是 14208 行。 */
            int wave_rows = l2_mc(SBGEMM_NC) * nth;
            for (int wave0 = 0; wave0 < i_vec; wave0 += wave_rows) {
                int wave1 = wave0 + wave_rows;
                if (wave1 > i_vec) wave1 = i_vec;
                for (int j0 = 0; j0 < N; j0 += SBGEMM_NC) {
                    int nc = N - j0;
                    if (nc > SBGEMM_NC) nc = SBGEMM_NC;
                    for (int p0 = 0; p0 < K; p0 += SBGEMM_KC) {
                        int kc = K - p0;
                        if (kc > SBGEMM_KC) kc = SBGEMM_KC;
                        int kc_pad = (kc + 3) & ~3;
                        int nblocks = nc >> 3;
                        float beta_panel = (p0 == 0) ? beta : 1.f;
                        /* 这块 B 只打包一次。single 自带屏障，打包完大家才去乘。 */
                        #pragma omp single
                        pack_b8_contig(bbuf, b, ldb, trans_b, K, N, j0, p0, kc, nblocks);
                        #pragma omp for schedule(static)
                        for (int i0 = wave0; i0 < wave1; i0 += 8) {
                            if (abuf) {
                                run_row8(abuf, bbuf, trans_a, trans_b, M, N, K,
                                         alpha, a, lda, b, ldb, beta_panel, c, ldc,
                                         i0, j0, nc, nblocks, p0, kc, kc_pad);
                            } else {
                                panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                                             beta_panel, c, ldc, i0, i0 + 8, j0, j0 + nc, p0, p0 + kc);
                            }
                        }
                    }
                }
            }
            if (i_vec < M) {
                for (int j0 = 0; j0 < N; j0 += SBGEMM_NC) {
                    int nc = N - j0;
                    if (nc > SBGEMM_NC) nc = SBGEMM_NC;
                    for (int p0 = 0; p0 < K; p0 += SBGEMM_KC) {
                        int kc = K - p0;
                        if (kc > SBGEMM_KC) kc = SBGEMM_KC;
                        float beta_panel = (p0 == 0) ? beta : 1.f;
                        #pragma omp single
                        panel_scalar(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb,
                                     beta_panel, c, ldc, i_vec, M, j0, j0 + nc, p0, p0 + kc);
                    }
                }
            }
        }
        #pragma omp barrier
        #pragma omp single
        free(bbuf);
    }
}

/* 在两条并行路径里选一条。
 *
 * nth：调用已经处在别的 OpenMP 并行区里时，按 1 来估算能喂饱几个核。
 * SDPA 的 parallel_for 就是这样打进来的。此时 m_feed 和 n_feed 最多都是 1，
 * use_m 不成立，进入 sbgemm_parallel_n。那里的 omp parallel 没有写
 * num_threads，内层还会不会再开一队，取决于运行时允不允许嵌套并行。
 * 把 nth 收成 1，是为了这次分派不再按外面的线程数去切 M。
 * 不在并行区里时，nth = omp_get_max_threads()，也就是进程设的 OMP_NUM_THREADS。
 *
 *   m_vec   = 能进向量核的行数，M 去掉低 3 位
 *   m_feed  = 这些行能拆出的 8 行窄条数，封顶到 nth
 *   n_feed  = ceil(N/256) 块列面板，封顶到 nth
 *   rows_per = 每个线程平均能分到的向量行
 *
 * 三个条件都要成立才按 M 切：
 *   1. 至少有 8 行可以进向量核
 *   2. 行方向能喂饱的线程数，多于列方向的面板能喂饱的线程数
 *   3. 每个线程至少分到 64 行
 * 第 3 条是因为 256 行分给 37 个线程时每人只有 6 行，线程同步比多出来的
 * 核更贵。64 行够一段 KC=512 的微核把这次同步盖过去。
 *
 * 37 个线程时：
 *   TN 14336×1760  m_feed=37，n_feed=7，rows_per=387  → 按 M
 *   TN 3072×1760   m_feed=37，n_feed=7，rows_per=83   → 按 M
 *   TN 14336×176   m_feed=37，n_feed=1，rows_per=387  → 按 M
 *   NN 176×14336   m_feed=22，n_feed=37，rows_per=4   → 按 N
 *   NN 256×3072    m_feed=32，n_feed=12，rows_per=6   → 按 N
 *     这一行 m_feed 已经大于 n_feed，仍因为每人不到 64 行而留在按 N。
 *
 * M*N >= 1e6 时，两条路径各打一行日志，一次进程里每条只打一次。 */
static void sbgemm_packed(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const uint16_t *a, int lda, const uint16_t *b, int ldb,
    float beta, float *c, int ldc) {
    int nth = omp_in_parallel() ? 1 : omp_get_max_threads();
    if (nth < 1) nth = 1;
    int m_vec = M & ~7;
    int m_feed = m_vec / 8;
    if (m_feed > nth) m_feed = nth;
    int n_tasks = (N + SBGEMM_NC - 1) / SBGEMM_NC;
    int n_feed = n_tasks > nth ? nth : n_tasks;
    int rows_per = m_vec / nth;
    int use_m = m_vec >= 8 && m_feed > n_feed && rows_per >= 64;
    if ((int64_t)M * (int64_t)N >= 1000000) {
        static int logged_m;
        static int logged_n;
        int *flag = use_m ? &logged_m : &logged_n;
        if (!*flag) {
            *flag = 1;
            fprintf(stderr, "SVE_SBGEMM path=%s M=%d N=%d K=%d nth=%d mc=%d\n",
                    use_m ? "M" : "N", M, N, K, nth, l2_mc(SBGEMM_NC));
            fflush(stderr);
        }
    }
    if (use_m) {
        sbgemm_parallel_m(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        sbgemm_parallel_n(trans_a, trans_b, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

/* 向量长度不是 512 位（svcntb()!=64）时退回单线程标量。
 * 编译期有 SVE 和 BF16，运行期的硬件位在 sbgemm_ 里已经查过。 */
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

/* AT_HWCAP 是 getauxval 的类型 16，HWCAP_SVE 是其中的第 22 位。
 * 这一位在算子加载时打进日志，也在每次调用时决定进不进 sbgemm_sve。 */
static int sve_hardware(void) {
    return (getauxval(16) & (1UL << 22)) != 0;
}

/* .so 被 LD_PRELOAD 映射进来时打一行，确认进程拿到的是这一份，
 * 以及它会按 NC=256、KC=512 去切。 */
__attribute__((constructor))
static void sbgemm_loaded(void) {
    fprintf(stderr, "SVE_SBGEMM loaded sve_hw=%d packed_nc=%d packed_kc=%d\n",
            sve_hardware(), SBGEMM_NC, SBGEMM_KC);
    fflush(stderr);
}

/* Fortran 入口。名字 sbgemm_ 是 BLAS 的约定，PyTorch 的 cpublas::gemm
 * 在 bf16 这一档调的就是它。参数全是指针：
 *   transa, transb  各一个字符，N 不转置，T 或 C 转置
 *   m, n, k         C 的行数、C 的列数、收缩维
 *   alpha           fp32
 *   a, lda          bf16 矩阵，列主序，lda 是第一维的跨距
 *   b, ldb          同上
 *   beta            fp32
 *   c, ldc          fp32 矩阵。PyTorch 在调用前把 bf16 的 C 拷进一块
 *                   连续的 fp32，返回后再拷回 bf16，那两份拷贝不在这个 .so 里
 * M<=0、N<=0 或 K<0 时直接返回，不写 C。K=0 仍进入计算：向量路径的
 * p0 循环一次都不进，C 保持原样；标量路径对每个元素调用 store_c，点积按 0 算。
 * 前两次调用把形状打到 stderr。 */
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
