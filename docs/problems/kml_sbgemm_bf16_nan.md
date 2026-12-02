# KML sbgemm_ 把 bf16 GEMM 算成 NaN

`wan-ti2v-py311` 里的 torch 是源码构建 `2.12.0a0+gitf80f858`，`USE_MKLDNN=OFF`，`BLAS_HAS_SBGEMM=1`。bf16 的 `nn.Linear`、`matmul`、`bmm` 进 `aten/src/ATen/native/CPUBlas.cpp` 的 bf16 `cpublas::gemm`。这份构建没有 oneDNN，于是直接调用 Fortran 符号 `sbgemm_`。`libopenblas.so` 是指向 KML `libkblas.so.25.2.1` 的符号链接，路径是 `/work_ssd/software/HPCKit/25.2.1/kml/bisheng/lib/sme/kblas/multi/libkblas.so.25.2.1`。这个 `.so` 被 strip 过，机器上和公开文档里都没有 `sbgemm_` 的源码。公开的只有接口说明：https://www.hikunpeng.com/doc_center/source/zh/kunpenghpcs/hpckit/devg/kunpengaccel_kml_0649.html

py39 那份官方 torch 2.8.0+cpu 是 `USE_MKLDNN=ON`。同一条 bf16 GEMM 先走 `mkldnn_bf16_gemm`，成功就返回，不会调用 `sbgemm_`。所以作业 `2316401` 能出片，换到这份源码 torch 之后同一条 pipeline 出全黑。

## 接口

```c
void sbgemm_(
    char *transa, char *transb, int *m, int *n, int *k,
    float *alpha, const bfloat16 *a, int *lda,
    const bfloat16 *b, int *ldb,
    float *beta, float *c, int *ldc);
```

列主序，`C = alpha * op(A) * op(B) + beta * C`。A、B 是 bf16，C、alpha、beta 是 fp32。`transa`、`transb` 取 `N`、`T`、`C`。PyTorch 把 C 拷进一块 fp32 缓冲，调用 `sbgemm_`，再转回 bf16。KML 另有 `cblas_bgemm`（C 也是 bf16）和 `cblas_sbgemm`（和这个 Fortran 符号同一套精度）。PyTorch 调用的是 `sbgemm_`。

## 全黑是 NaN，不是像素真的是 0

`wan/utils/utils.py` 的 `save_video` 先把值夹到 `[-1, 1]`，再按 `value_range=(-1, 1)` 归一化成 uint8。实测：float `0` 写成 127，float `-1` 写成 0，NaN 写成 0。VAE 解码末尾的 `.float().clamp_(-1, 1)` 不会把 NaN 变成有限数。`wan/modules/t5.py` 的 `fp16_clamp` 只处理 float16 的 inf，不处理 bfloat16。

作业 `2344715` 用和 `2316401` 相同的 5 帧、4 步参数，在 py311 里跑完，状态 `SUCCEEDED`，成片 1976 字节，五帧 uint8 全是 0。往前看：T5 的 `context` `(27, 4096)` 和 `context_null` `(126, 4096)` 里有限值个数是 0。噪声、patch 权重和 token embedding 全是有限值。第一个坏掉的模块是 `blocks.0.attn.o`：它的输入里已经有 64 个 NaN、0 个 inf，对应一个 head。Q、K、V 三个 Linear 的输出仍然有限。NaN 出在 T5 attention 里、QKV 和 O 之间：未缩放的 bf16 QK，padding 填的是 `finfo(bf16).min`，softmax 在 fp32。后面的 Linear 把 NaN 铺满 context。DiT 和 VAE 接着用这份 context，输出也就全是 NaN。

## 对照

作业 `2345552`，节点 `cn12046`，其余和上面相同。

- 不预加载：第一个 NaN 仍在 `blocks.0.attn.o`。
- `LD_PRELOAD` 一份标量参考 `sbgemm_`（bf16 输入、fp32 累加，3240 次调用）：`context` 有限值 110592/110592，日志是 `T5_FINITE`。

模型、mask 和精度约定都没变，只换了这一个符号。KML 的 `sbgemm_` 就是 NaN 的来源。它声明的精度就是 PyTorch 要的 bf16×bf16→fp32，不是「这个接口不支持 TI2V 的精度」。

## 替换

动态链接器按符号名解析。`LD_PRELOAD` 一个只导出 `sbgemm_` 的 `.so` 时，这一处 GEMM 进新库；`sgemm_`、`dgemm_` 和其他 KML 符号仍进 `libkblas.so`。这不是 `nn.Module` 里的自定义算子，Wan 和 PyTorch 的调用不用改。

计算节点（作业 `2354081`，例如 `cn12039`）有 SVE 512-bit、SVE2、BF16、SME 和 `smeb16f32`，没有 SME2，也没有 `sme_b16b16`。`lscpu`：608 核，2 路 × 304 核，NUMA 0–15 各 38 核，16–31 是空的；L1d 32 KiB/核，L2 768 KiB/核，没有 L3。登录节点是鲲鹏 920，没有 SVE、BF16、SME，在上面执行 `rdvl` 会 SIGILL。库必须在计算节点上编译和运行。

源码在 `scripts/sbgemm_sve.c`。自测作业把它拷到 `~/zhenghao/sbgemm_sve.c`，再编成 `~/zhenghao/libsve_sbgemm.so`。编译器是 BiSheng clang 19.1.7，参数 `-O3 -fPIC -shared -march=armv8.6-a+sve+bf16 -fopenmp`，并加上 BiSheng 的 `lib` 作为 rpath，这样预加载时能找到 `libomp`。系统 gcc 10.3.1 既不能在登录节点上跑 SVE，也编不出这条 `bfmmla`。

向量路径对齐 oneDNN 的 `jit_bf16_matmul`：SVE `bfmmla`，fp32 累加，不用 SME 的 `bfmopa`。在 `cn12039` 上测过 `bfmmla` 的排布（作业 `2354377`）。512-bit 向量是 4 个 128-bit 段。A 的一段是两行、每行 4 个 K；B 的一段是两列、每列 4 个 K，不是交错的 `(k, col)` 对。结果四个 fp32 是 `[c00, c01, c10, c11]`。内核把同一块 2×4 的 A 复制到四段，B 放四对列，得到 2×8 的块，K 一次走 4。`svcntb() != 64` 或没有 SVE 时走标量 fp32 累加。alpha、beta 在写回时乘上。作业 `2354414` 用的是这一版：OpenMP 按行对切分，每个 2×8 块都用标量把 A、B 收进寄存器。

自测对标量 fp32 加宽参考，`NN`、`TN`、`NT`、`TT` 和多组形状、alpha、beta 的最大绝对误差是 0。

作业 `2354414` 预加载这份库，重跑 5 帧、4 步。T5 的 context 全部有限，成片 608890 字节，五帧都有非零像素。参数和帧统计见 [TI2V-5B py311 上的 SVE sbgemm 测试](../../tests/ti2v_5b_py311_sve_pipeline.md)。

## 还慢在哪里

作业 `2361179` 量的是上一节那个按行对收数的核。一次去噪步（两次 DiT 前向）1216 秒。Linear 占 75.8%，FFN 的 up 和 down 占 44.4%。时间耗在每次 2×8 都把 A、B 标量收进寄存器，不是 `bfmmla` 本身。`flash_attention` 另占 23.3%，走 SDPA，不受这个库影响。

## 按计算节点的缓存改打包

`SGLang_920F` 的 `bf16_linear_kunpeng` 不能直接换成 `sbgemm_`。它要的是行主序激活 `[M,K]`、已经按 `tile_n × tile_k` 打包的权重 `[N,K]`，输出也是 bf16。`sbgemm_` 是列主序，C 是 fp32，还要处理转置。`flash_mla` 和一维 RoPE 对不上 DiT。能借鉴的是打包本身：一份面板只整理一次，内层只做向量加载和 `bfmmla`。

`bgemm_find_optimal_tiling_plan` 在没有调优表时，要求 `(N / tile_n) * (K / tile_k) == 32`，`tile_k` 靠近 2048，`tile_n` 不小于 32 且是 4 的倍数。32 对上的是作业的线程数，不是这台机器的缓存。TI2V-5B 的 FFN 上投影是 `N=14336`、`K=3072`。按这个规则 `tile_k=3072`、`tile_n=448`，一块权重是 448 × 3072 × 2 字节，约 2.6 MB。计算节点没有 L3，每核 L2 只有 768 KiB，这块面板放不进去。节点有 `smeb16f32`，但没有 SME2；`svdup_laneq` 编不过，因为要 SME2。

现在的核在 `scripts/sbgemm_sve.c`。每个线程拿一段 N，自己打包，打包缓冲由该线程先碰，落在它自己的 NUMA 节点上。32 个线程用 `OMP_PROC_BIND=close`，一个 NUMA 节点有 38 核，可以放在同一个节点里。

- B 面板 `NC × KC = 256 × 512` 个 bf16，256 KiB，沿 M 复用，放得进 L2。
- 一次算 8 行。A 是 8 × 512 个 bf16，8 KiB。配上 16 列的 B 切片 16 KiB。这两块是内层循环的工作集，放得进 32 KiB 的 L1。
- K 按 512 切开。第一段用调用方的 beta，后面的段把 beta 当成 1，累加进已经写好的 fp32 C。
- A 的 8 个 bf16 用基础 SVE 的 `svtbl` 复制到四个 128-bit 段，不再调用 SME2 指令。

作业 `2361983`，节点 `cn12039`，32 线程。小形状和带余数的面板（K 不是 4 的倍数、N 不是 8 的倍数、跨过 512 的 K 切分、四种转置、alpha 和 beta）最大绝对误差不超过 `2.9e-4`。两条贴近 FFN 的计时：

| 形状 | 含义 | 耗时 | 吞吐 |
| --- | --- | --- | --- |
| M=176，N=14336，K=3072 | FFN 上投影，M 取真实序列的十分之一 | 0.0720 秒 | 215 GFLOP/s |
| M=256，N=3072，K=14336 | FFN 下投影，M 取 256 | 0.1520 秒 | 148 GFLOP/s |

同一份 `scripts/time_dit_step.py` 在作业 `2362199` 上重跑了一次去噪步。整步从 1216.331 秒降到 325.301 秒，全部 Linear 从 921.6 秒降到 149.5 秒，FFN 的 up 和 down 从 539.7 秒降到 73.7 秒。对照表在 [TI2V-5B py311 上的 SVE sbgemm 测试](../../tests/ti2v_5b_py311_sve_pipeline.md)。SDPA 里的 bf16 矩阵乘也会进 `sbgemm_`，所以 `flash_attention` 从 282.8 秒降到 168.8 秒；这一项现在是整步里最大的一块。

UniPC 缺 LAPACK 是另一件事。`scripts/ti2v_py311_generate.py` 里的 numpy 求解要留着，直到这份 torch 链上 LAPACK。它不是全黑的原因：T5 的 context 在进 DiT 之前就已经全是 NaN。
