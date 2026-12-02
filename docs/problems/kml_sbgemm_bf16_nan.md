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

实现放在 `~/zhenghao/sbgemm_sve.c`，编成 `~/zhenghao/libsve_sbgemm.so`。编译器是 BiSheng clang 19.1.7，参数 `-O3 -fPIC -shared -march=armv8.6-a+sve+bf16 -fopenmp`，并加上 BiSheng 的 `lib` 作为 rpath，这样预加载时能找到 `libomp`。系统 gcc 10.3.1 既不能在登录节点上跑 SVE，也编不出这条 `bfmmla`。

向量路径对齐 oneDNN 的 `jit_bf16_matmul`：SVE `bfmmla`，fp32 累加，不用 SME 的 `bfmopa`。在 `cn12039` 上测过 `bfmmla` 的排布（作业 `2354377`）。512-bit 向量是 4 个 128-bit 段。A 的一段是两行、每行 4 个 K；B 的一段是两列、每列 4 个 K，不是交错的 `(k, col)` 对。结果四个 fp32 是 `[c00, c01, c10, c11]`。内核把同一块 2×4 的 A 复制到四段，B 放四对列，得到 2×8 的块，K 一次走 4。OpenMP 按行对切分，循环变量必须是步长 1 的 `pair`，再 `i = pair * 2`。`svcntb() != 64` 或没有 SVE 时走标量 fp32 累加。alpha、beta 在写回时乘上。

自测对标量 fp32 加宽参考，`NN`、`TN`、`NT`、`TT` 和多组形状、alpha、beta 的最大绝对误差是 0。

作业 `2354414` 预加载这份库，重跑 5 帧、4 步。T5 的 context 全部有限，成片 608890 字节，五帧都有非零像素。参数和帧统计见 [TI2V-5B py311 上的 SVE sbgemm 测试](../../tests/ti2v_5b_py311_sve_pipeline.md)。

## 还慢在哪里

正确性有了，速度没有回到 py39。作业 `2361179` 量过一次去噪步（两次 DiT 前向）是 1216 秒。Linear 占 75.8%，FFN 的 up 和 down 占 44.4%。当前 2×8 的块在进 `bfmmla` 之前用标量把 A、B 收进临时缓冲，时间主要耗在这次收集，不是 `bfmmla` 的吞吐。`flash_attention` 另占 23.3%，走 SDPA，不受这个库影响。

`~/zhenghao/SGLang_920F` 里的 `kutacc::bf16_packed_gemm` 可以覆盖这些 Linear，但权重必须先打包，输出是 bf16 而不是 fp32，不能直接当成 `sbgemm_` 预加载。`flash_mla` 和一维 RoPE 对不上 DiT 的 1760 token 双向注意力和三维 RoPE。L2 分块和 NUMA 绑定这次没有做。

UniPC 缺 LAPACK 是另一件事。`scripts/ti2v_py311_generate.py` 里的 numpy 求解要留着，直到这份 torch 链上 LAPACK。它不是全黑的原因：T5 的 context 在进 DiT 之前就已经全是 NaN。
