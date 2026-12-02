# TI2V-5B py311 上的 SVE sbgemm 测试

采样参数和 [TI2V-5B 鲲鹏 CPU 完整 pipeline 测试](ti2v_5b_cpu_pipeline.md) 里的作业 `2316401` 相同：5 帧、4 步、UniPC、seed 42、`1280*704`。环境换成 `wan-ti2v-py311`，bf16 GEMM 走自写的 `sbgemm_`。原因见 [KML sbgemm_ 把 bf16 GEMM 算成 NaN](../docs/problems/kml_sbgemm_bf16_nan.md)。

## 环境

虚拟环境 `/home/share/sibowen/zhenghao/venv/wan-ti2v-py311`，Python 3.11.18。torch 是 `~/zhenghao/PyTorch` 的源码构建 `2.12.0a0+gitf80f858`，`USE_MKLDNN=OFF`，BLAS 指向 KML `libkblas.so`。torchvision 是对着这份 torch 编的 0.27.1。入口是 `scripts/ti2v_py311_generate.py`：这份 torch 编的时候 `USE_LAPACK=0`，UniPC 的 `torch.linalg.solve` 改由 numpy 的 float64 求解完成。

作业申请 `cpu=32,mem=163840MB`，队列 `q_hpcapp`。`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 都是 32。进程启动时 `LD_PRELOAD=/home/share/sibowen/zhenghao/libsve_sbgemm.so`。这个库只导出 `sbgemm_`，其余 BLAS 仍进 KML。

## 完整 pipeline

作业 `2354414`，节点 `cn12039`。2026-12-02 11:24:15 开始，12:39:47 结束，状态 `SUCCEEDED`。

```bash
LD_PRELOAD=~/zhenghao/libsve_sbgemm.so \
python scripts/ti2v_py311_generate.py \
  --task ti2v-5B \
  --size 1280*704 \
  --ckpt_dir ~/zhenghao/Wan2.2-TI2V-5B \
  --offload_model True \
  --convert_model_dtype \
  --t5_cpu \
  --frame_num 5 \
  --sample_steps 4 \
  --sample_solver unipc \
  --base_seed 42 \
  --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage" \
  --save_file ~/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s4_py311_sve.mp4
```

写出 `outputs/ti2v5b_cpu_f5_s4_py311_sve.mp4`，608890 字节。同一参数、不预加载这份库的作业 `2344715` 写出 1976 字节，五帧像素全是 0。作业 `2316401` 的 py39 成片是 602777 字节。

| 阶段 | 时刻 | 耗时 |
| --- | --- | --- |
| 作业开始 | 11:24:15 | — |
| T5 检查点加载结束 | 11:28:07 | `T5_LOAD_S 8.60` |
| VAE 权值加载 | 11:28:09 → 11:28:12 | 3.2 秒 |
| DiT 构造 | 11:28:12 → 11:29:50 | 98 秒 |
| 两条 prompt 编码，直到释放 T5 | 11:29:50 → 11:34:28 | 278 秒 |
| 4 步去噪 | 进度条 1:03:22 | 四步分别 962.24、952.67、952.27、948.31 秒 |
| VAE 解码 | 进度条结束到开始写盘 | 2 分 7 秒 |
| 写 mp4 | 12:39:37 → 12:39:40 | 2.4 秒 |

`T5_LOAD_S` 只含 `torch.load` 和 `load_state_dict(assign=True)`。四步平均 953.9 秒/步。py39 那次从 `Generating video` 到写盘是 54 分 42 秒；这次慢在替换后的 `sbgemm_`，数值已经是有限值。

imageio 读出的五帧都是 `(704, 1280, 3)`，没有一帧是全 0：

| 帧 | mean | std | min | max |
| --- | --- | --- | --- | --- |
| 0 | 35.644 | 50.026 | 0 | 255 |
| 1 | 39.615 | 46.303 | 0 | 255 |
| 2 | 44.675 | 42.638 | 0 | 243 |
| 3 | 45.371 | 40.670 | 0 | 226 |
| 4 | 48.480 | 39.920 | 0 | 233 |

## 单步 DiT 算子计时

作业 `2361179`，节点 `cn12053`，19:40:55 开始，20:02:12 结束，状态 `SUCCEEDED`。同一份 `LD_PRELOAD`，线程数 32。脚本是 `scripts/time_dit_step.py`。只加载 DiT，不做 T5 和 VAE。一次去噪步是两次前向：context 长度 27 和 126，latent `(48, 2, 44, 80)`，序列长度 1760，时间步 500，seed 42。

热加载 `DIT_LOAD_S 10.751`。第一次前向 560.915 秒，第二次 655.408 秒，合计 `STEP_S 1216.331`。两次输出都是 337920/337920 有限值。钩子记到的独占时间合计 `ACCOUNTED_S 1210.840`。

| 算子 | 调用次数 | 独占时间（秒） | 单次平均（秒） |
| --- | --- | --- | --- |
| flash_attention | 120 | 282.783 | 2.357 |
| linear.ffn_down | 60 | 271.318 | 4.522 |
| linear.ffn_up | 60 | 268.374 | 4.473 |
| linear.cross_o | 60 | 66.394 | 1.107 |
| linear.self_o | 60 | 63.618 | 1.060 |
| linear.self_q | 60 | 55.031 | 0.917 |
| linear.cross_q | 60 | 54.875 | 0.915 |
| linear.self_k | 60 | 54.194 | 0.903 |
| linear.self_v | 60 | 54.169 | 0.903 |
| linear.cross_k | 60 | 15.907 | 0.265 |
| linear.cross_v | 60 | 15.796 | 0.263 |
| norm.rms | 240 | 2.787 | 0.012 |
| rope_apply | 120 | 1.899 | 0.016 |
| linear.text | 4 | 1.377 | 0.344 |
| gelu | 62 | 1.203 | 0.019 |
| linear.other | 6 | 0.468 | 0.078 |
| norm.layer | 182 | 0.391 | 0.002 |
| conv.patch | 2 | 0.209 | 0.105 |
| linear.head | 2 | 0.048 | 0.024 |

全部 Linear 合计 921.6 秒，占这一步的 75.8%。其中 FFN 的 up 和 down 是 539.7 秒，占 44.4%。`flash_attention` 是 282.8 秒，占 23.3%；它走的是 SDPA，不经过 `sbgemm_`。RMSNorm 和 `rope_apply` 加起来不到 5 秒。

上面这次去噪步用的是按行对标量收数的 `sbgemm_`。换成按 L2 打包的版本之后，单次 GEMM 的结果在作业 `2361983`（`cn12039`，32 线程，`OMP_PROC_BIND=close`）。入口是 `scripts/sbgemm_sve_selftest.sh`。自测通过。两条贴近 FFN 的形状：

| 形状 | 耗时 | 吞吐 |
| --- | --- | --- |
| M=176，N=14336，K=3072 | 0.0720 秒 | 215 GFLOP/s |
| M=256，N=3072，K=14336 | 0.1520 秒 | 148 GFLOP/s |

分块和为什么不直接调用 `bf16_packed_gemm` 见 [KML sbgemm_ 把 bf16 GEMM 算成 NaN](../docs/problems/kml_sbgemm_bf16_nan.md)。

## 同一计时脚本，只换算子

作业 `2362199`，节点 `cn12064`，21:00:20 到 21:07:03，状态 `SUCCEEDED`。脚本、虚拟环境、线程数、种子、latent 和两次 context 都与作业 `2361179` 相同，仍是 `scripts/time_dit_step.py` 加 `LD_PRELOAD=~/zhenghao/libsve_sbgemm.so`。这次库的日志是 `packed_nc=256 packed_kc=512`。两次输出都是 337920/337920 有限值。加载是 `DIT_LOAD_S 46.992`，比上次的 10.751 秒慢，节点也从 `cn12053` 换成了 `cn12064`。

| 项目 | 旧核 `2361179` | 打包核 `2362199` | 倍数 |
| --- | --- | --- | --- |
| 整步 | 1216.331 秒 | 325.301 秒 | 3.74 |
| 第一次前向 | 560.915 秒 | 150.916 秒 | 3.72 |
| 第二次前向 | 655.408 秒 | 174.371 秒 | 3.76 |
| 全部 Linear | 921.6 秒 | 149.5 秒 | 6.17 |
| FFN up + down | 539.7 秒 | 73.7 秒 | 7.32 |
| flash_attention | 282.783 秒 | 168.772 秒 | 1.68 |

打包核的算子表：

| 算子 | 调用次数 | 独占时间（秒） | 单次平均（秒） |
| --- | --- | --- | --- |
| flash_attention | 120 | 168.772 | 1.406 |
| linear.ffn_down | 60 | 36.952 | 0.616 |
| linear.ffn_up | 60 | 36.747 | 0.612 |
| linear.self_o | 60 | 12.749 | 0.212 |
| linear.cross_o | 60 | 12.589 | 0.210 |
| linear.self_q | 60 | 8.796 | 0.147 |
| linear.self_v | 60 | 8.724 | 0.145 |
| linear.cross_q | 60 | 8.711 | 0.145 |
| linear.self_k | 60 | 8.504 | 0.142 |
| linear.cross_k | 60 | 7.518 | 0.125 |
| linear.cross_v | 60 | 7.434 | 0.124 |
| norm.rms | 240 | 1.632 | 0.007 |
| rope_apply | 120 | 1.076 | 0.009 |
| gelu | 62 | 1.067 | 0.017 |
| linear.text | 4 | 0.550 | 0.138 |
| norm.layer | 182 | 0.218 | 0.001 |
| linear.other | 6 | 0.195 | 0.033 |
| conv.patch | 2 | 0.045 | 0.022 |
| linear.head | 2 | 0.012 | 0.006 |

FFN 单次从 4.47–4.52 秒降到 0.61–0.62 秒。交叉注意力的 K、V 只快了约 2.1 倍，因为这两次的 M 是 27 和 126，打包开销占比更高。整步现在最大的一块是 `flash_attention`，168.8 秒，占 51.9%。SDPA 内部的 bf16 矩阵乘也会进 `sbgemm_`，所以这一项也会变快；softmax 那一部分不受这个核影响。
