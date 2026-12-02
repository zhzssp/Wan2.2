# TI2V-5B 鲲鹏 CPU 完整 pipeline 测试

作业 `2316401`，队列 `q_hpcapp`，节点 `cn19639`。入口是 `generate.py --task ti2v-5B`，不是单独的 DiT 或 VAE 计时脚本。权重目录是 `~/zhenghao/Wan2.2-TI2V-5B`。2026-11-30 00:41:31 开始，01:38:14 结束，调度器记录的墙上时间是 3391 秒。

这条命令是 5 帧、4 步，不是配置文件里的默认 121 帧、50 步。`--sample_steps 4` 会覆盖配置里的 50。日志里的 `Generation model config` 仍打印默认值，采样循环用的是传入的 4。进度条分母是 4。

```bash
python generate.py \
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
  --save_file ~/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s4.mp4
```

作业申请 `cpu=32,mem=163840MB`。`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 都是 32。

## 结果

写出 `outputs/ti2v5b_cpu_f5_s4.mp4`，589 KB。日志以 `Finished.` 结束，作业状态是 `SUCCEEDED`。

| 阶段 | 时刻 | 耗时 |
| --- | --- | --- |
| 作业开始 | 00:41:31 | — |
| T5 检查点加载结束 | 00:43:00 | `T5_LOAD_S 14.05` |
| 进入 `Generating video` | 00:43:19 | 从作业开始约 1 分 48 秒 |
| 开始写 mp4 | 01:38:01 | 从 `Generating video` 起 54 分 42 秒 |
| 作业结束 | 01:38:14 | 整次 56 分 31 秒 |

`T5_LOAD_S` 只含 `torch.load` 和 `load_state_dict(assign=True)`。`meta` 建图和分词器不在这 14.05 秒里。加载结束时权重是 bfloat16，在 CPU 上。

整次按 5 帧摊开是 **678.2 秒/帧**。从 `Generating video` 到开始写盘是 **656.4 秒/帧**。这一段包含两条 prompt 的 T5 编码、8 次 DiT 前向（4 步 × 2）和一次 VAE 解码。

调度器计数：用户态 CPU 64287 秒，系统态 6950 秒，内存高水位 41134 MB。用户态时间约是墙上时间的 19 倍，平均大约 19 个核在算。

这次测量时，编码之后还没有卸掉 T5。`_release_text_encoder()` 是这次跑完才加上的，所以 41 GB 的高水位里仍然有那 11.4 GB。卸载做法见 [TI2V-5B 的 T5 在鲲鹏 CPU 上的加载与卸载](../docs/problems/ti2v_5b_t5_cpu.md)。

## 同形状的分段计时

作业 `2315428`，同一节点，同一分辨率和帧数。没有 T5，也没有采样循环。文本向量和 latent 是随机的，只用于计时。一次 DiT 前向覆盖全部 5 帧；一次 VAE 解码把 2 个 latent 帧还原成 5 个像素帧。「一帧」是该次调用除以 5。

| 阶段 | 两次实测（秒） | 一次平均 | 一帧平均 |
| --- | --- | --- | --- |
| DiT 前向 | 85.1，85.4 | 85.3 秒/次 | 17.1 秒/帧 |
| VAE 解码 | 362.0，373.1 | 367.6 秒/次 | 73.5 秒/帧 |

DiT 输出 `[48, 2, 44, 80]`。VAE 输出 `[3, 5, 704, 1280]`，范围 `[-1, 1]`。latent 是 `[48, 2, 44, 80]`，序列长度 1760。DiT 热加载 8.9 秒；更早的冷加载（作业 `2315299`）是 47.4 秒。VAE 加载 3.1 秒。

按分段速度，4 步去噪约 `4 × 2 × 85.3 = 682` 秒，加一次解码 368 秒，约 17.5 分钟。完整 pipeline 从 `Generating video` 到写盘用了 54 分 42 秒。分段计时里 T5 和 DiT 不同时留在内存里，完整流程当时三者同时驻留。

同一条采样参数换到 `wan-ti2v-py311` 之后，KML 的 `sbgemm_` 把 bf16 GEMM 算成 NaN，成片全黑。换成 SVE `bfmmla` 实现后再跑的结果见 [TI2V-5B py311 上的 SVE sbgemm 测试](ti2v_5b_py311_sve_pipeline.md)。原因和替换方法见 [KML sbgemm_ 把 bf16 GEMM 算成 NaN](../docs/problems/kml_sbgemm_bf16_nan.md)。
