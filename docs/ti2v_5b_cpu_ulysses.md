# TI2V-5B 在鲲鹏 CPU 上启用 Ulysses

这次把 GPU 多卡上已经在用的一维 Ulysses 接到深超的 CPU 进程上。切序列的函数没有重写。改的是进程组、两处写死的 CUDA autocast，以及 T5 只在 rank 0 上加载。

GPU 侧的切分方式见 [TI2V-5B 推理侧并行方式](ti2v_5b_parallelism.md)。论文里的外层 RingAttention 本仓库没有，这次也不补。SGLang_920F 上按同一套切分接到鲲鹏 CPU 的设计见 [SGLang_920F 在深超上的 Ulysses](sglang_920f_cpu_ulysses.md)。

## 为什么改 Ulysses

一次生成的 batch 是 1。50 步去噪、每步里的条件前向和无条件前向都是串行调用。能把这一步的计算拆开的，是序列并行。

`wan/distributed/sequence_parallel.py` 的 `sp_dit_forward` 先做 patch、时间和文本嵌入，再按序列维 `chunk`。每层自注意力换成 `sp_attn_forward`，内部的 `distributed_attention` 用 all-to-all 把序列维换成 head 维，算完再换回来。FFN、交叉注意力和 Norm 留在本进程的那段序列上。层末 `gather_forward` 把序列拼回完整 latent。采样循环、CFG 和 UniPC 仍在这份完整 latent 上，没有改。

`flash_attention` 在张量不在 CUDA 上时已经退回 `scaled_dot_product_attention`。CPU 路径继续走这个分支。

FSDP 不在这次范围里。`shard_model` 是 `FULL_SHARD`：进每一层时 all-gather 出完整权重，序列长度和 FLOPs 不变。它解决的是单张 GPU 放不下大模型权重。`device_id` 也是 CUDA 设备号。TI2V-5B 一份 DiT 的 bf16 权重大约 20 GB，一块鲲鹏节点的内存放得下几份完整拷贝。CPU 上若同时打开 `--dit_fsdp` 或 `--t5_fsdp`，`generate.py` 直接报错。

24 个 head 要求进程数是 24 的因子。5 帧、`1280*704` 的序列长度是 1760，能被 4 整除。121 帧的 27280 能被 2、4、8 整除。

## GPU 版本为什么没有跑起来

单进程时 `WORLD_SIZE` 缺省为 1。`generate.py` 在这个分支上断言拒绝 `ulysses_size > 1`。多进程时，旧代码在没有 CUDA 的机器上直接抛错，要求 NCCL，并调用 `torch.cuda.set_device`。`wan/distributed/util.py` 的 `init_distributed_group()` 也把后端写死为 `nccl`。

进程组建不起来，`WanTI2V._configure_model` 就不会把 `WanModel.forward` 换成 `sp_dit_forward`，也不会替换每层 `self_attn.forward`。当时一个作业里的多核只来自该进程的 OpenMP。

`sequence_parallel.py` 里还有两处写死的 CUDA autocast。`rope_apply` 装饰了 `@torch.amp.autocast('cuda', enabled=False)`，时间嵌入使用 `torch.amp.autocast('cuda', dtype=torch.float32)`。CPU 版 PyTorch 执行到这里会失败。单进程的 `WanModel.forward` 已经改用 `disable_autocast` 和 `fp32_autocast`，序列并行这条副本当时没有跟着改。

## 改了哪几处

1. `generate.py` 的多进程分支。有 CUDA 时仍是 `torch.cuda.set_device` 和 `backend="nccl"`。没有 CUDA 时改为 `dist.init_process_group(backend="gloo", init_method="env://")`，不调用 CUDA API。同时若没有 CUDA 又打开了 FSDP，就报错。`ulysses_size == WORLD_SIZE` 和 `num_heads % ulysses_size == 0` 保留。

2. `wan/distributed/util.py` 的 `init_distributed_group()` 用同一规则选择 `gloo` 或 `nccl`。`generate.py` 已经初始化过进程组时，这个函数看到 `dist.is_initialized()` 就返回。`all_to_all` 和 `gather_forward` 继续调用 `dist.all_to_all` / `all_gather`，CPU 张量走 gloo。

3. `wan/distributed/sequence_parallel.py`。`rope_apply` 改为 `wan/utils/device.py` 的 `disable_autocast`。时间嵌入改为 `fp32_autocast(device.type)`，`device` 是 `patch_embedding.weight.device`。在 CPU 上还会把 `time_embedding` 和 `time_projection` 转成 float32，与 `WanModel.forward` 一致。按序列切开和层末拼回的数学没有改。

4. `wan/textimage2video.py`。`use_sp` 时仍然在 `_configure_model` 里替换 `forward` 和每层 `self_attn.forward`。`use_sp` 且 `rank != 0` 时不构造 T5。rank 0 编码正向和负向 prompt 之后，`_prompt_contexts` 用 `broadcast_object_list` 把两条 embedding 发给其他进程，再调用已有的 `_release_text_encoder()`。VAE 仍在每个进程上加载，解码只在 rank 0。环境变量 `WAN_SAVE_LATENT` 让 rank 0 在解码前把 latent 存到指定路径。

5. 脚本。`scripts/ti2v_5b_cpu_py311.sh` 改为 5 帧、1 步，并默认 `LD_PRELOAD` `~/zhenghao/libsve_sbgemm.so`，避免 KML 的 `sbgemm_` 把 bf16 GEMM 算成 NaN。`WORLD_SIZE>1` 时自动加上 `--ulysses_size`。`scripts/ti2v_5b_cpu_ulysses.sh` 在同一节点拉起 `ULYSSES_WORLD` 个进程，默认 8，每个进程跑上面的 1 步脚本。

Donau 记录申请的核数，但不把进程放进只含这些核的 cpuset。进程里的 `Cpus_allowed_list` 仍能看见整机。启动脚本发现允许的核数接近在线核数时，要求设置 `ULYSSES_CPUS`，并把它平分给各进程作为 `OMP_NUM_THREADS`，不对这些核做 `numactl` 绑核。cgroup 真的缩到了申请范围时，才按连续 NUMA 绑核。

## 4 进程验证

2026-12-02 查 `dnode -l -q q_hpcapp` 时，OK 节点里 `memSched` 最高的是 `cn12072` 的 238392 MB。8 份 DiT 加上 rank 0 的 T5 超过这个数。96 核、409600 MB 的作业 `2362646` 停在「节点可用内存不满足要求」，已取消。4 是 24 的因子，也整除 1760。作业申请 `cpu=32,mem=180224`，`ULYSSES_WORLD=4`，`ULYSSES_CPUS=32`，每个进程 8 个线程。

在此之前，作业 `2362608` 在 `cn12040` 上用 2 个进程做过 gloo `all_to_all`，两边都得到了预期张量。导入 `wan.distributed.sequence_parallel` 也通过。

作业 `2362795`，节点 `cn12072`，21:45:07 开始，21:56:55 结束，状态 `SUCCEEDED`。日志里的布局是 `layout=unconfined`。参数与 1 步脚本相同：`1280*704`、5 帧、1 步、UniPC、种子 42。

| 阶段 | 记录 |
| --- | --- |
| T5 加载 | `T5_LOAD_S 8.12`，只出现在 rank 0 |
| 释放 T5 | 21:49:15 |
| 去噪 1 步 | 进度条 167.06 秒，含条件与无条件两次前向 |
| latent | `(48, 2, 44, 80)`，337920/337920 有限，均值 0.073 |
| 写 mp4 | 21:56:24，`outputs/ti2v5b_cpu_f5_s1_py311_ulysses4.mp4`，685421 字节 |

五帧都是 `(704, 1280, 3)`，没有一帧全 0。像素均值依次是 26.6、33.2、38.5、39.4、42.0。

8 进程仍是 `ti2v_5b_cpu_ulysses.sh` 的默认值。节点的 `memSched` 能盖住 8 份 DiT 时，把 `ULYSSES_WORLD` 设为 8，并让 `ULYSSES_CPUS` 等于 `dsub -R` 里的 `cpu`。
