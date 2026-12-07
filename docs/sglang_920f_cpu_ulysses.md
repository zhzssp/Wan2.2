# SGLang_920F 在深超上的 Ulysses

这份设计把 Wan2.2 已经在鲲鹏 CPU 上跑通的一维 Ulysses 接到 `SGLang_920F` 的 `kunpeng-main`（分支 `wan22`）。切分对象仍是一次 DiT 前向里的视频 token。每个进程保存完整权重，激活按序列切开，只在自注意力里用 all-to-all 换成 head 维。进程组用 gloo，注意力用 SDPA。Ring 保持关闭。

Wan2.2 仓库里的对应实现和 4 进程验证见 [TI2V-5B 在鲲鹏 CPU 上启用 Ulysses](ti2v_5b_cpu_ulysses.md)。GPU 上的原切分见 [TI2V-5B 推理侧并行方式](ti2v_5b_parallelism.md)。代码在深超的 `~/zhenghao/SGLang_920F/kunpeng-main`，本地对照树是 `E:\SGLang_920F`。

## 1. 和 Wan2.2 对齐的部分

TI2V-5B 是单条 DiT：30 层，隐藏维 3072，24 个 head，head 维 128。一次生成的 batch 是 1。条件前向和无条件前向串行各算一次，CFG 不另开进程组。

| 步骤 | Wan2.2 CPU | SGLang_920F CPU |
| --- | --- | --- |
| 进程组 | 默认组，`backend="gloo"` | 平台选 gloo；Ulysses 组是 SP 组在 `ring_degree=1` 时的那一组 |
| 权重 | 每进程一份完整 DiT，CPU 上拒绝 FSDP | 同样每进程一份完整 DiT，`tp_size=1` |
| 切序列 | `sp_dit_forward` 在 patch、时间、文本嵌入之后 `chunk` | `WanTransformer3DModel.forward` 在 patch 之后按 token 下标切开 |
| 自注意力 | `distributed_attention`：`dist.all_to_all` | `USPAttention`：gloo 上 `all_to_all_single` |
| 注意力核 | CPU 上的 `scaled_dot_product_attention` | `SDPABackend` |
| 交叉注意力 | 不替换，query 用本地序列，文本 K/V 完整 | `skip_sequence_parallel=True`，同样不交换 |
| 文本 | 不切 | 不切 |
| RoPE | 按本 rank 的全局 token 取频率 | `_compute_rope_for_sequence_shard` 用同一段全局下标 |
| 层末 | `head` 在分片上算，再 `gather_forward` | 先 all-gather 序列，再做 `norm_out` 和 `proj_out` |

通信的数据量相同：每层自注意力对 q、k、v 和输出各做一次等分 all-to-all，一层 4 次。Wan 用 `chunk`、`dist.all_to_all`、`cat`。SGLang 先把要切开的那一维换到最前面，再对扁平张量做 `all_to_all_single`。

层末的差别只在输出投影。Wan 的 `head` 吃本地序列，收集发生在它之后。SGLang 在 30 层之后先把序列拼回，再在完整序列上做输出 LayerNorm 和 `proj_out`。30 层里的 FFN、Norm 和残差仍在本地序列上。

## 2. 进程组

CPU 平台的 `get_torch_distributed_backend_str()` 返回 `gloo`。`init_distributed_environment` 在 CPU 上不传 `device_id`。冒烟脚本把并行度设成：

```text
tp_size            = 1
ulysses_degree     = WORLD_SIZE
ring_degree        = 1
sp_size            = WORLD_SIZE
enable_cfg_parallel = False
```

`dit` 的并行规模是这些度数的乘积。两个 rank 不能同时充当 CFG 组和 Ulysses 组，所以 CFG 留在同一次进程里的两次前向。

`ring_degree` 必须是 1。`USPAttention` 只在 FlashAttention 或 SageAttention 上接受 Ring，CPU 平台只注册 SDPA。进程组仍按 `ulysses_degree × ring_degree` 创建，Ring 组的大小是 1，注意力路径不进入 Ring。

Ulysses 的 all-to-all 看到组后端是 gloo 时，调用 `torch.distributed.all_to_all_single`。GPU 用的 `torch.distributed._functional_collectives` 不进入这条路径。30 层结束后的序列 `all_gather` 也走 gloo：共享内存集合通信要 `sgl_kernel` 里真有对应算子，鲲鹏这份环境没有。

## 3. 一次前向里序列怎么切

Wan 管道在 `SamplingParams` 里会打开 `enable_sequence_shard`。这时 `shard_latents_for_sp` 直接把潜变量整份返回，不按时间维切。切分发生在 token 上，入口是 `WanTransformer3DModel.forward`：`enable_sequence_shard` 为真且 `sp_size > 1`。

每个 rank 都先用完整权重做 patch 嵌入，得到 `[B, S, 3072]`。`S` 补到进程数的整数倍，rank `r` 留下 `[r·S/P, (r+1)·S/P)`。TI2V 的逐 token 时间调制在算完 6 组调制之后按同一下标切开。RoPE 用这段 token 的全局坐标 `(t, h, w)`，位置和切开前一致。

直接调用 `WanTransformer3DModel`、并且 `forward_batch` 为空时，`enable_sequence_shard` 不生效。`scripts/ti2v_5b_cpu_denoise_profile.py` 就是这条单进程路径，用来统计算子时间，不进入 Ulysses。

自注意力在本地序列、全部 24 个头上做 Q/K/V。张量是 `[B, S/P, 24, 128]`。`_usp_input_all_to_all(..., head_dim=2)` 把它换成 `[B, S, 24/P, 128]`。SDPA 在 `24/P` 个头上看到完整序列。反向 all-to-all 回到 `[B, S/P, 24, 128]`，输出投影和 FFN 留在这段序列上。

5 帧、`1280×704` 的序列长度是 1760。4 个进程时每进程 440 个 token、6 个 head。121 帧的 27280 能被 2、4、8 整除。

交叉注意力不交换。`WanT2VCrossAttention` 里的 `USPAttention` 在构造时带 `skip_sequence_parallel`。query 来自本地 `S/P` 个视频 token，key/value 来自每个进程上各算一份的完整文本嵌入。

## 4. 开多少进程，一个进程绑多少核

进程数不是从核数推出来的，就是环境变量 `ULYSSES_WORLD`。它必须整除 24 个 head。大于 1 的合法值是 2、3、4、6、8、12、24，并且等于 `WORLD_SIZE`。每个进程一份完整 bf16 DiT，内存随进程数增加。Wan2.2 在 8 进程时，8 份 DiT 大约 160 GB，调度器经常给不出这么多内存，当时把进程数降到 4。

`scripts/ti2v_5b_cpu_smoke.sh` 的默认值是 `ULYSSES_WORLD=2`，并且要求至少 2。`ULYSSES_CPUS` 默认 8，应当和 `dsub -R "cpu=..."` 一致。每个进程的 OpenMP、MKL、OpenBLAS 线程数是 `ULYSSES_CPUS / ULYSSES_WORLD`，余数分给靠前的 rank。8 个核、2 个进程就是每进程 4 个线程。这不是一个进程绑一个核。

启动时读 `/proc/self/status` 的 `Cpus_allowed_list`。允许的核数达到在线核数的 90%，就视为 Donau 只记下了申请的核数，进程仍能看见整机。这时不调用 `numactl`。进程可以调度到全部核上，只用线程数避免几个 rank 同时跑满 608 个线程。

cgroup 真的只给出一小段核时，脚本把允许列表按进程切成连续片段，用 `numactl --physcpubind` 绑上去，并设置 `OMP_PROC_BIND=close`。绑的是一段核。Wan2.2 的 `scripts/ti2v_5b_cpu_ulysses.sh` 在这种情况下还会按完整 NUMA 节点分组并加 `--membind`。SGLang 这份冒烟脚本没有做内存节点绑定。节点本身是 608 核、两路，NUMA 0–15 是计算核，16–31 是 HBM。

单进程去噪计时不走这个启动脚本。`scripts/ti2v_5b_cpu_denoise_profile.sh` 固定 `WORLD_SIZE=1`，`OMP_NUM_THREADS` 默认 64，没有 `numactl`。提交时 `dsub` 申请 `cpu=64`。

## 5. 已经在计算节点上确认过的范围

作业 `2438537`，节点 `cn12047`。`dsub` 申请 `cpu=8`，`ULYSSES_WORLD=2`。日志是 `layout=unconfined`，允许列表 592/608，两个 rank 各 4 个线程，没有绑核。确认了 CPU 平台、gloo、`libsve_sbgemm.so` 下的有限 bf16 GEMM，以及一次 Ulysses 交换加 SDPA：输入 `(1, 4, 4, 8)`，交换后 `(1, 8, 2, 8)`。该作业在进入去噪前向之前退出。

作业 `2439283`，节点 `cn12062`，是单进程的一次去噪步（条件与无条件两次前向），序列长度 1760，没有 all-to-all。825 个权重全部载入，两次输出都有限，步耗时 849.762 秒。算子表里 SDPA 占 685.110 秒。
