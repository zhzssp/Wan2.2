# 调用 libkutacc 之前还要做准备，而且它盖不住整条推理

`third_party/kutacc` 编出来的 `libkutacc.so`（CMake 目标名 `kutacc`，版本 25.1.RC1）是鲲鹏上的算子实现。Wan2.2 的 Python 调用不到这个库里的 C 函数。中间是 `sgl-kernel`：它把 `at::Tensor` 转成 KuTACC 的张量，分配临时缓冲，再注册成 `torch.ops.sgl_kernel.*`。

因此「库里有这个符号」和「Wan 的前向可以调用」不是一回事。能复用的算子，在第一次调用之前都还有准备步骤。库里没有、或公式对不上的算子，加封装也不会变成 Wan 的算子。

PyTorch 的 CPU 实现只用来把管线跑通，并留下数值对照。下面「需新写」的每一项，最终都要换成鲲鹏 920 上的实现。Dropout 在 `eval()` 之后不改变数值，不计入。

统计范围是文生视频、图生视频、TI2V 共用的前向：`wan/modules/model.py` 的 DiT、`wan/modules/t5.py` 的 UMT5、`wan/modules/vae2_2.py` 的 VAE。形状用 TI2V-5B 的默认值：序列 27280，隐藏维 3072，24 head，head 维 128，30 层。算子库以 `SGLang_920F` 的 `kunpeng-main` 为准，源文件必须出现在 `third_party/kutacc/cmake/libkutacc_source_files.cmake` 的编译列表里。只在 `kutacc.h` 里声明、没有 `.cpp` 的符号不算现成算子。

Animate、S2V 还会多出 QuickGELU、Conv1d 和 CLIP 的注意力。那些不在这次计数里。

## 调用前共有的准备

1. 在 920F 计算节点上编出 `libkutacc.so`，再用 `sgl-kernel/pyproject_cpu.toml` 编 `sgl-kernel`，链到仓库外面的预编译 torch 2.9.0（KuPL 线程后端）。`python/pyproject.toml` 里的 `torch==2.11.0` 是上游快照的声明，不是这条路径实际链接的包。`scripts/kunpeng/build_native.sh` 使用 `PIP_NO_INDEX=1` 和 `--no-deps`。
2. 目标 C 函数要在 `sgl-kernel/csrc/cpu/cpu_kunpeng/register_*.cpp` 里有 `m.def`。没有注册名时，Python 里不存在这个算子。
3. 换成鲲鹏算子之前，用同一输入和 PyTorch 的输出比最大绝对误差。对不上就继续用 PyTorch 做对照，不放宽误差来迁就内核。

## 四个可复用内核，各自还要先做的事

这四类的 SME 实现已经在 `libkutacc.so` 里，不需要重写内核。

| 内核 | torch 注册（kunpeng-main） | 调用前要做的事 | Wan 里它能替换的计算 |
| --- | --- | --- | --- |
| `kutacc::bf16_packed_gemm`，配合 `bf16_gemm_pack` | 已有 `bf16_gemm_pack_kunpeng`、`bf16_gemm_prepack_kunpeng`、`bf16_packed_gemm_kunpeng` | 权重在加载后打包一次，激活每次前向打包。左右矩阵都先打包再乘。`M`、`N`、`K` 必须分别是 `tile_m`、`tile_n`、`tile_k` 的整数倍；`K` 和 `tile_k` 为偶数。`bf16_gemm_pack` 的行块、列块按接口说明取 16、64 的倍数。Wan 的这些 Linear 无 bias，bias 指针传空 | DiT 和 UMT5 里全部无 bias 的 `nn.Linear`：QKV、输出投影、FFN、文本嵌入、时间嵌入、Head，以及 T5 的 Q、K、V、O、门控 FFN |
| `kutacc::rmsnorm` | 已有 `rmsnorm_kunpeng` | 输入是 bf16 的二维 `[行, 宽]`，weight 是一维，长度等于宽，`eps` 由调用方传入。Q/K 的 RMSNorm 发生在切 head 之前，宽是 3072，不是 128 | `WanRMSNorm` 和 `T5LayerNorm`。二者都是逐行 RMS 再乘 weight。Wan 的归约在 fp32 里做，内核在 bf16 里做，所以这一项必须先对误差 |
| `kutacc::flash_attention`（另有更简单的 `varlen_attention`） | kunpeng-main 没有注册。`stable` 有 `flash_attention_kunpeng` | 调用方准备打包后的 Q、K、V，以及每线程的分数、最大值、指数和缓冲；传入 `causal`、`softmax_scale` 和两边的累积序列长度。双向注意力传 `causal=false`。`stable` 带工作区的入口把序列长度写成 2048，27280 不能用那层封装。C 接口本身没有这道检查 | DiT 自注意力（27280，24 head，head 维 128，无窗口）和交叉注意力（query 27280，key/value 最长 512）。VAE 中部的单头 `scaled_dot_product_attention` 也是这个内核的形状，1 个 head。27280 和不等长还没有在 Wan 的输入上对过；对不上才改内核 |
| `kutacc::embedding` | 已有 `embedding_kunpeng` | 按 token 下标从权重表拷贝一行。接口带词表区间；整表查找时区间是 `[0, vocab_size)` | UMT5 的词嵌入，以及相对位置桶的 `nn.Embedding`。每条视频只发生在去噪循环之前 |

`flash_attention` 因此不是「打开就能调用」。缺的是 `sgl-kernel` 里那层封装和工作区按真实序列长度分配。内核源文件在 `third_party/kutacc/src/attention/flash_mha/`，编译列表中的 `attention/*.cpp` 会把它收进 `libkutacc.so`。

## 名字相近、但不能当成上面四类来用

| 库里的符号 | 它实际做的事 | 为什么替换不了 Wan 的对应计算 |
| --- | --- | --- |
| `flash_mla_dense_decode_kunpeng` | 分页 KV 上的 MLA，head 维 576，value 维 512 | DiT 是 head 维 128 的双向注意力 |
| `rope_kunpeng` | 一维 `position_ids` 加上 `(max_seq, head_size)` 的 cos/sin cache | `rope_apply` 把 head 维拆成三段，按网格 `(帧, 高, 宽)` 做复数乘。TI2V 的网格是 `(31, 22, 40)` |
| `silu_mul_quant`、`bf16_silu_pack_kunpeng` | SiLU(gate) 乘 up，再量化成 int8 | 时间嵌入和 VAE 要的是逐元素 SiLU |
| `mul_scalar_add` | bf16 上的标量乘加 | 调制是 fp32 的按通道缩放、平移和门控 |
| `layernorm_noparams`、`layernorm_pack_bf16` | 只在 `kutacc.h` 里声明 | `src/alphafold3` 已删除，没有可链接的 `.cpp` |
| `scale_softmax` | 按行缩放后再 softmax | UMT5 还要在分数上加相对位置偏置和 padding mask，并且不做 `1/sqrt(head_dim)` |
| `fp8_packed_gemm_bf16_kunpeng`、MoE、`argmax_kunpeng`、`set_kv_buffer_kunpeng` | GLM-5.3 的 FP8、专家并行、采样和 KV cache | 这条推理的权重是 bf16，采样是 UniPC，DiT 没有分页 KV |

## 需要新写的鲲鹏算子

下表是推理图里没有可链接内核的计算。PyTorch 可以先把它们跑通，最终每一行都要有鲲鹏实现。

| 序号 | 算子 | 代码里的形状和公式 | 出现位置 |
| --- | --- | --- | --- |
| 1 | LayerNorm | 在 fp32 中归约，再 cast 回原 dtype。`norm1`、`norm2`、Head 无仿射参数。`cross_attn_norm=True` 时 `norm3` 有仿射；T2V、I2V、TI2V、Animate 的配置都打开了这个开关 | `WanLayerNorm`。每层三处，再加 Head 一处 |
| 2 | 三维 RoPE | head 维按 `c-2(c/3)`、`c/3`、`c/3` 拆开，分别沿帧、高、宽取频率，做复数乘。只作用在自注意力的 Q、K | `wan/modules/model.py` 的 `rope_apply`。每层两次 |
| 3 | GELU-tanh | `approximate='tanh'`。T5 里的 `GELU` 是同一公式：`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` | DiT 的 FFN 和文本嵌入；UMT5 的门控 FFN |
| 4 | SiLU | 逐元素，不带门控配对，也不量化 | DiT 的时间嵌入和时间投影；VAE 的 `ResidualBlock` |
| 5 | 通道调制 | fp32。块内 6 段向量做 `x * (1 + scale) + shift`，残差再乘门控。Head 另有 2 段 | `WanAttentionBlock`、`Head` |
| 6 | Conv3d | 核与步长都是 `(1, 2, 2)`，把 latent 打成 token | DiT 的 `patch_embedding`。每次前向一次 |
| 7 | CausalConv3d | 时间维按因果方式 `F.pad`，再做 `Conv3d`。上一帧的边界留在 cache 里，31 帧串行 | `vae2_2.py` 的解码器，以及图生视频的编码器 |
| 8 | Conv2d | `1×1` 和 `3×3`，stride 为 1 或 2，部分前面有 `ZeroPad2d` | VAE 的上下采样，以及空间注意力的 QKV 和输出投影 |
| 9 | 最近邻上采样 | `nearest-exact`，空间放大 2 倍。实现把输入转成 fp32 再算，然后 cast 回去 | `vae2_2.py` 的 `Upsample` |
| 10 | 带加性 bias 的注意力 | `einsum` 得到分数，加上相对位置偏置和 padding mask，fp32 softmax，再 `einsum` 乘 V。不乘 `1/sqrt(head_dim)`。序列不超过 512 | `T5Attention`。Q、K、V、O 的 Linear 仍用第 1 个可复用内核；要新写的是 bias、mask 和 softmax 这段。每条视频 2 次编码、24 层 |
| 11 | 通道优先的归一化 | `F.normalize` 沿通道做 L2，再乘 `sqrt(dim)` 和 `gamma`，可选 bias。归约轴在 NCHW 的通道维，公式里没有 `rmsnorm` 的 `eps` | VAE 的 `RMS_norm`。不能改调 `rmsnorm_kunpeng` |
| 12 | 正弦时间编码 | fp64 的外积，`cos` 与 `sin` 拼成时间向量，再交给时间嵌入的 Linear | `sinusoidal_embedding_1d`。每次 DiT 前向一次 |
| 13 | 采样逐元素运算 | CFG：`uncond + scale * (cond - uncond)`。UniPC 的 `step` 更新 latent | 去噪循环的外层。不是神经网络层，库里也没有对应内核 |

第 10 项不要整个重写成另一套 GEMM。矩阵乘归到可复用的 BF16 GEMM，新内核只覆盖「加 bias、加 mask、softmax、乘 V」。第 7 项和第 8 项里的 pad 跟卷积做在一起，不单独计一个算子。`unpatchify` 是 `reshape`，不单列。

## 计数

| 归类 | 数量 | 内容 |
| --- | --- | --- |
| 可复用的内核 | 4 | BF16 GEMM、RMSNorm、`flash_attention`、Embedding 查表 |
| 其中已经能从 Python 调用 | 3 | GEMM、RMSNorm、Embedding。注意力还要写 `sgl-kernel` 封装，并把工作区按 27280 分配 |
| 需新写的算子 | 13 | 上表第 1 到第 13 项 |
| 库里有、这条推理不使用 | 7 类 | FlashMLA、一维 RoPE、SiLU 门控量化、标量乘加、头文件里的 LayerNorm、`scale_softmax`、FP8 / MoE / 采样 / KV cache |

这 4 个可复用内核覆盖的是热路径上的 Linear、DiT 的两次注意力、Q/K 与 T5 的 RMSNorm，以及去噪前的两次查表。13 个新算子里，DiT 每层都会碰到的是 LayerNorm、三维 RoPE、GELU-tanh、SiLU 和通道调制。卷积、上采样和 VAE 的通道归一化每个视频进入一次。UMT5 的 bias 注意力每条视频进入两次。
