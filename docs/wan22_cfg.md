# Wan2.2 中的 Classifier-Free Guidance

本文说明当前仓库的推理代码如何使用 classifier-free guidance（CFG）。调用顺序以 TI2V-5B 的 `WanTI2V.t2v()` / `i2v()` 为准。T2V-A14B、I2V-A14B 使用同一公式，差别是引导系数按噪声高低分成两档。这条公式作用在 DiT 预测的速度上，积分本身见 [Wan2.2 中的 Rectified Flow](wan22_rectified_flow.md)。

Pipeline 里它出现在哪一步，见 [TI2V-5B 推理范围与 Pipeline](ti2v_5b_inference.md) 第 5.3 节。

## 1. 推理时 CFG 在哪里

CFG 不改 DiT 的层，也不改 σ 网格。它在同一步、同一份 latent 上把网络跑两次，一次吃正向文本，一次吃负向文本，再把两次速度合成一条，交给求解器。

一次采样步里和 CFG 对应的只有这三件事：

1. 请求开始时，umT5 把正向字符串编成 `context`，把负向字符串编成 `context_null`。这两次编码不在 50 步循环里面。
2. 每个 σ 上，DiT 用同一 latent、同一 timestep，分别带上这两段文本，得到 \(v_{\mathrm{cond}}\) 和 \(v_{\mathrm{uncond}}\)。
3. 合成后再调用 `scheduler.step`。求解器看到的是已经混合过的一条速度。

默认 50 步因此是 100 次 DiT 前向。T5 每个请求只有 2 次。

## 2. 正向和负向各指什么

正向是用户希望画面出现的内容，也就是 `generate.py` 的 `--prompt`，传入 `t2v()` / `i2v()` 的 `input_prompt`。负向是希望模型离开的内容，参数名是 `n_prompt`。

`WanTI2V.generate()` 的默认 `n_prompt=""`。空串在 `t2v()` 和 `i2v()` 开头被换成配置里的默认串：

```python
if n_prompt == "":
    n_prompt = self.sample_neg_prompt
```

`sample_neg_prompt` 来自 `wan/configs/shared_config.py`，T2V-A14B、I2V-A14B、TI2V-5B 共用。原文是一条中文缺陷列表：过曝、静止、模糊、字幕、畸形的手和脸、多余手指、杂乱背景等。`generate.py` 没有负向 prompt 的命令行参数，命令行路径始终用这串默认文本。直接调用 `t2v()` / `i2v()` 时可以传入别的 `n_prompt`。

两段字符串各自进一次 `T5EncoderModel`：

```python
context = self.text_encoder([input_prompt], self.device)
context_null = self.text_encoder([n_prompt], self.device)
```

返回值是去掉 padding 之后的列表，元素形状 `[L, 4096]`，\(L\le 512\)。DiT 内部再 pad 回 512，经 Text MLP 变成隐藏维上的条件。TI2V 的隐藏维是 3072，A14B 是 5120。交叉注意力用视频 token 做 query，用这段文本做 key / value。

`--use_prompt_extend` 只替换正向字符串，发生在构造 `WanTI2V` 之前。负向串和 CFG 公式不变，见 [TI2V-5B 的 Prompt 改写](ti2v_prompt_alignment.md)。

## 3. 公式

记引导系数为 \(s\)。仓库里的变量名是 `guide_scale`，配置项是 `sample_guide_scale`。

\[
v = v_{\mathrm{uncond}} + s\,(v_{\mathrm{cond}} - v_{\mathrm{uncond}})
\]

TI2V 写成：

```python
noise_pred = noise_pred_uncond + guide_scale * (
    noise_pred_cond - noise_pred_uncond)
```

`noise_pred` 这个名字是从扩散代码留下来的。在本仓库里它是 rectified flow 的速度 \(v\)，形状与当前 latent 相同。TI2V 文生视频默认是 `[48, 31, 44, 80]`。

\(s=1\) 时上式等于 \(v_{\mathrm{cond}}\)，负向速度被减掉。\(s>1\) 时，沿「正向减去负向」的方向再走一截，预测比单次正向前向更远离负向文本里的那些缺陷。TI2V-5B 的默认 \(s=5\)。\(s\) 越大，画面越贴正向文本，也越容易过饱和、动作发僵。

CFG 发生在 `scheduler.step` 之前。求解器随后做的 \(x_0=x_\sigma-\sigma v\) 和沿 σ 的积分，用的是混合后的 \(v\)。注意力、RoPE、FFN 里没有这个加减法。

## 4. TI2V-5B 的采样循环

`wan/configs/wan_ti2v_5B.py` 把 `sample_guide_scale` 设为标量 `5.0`。文生视频和图生视频共用这一个数。`--sample_guide_scale` 可以在命令行覆盖；缺省时 `generate.py` 从任务配置读入。

`t2v()` 在进循环前把两段文本装进字典，latent 和序列长度相同：

```python
arg_c = {'context': context, 'seq_len': seq_len}
arg_null = {'context': context_null, 'seq_len': seq_len}
```

循环体内两次调用是同一个 `self.model`、同一份 `latent_model_input`、同一条 `timestep`：

```python
noise_pred_cond = self.model(
    latent_model_input, t=timestep, **arg_c)[0]
noise_pred_uncond = self.model(
    latent_model_input, t=timestep, **arg_null)[0]

noise_pred = noise_pred_uncond + guide_scale * (
    noise_pred_cond - noise_pred_uncond)

temp_x0 = sample_scheduler.step(
    noise_pred.unsqueeze(0),
    t,
    latents[0].unsqueeze(0),
    return_dict=False,
    generator=seed_g)[0]
latents = [temp_x0.squeeze(0)]
```

`i2v()` 的三次赋值与此相同，引导系数仍是这一个标量。两条路径都没有 `if guide_scale > 1`。把系数设成 1 时，公式虽然退化为正向速度，无条件前向仍会执行。

因此默认 50 步、每步 2 次前向，DiT 共 100 次。循环不把无条件结果留到下一步。论文里的 CFG cache 没有接进这条循环，见 [Diffusion cache 没有进入本仓库的推理实现](problems/diffusion_cache.md)。

## 5. 两次前向共享什么

共享的是除文本以外的条件。换掉的只有 `context`。

| 张量 | 条件前向 | 无条件前向 |
| --- | --- | --- |
| 当前 latent | 同一步的同一份 | 同左 |
| timestep | 同一条，已按 token 铺开 | 同左 |
| 文本 | 正向 `context` | 负向 `context_null` |
| DiT 权重 | 同一份 `WanModel` | 同左 |

文生视频调用 `masks_like(..., zero=False)`，mask 全是 1，所有 token 的 timestep 都是当前 σ。图生视频调用 `masks_like(..., zero=True)`，第 0 个 latent 帧被写成图像的 VAE 编码，这些 token 的 timestep 为 0。这张 mask 在两次前向里是同一张。每步积分之后，`i2v()` 再执行

```python
latent = (1. - mask2[0]) * z[0] + mask2[0] * latent
```

把第 0 帧写回图像编码。负向分支不撤掉这帧图像。

I2V-A14B 的图像走另一条路：mask 与图像 latent 拼成 `y`，和噪声在通道维拼接后进入第一层卷积。`arg_c` 和 `arg_null` 都带同一个 `y`，见 `wan/image2video.py`。负向分支同样只换文本。

## 6. A14B 把一个标量拆成两档

T2V-A14B 与 I2V-A14B 的合成式和 TI2V 相同。差别是 `sample_guide_scale` 为二元组 `(低噪声, 高噪声)`，并且每步先按 boundary 选一份专家，再选这一档的 \(s\)。

`wan/text2video.py`：

```python
model = self._prepare_model_for_timestep(
    t, boundary, offload_model)
sample_guide_scale = guide_scale[1] if t.item(
) >= boundary else guide_scale[0]

noise_pred_cond = model(
    latent_model_input, t=timestep, **arg_c)[0]
noise_pred_uncond = model(
    latent_model_input, t=timestep, **arg_null)[0]

noise_pred = noise_pred_uncond + sample_guide_scale * (
    noise_pred_cond - noise_pred_uncond)
```

配置值：

| 任务 | `boundary` | `sample_guide_scale` | 高噪声（\(t\) 更大）用 |
| --- | --- | --- | --- |
| T2V-A14B | 0.875 | `(3.0, 4.0)` | 4.0 |
| I2V-A14B | 0.900 | `(3.5, 3.5)` | 3.5 |

比较前，代码把 `boundary` 乘上 `num_train_timesteps`（1000）。T2V 在整数时间步 \(\ge 875\) 时用高噪声专家和 4.0，以下用低噪声专家和 3.0。I2V 的分界是 900，两档系数相同，切换的是专家而不是 \(s\)。

`guide_scale` 传入元组时按上表选取；调用方若传入一个数，两段噪声共用该数。TI2V 没有专家切换，配置里就是一个数。

## 7. 代码落点

| 内容 | 位置 |
| --- | --- |
| 默认负向字符串 | `wan/configs/shared_config.py` 的 `sample_neg_prompt` |
| TI2V 的 \(s=5\) | `wan/configs/wan_ti2v_5B.py` 的 `sample_guide_scale` |
| 命令行覆盖 \(s\) | `generate.py` 的 `--sample_guide_scale` |
| 空负向串回落到默认值 | `WanTI2V.t2v()`、`WanTI2V.i2v()` |
| 两次 T5 编码 | 同上，`text_encoder([input_prompt])` 与 `text_encoder([n_prompt])` |
| 速度上的混合 | `wan/textimage2video.py` 约 383–389 行；`i2v()` 约 584–593 行 |
| A14B 两档 \(s\) | `wan/text2video.py`、`wan/image2video.py` 的采样循环 |
| 文本进入网络的位置 | `wan/modules/model.py` 的 `WanCrossAttention`。query 来自视频，key / value 来自 `context` |

S2V 与 Animate 也使用同一混合式，但 `guide_scale > 1` 才构造无条件参数并做第二次前向。Animate 的默认系数是 1，因此默认路径只有条件前向。TI2V 与 A14B 没有这道判断。

## 8. 仓库里没有的部分

训练 CFG 时，通常以一定概率丢掉文本条件，让同一套权重同时学会 \(v_{\mathrm{cond}}\) 和 \(v_{\mathrm{uncond}}\)。本仓库只有推理，没有条件丢弃，也没有对应的损失。推理直接消费已经学好的权重：换一段 `context`，就得到另一条速度。

也没有按步跳过无条件分支、再拿残差把细节补回去的 CFG cache。每一步的两次前向都是完整的 `WanModel.forward`。
