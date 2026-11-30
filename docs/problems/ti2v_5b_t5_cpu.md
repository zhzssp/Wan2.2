# TI2V-5B 的 T5 在鲲鹏 CPU 上的加载与卸载

umT5-XXL encoder 的检查点是 `models_t5_umt5-xxl-enc-bf16.pth`，11.4 GB，bfloat16，约 56.8 亿参数。词表 256384，隐藏维 4096，FFN 10240，24 层。Decoder 不参与 TI2V。正向和负向 prompt 各编码一次之后，去噪循环只用已经算好的向量，不再用这 11.4 GB 权重。

## 随机初始化把加载拖到四十分钟以上

官方 `T5Encoder` 在读检查点之前先把整份模型建成 float32。每个 `nn.Linear` 在构造时做一次 `kaiming_uniform_`，`T5Encoder.apply(init_weights)` 再对 Q、K、V、O 和三路 FFN 做一遍 `nn.init.normal_`。然后 `_t5()` 把这约 22.7 GB 转成 bfloat16，最后 `load_state_dict` 用检查点覆盖全部随机数。

`WanTI2V` 把 T5 建在 CPU 上。`nn.init` 走 PyTorch 的 intra-op 线程池，线程数由作业分到的核和 `OMP_NUM_THREADS` 决定。在 `q_hpcapp` 的鲲鹏节点上，这次随机填充超过 40 分钟仍未结束。同一条路径在 RTX 5090 机器上很快：参数若建在 CUDA 上，填充是 GPU kernel；即便建在 CPU 上，那台机器的核数和内存带宽也够把这 22.7 GB 在一两分钟内写完。慢的是被丢掉的 float32 随机数，不是鲲鹏指令集把进程挂死。

```mermaid
flowchart TD
    A["WanTI2V 构造 T5EncoderModel<br/>device = CPU"] --> B["_t5：在 CPU 上 new T5Encoder"]
    B --> C["Embedding.reset_parameters<br/>normal_，约 10 亿个 float32"]
    B --> D["每个 Linear.reset_parameters<br/>kaiming_uniform_"]
    C --> E["apply init_weights<br/>Q、K、V、O 和三路 FFN 再 normal_ 一次"]
    D --> E
    E --> F["model.to bfloat16<br/>约 22.7 GB 降到 11.4 GB"]
    F --> G["torch.load 读 11.4 GB 检查点"]
    G --> H["load_state_dict 拷进已有存储<br/>随机数被整份覆盖"]
    H --> I["编码正向和负向 prompt"]
    I --> J["self.text_encoder 仍引用这 11.4 GB"]
```

## 有检查点时跳过初始化

`wan/modules/t5.py` 的 `_t5()` 在传入 `checkpoint_path` 时改成和 VAE 一样的加载：

1. `with torch.device("meta")` 建 `T5Encoder`。参数没有存储，`reset_parameters` 和 `init_weights` 看到 meta 张量就返回。
2. `torch.load(..., map_location="cpu")` 读入 bfloat16 检查点。
3. `load_state_dict(..., assign=True)` 把检查点的存储直接接成参数，不再往一份预先分配的 float32 模型里拷。
4. 只有 dtype 或 device 和检查点不一致时才 `model.to(...)`。

```mermaid
flowchart TD
    A["WanTI2V 构造 T5EncoderModel<br/>传入 checkpoint_path"] --> B["with torch.device meta<br/>new T5Encoder，参数没有存储"]
    B --> C["reset_parameters 与 init_weights<br/>看到 meta 张量后返回"]
    C --> D["torch.load map_location=cpu<br/>读入 bfloat16 检查点"]
    D --> E["load_state_dict assign=True<br/>检查点存储直接成为参数"]
    E --> F{"dtype 和 device<br/>已经是 bfloat16、CPU？"}
    F -->|是| G["不再 model.to"]
    F -->|否| H["model.to 到请求的 dtype 和 device"]
    G --> I["编码正向和负向 prompt"]
    H --> I
    I --> J["_release_text_encoder<br/>del、gc.collect、malloc_trim"]
    J --> K["去噪循环只保留 context 向量"]
```

作业 `2316401`（`generate.py --task ti2v-5B`，5 帧、4 步、`1280×704`）的日志是 `T5_LOAD_S 14.05`。这 14.05 秒是 `torch.load` 加 `load_state_dict`，不含 meta 建图和分词器。加载结束时权重是 bfloat16、在 CPU 上。没有检查点的构造路径仍走原来的随机初始化。

## 编码之后卸出内存

GPU 机器上可以把 T5 留在主机内存里，去噪只用显存里的向量。鲲鹏这条路径上 DiT 和 VAE 也在同一块 CPU 内存里跑，`.cpu()` 并不释放那 11.4 GB。

`wan/textimage2video.py` 的 `t2v()` 和 `i2v()` 在两次编码之后调用 `_release_text_encoder()`。此时 `context` 和 `context_null` 已经是普通张量。函数把 `self.text_encoder` 置空并 `del`，再 `gc.collect()`。glibc 往往不把 PyTorch 还回来的 arena 交还给系统，所以接着调用 `malloc_trim(0)`，日志是 `Released T5 encoder from CPU memory`。分词器随编码器一起释放。这次 `WanTI2V` 只生成一条视频；卸掉之后不能再对同一个对象编码。
