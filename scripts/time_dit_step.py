"""Time one TI2V DiT denoising step: conditional and unconditional forward.

Exclusive time is measured with pre/post hooks. Attention and RoPE are
functions, so they are wrapped separately. Their time sits inside the
attention module and is not added again on top of the Linear leaves.
"""
import sys
import time
from collections import defaultdict

sys.path.insert(0, "/home/share/sibowen/zhenghao/Wan2.2")

import torch
import wan.modules.model as model_mod
from wan.modules.model import WanModel

CKPT = "/home/share/sibowen/zhenghao/Wan2.2-TI2V-5B"
SEQ_LEN = 1760
LATENT_SHAPE = (48, 2, 44, 80)


def role_of(name, module):
    cls = type(module).__name__
    if name.endswith(".ffn.0"):
        return "linear.ffn_up"
    if name.endswith(".ffn.2"):
        return "linear.ffn_down"
    if ".self_attn.q" in name:
        return "linear.self_q"
    if ".self_attn.k" in name:
        return "linear.self_k"
    if ".self_attn.v" in name:
        return "linear.self_v"
    if ".self_attn.o" in name:
        return "linear.self_o"
    if ".cross_attn.q" in name:
        return "linear.cross_q"
    if ".cross_attn.k" in name:
        return "linear.cross_k"
    if ".cross_attn.v" in name:
        return "linear.cross_v"
    if ".cross_attn.o" in name:
        return "linear.cross_o"
    if "text_embedding" in name and isinstance(module, torch.nn.Linear):
        return "linear.text"
    if name.endswith("head.head") or name == "head.head":
        return "linear.head"
    if isinstance(module, torch.nn.Linear):
        return "linear.other"
    if isinstance(module, torch.nn.Conv3d):
        return "conv.patch"
    if cls == "GELU":
        return "gelu"
    if cls == "WanRMSNorm":
        return "norm.rms"
    if cls == "WanLayerNorm":
        return "norm.layer"
    return None


def main():
    torch.manual_seed(42)
    print(f"torch {torch.__version__} threads {torch.get_num_threads()}", flush=True)
    started = time.perf_counter()
    model = WanModel.from_pretrained(CKPT)
    model.eval().requires_grad_(False)
    model.to(dtype=torch.bfloat16)
    print(f"DIT_LOAD_S {time.perf_counter() - started:.3f}", flush=True)

    inclusive = defaultdict(float)
    calls = defaultdict(int)
    children = defaultdict(list)
    roles = {}
    modules = dict(model.named_modules())
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        if name:
            children[parent].append(name)
        roles[name] = role_of(name, module)

        def pre(mod, inputs, name=name):
            mod._dit_t0 = time.perf_counter()

        def post(mod, inputs, output, name=name):
            inclusive[name] += time.perf_counter() - mod._dit_t0
            calls[name] += 1

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)

    fn_time = defaultdict(float)
    fn_calls = defaultdict(int)

    def wrap(name, fn):
        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                fn_time[name] += time.perf_counter() - t0
                fn_calls[name] += 1
        return wrapped

    model_mod.flash_attention = wrap("flash_attention", model_mod.flash_attention)
    model_mod.rope_apply = wrap("rope_apply", model_mod.rope_apply)

    noise = torch.randn(*LATENT_SHAPE)
    contexts = [
        torch.randn(27, model.text_dim, dtype=torch.bfloat16),
        torch.randn(126, model.text_dim, dtype=torch.bfloat16),
    ]
    timestep = torch.tensor([500.0])

    def forward_once(context):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
            return model([noise], t=timestep, context=[context], seq_len=SEQ_LEN)[0]

    step_started = time.perf_counter()
    for index, context in enumerate(contexts):
        t0 = time.perf_counter()
        out = forward_once(context)
        print(
            f"FORWARD {index} {time.perf_counter() - t0:.3f} "
            f"shape={tuple(out.shape)} finite={int(torch.isfinite(out).sum())}/{out.numel()}",
            flush=True,
        )
    print(f"STEP_S {time.perf_counter() - step_started:.3f}", flush=True)

    exclusive = {}
    names = list(inclusive)
    for name in names:
        child_sum = sum(inclusive[child] for child in children[name] if child in inclusive)
        exclusive[name] = max(0.0, inclusive[name] - child_sum)

    grouped = defaultdict(float)
    grouped_calls = defaultdict(int)
    for name, seconds in exclusive.items():
        role = roles.get(name)
        if role is None:
            continue
        grouped[role] += seconds
        grouped_calls[role] += calls[name]

    for name in ("flash_attention", "rope_apply"):
        grouped[name] = fn_time[name]
        grouped_calls[name] = fn_calls[name]

    accounted = sum(grouped.values())
    print(f"ACCOUNTED_S {accounted:.3f}", flush=True)
    print("OP calls exclusive_s mean_s", flush=True)
    for role, seconds in sorted(grouped.items(), key=lambda item: -item[1]):
        n = grouped_calls[role]
        mean = seconds / n if n else 0.0
        print(f"{role} {n} {seconds:.3f} {mean:.3f}", flush=True)


if __name__ == "__main__":
    main()
