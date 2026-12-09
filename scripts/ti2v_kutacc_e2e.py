"""TI2V-5B Ulysses end-to-end run with packed bf16 GEMM and flash attention.

Replaces the 240 attention projections and the 60 FFN linears with packed
bf16 GEMM, and Wan's CPU SDPA path with flash attention. Text, time, and the
VAE stay on their existing kernels. Rank 0 writes the mp4; every rank prints
stage and operator times.
"""
import ctypes
import os
import runpy
import sys
import time

sys.path.insert(0, "/home/share/sibowen/zhenghao/Wan2.2")

import numpy as np
import torch


def _solve(A, B, *, left=True):
    if left is False:
        raise RuntimeError("torch.linalg.solve left=False is not wrapped")
    a = A.detach().to(dtype=torch.float64).cpu().numpy()
    b = B.detach().to(dtype=torch.float64).cpu().numpy()
    x = np.linalg.solve(a, b)
    return torch.from_numpy(np.ascontiguousarray(x)).to(dtype=A.dtype, device=A.device)


torch.linalg.solve = _solve

_WALL0 = time.perf_counter()
_STAGES = {}
_OPS = {}
_LIB = None
_BGEMM_WORKSPACES = {}
_FALLBACKS = 0


def _rank():
    return int(os.environ.get("RANK", "0"))


def _add(table, name, dt):
    slot = table.get(name)
    if slot is None:
        table[name] = [1, float(dt)]
    else:
        slot[0] += 1
        slot[1] += float(dt)


def _env_threads():
    raw = os.environ.get("OMP_NUM_THREADS", "32").strip()
    return raw if raw.isdigit() and int(raw) > 0 else "32"


os.environ.setdefault("TI2V_BGEMM_THREADS", _env_threads())
os.environ.setdefault("TI2V_FLASH_THREADS", _env_threads())
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")


def _load_lib():
    lib_path = os.environ.get(
        "TI2V_BGEMM_LIB",
        "/home/share/sibowen/zhenghao/kutacc/ti2v/libti2v_bgemm.so",
    )
    affinity = os.sched_getaffinity(0)
    lib = ctypes.CDLL(lib_path)
    os.sched_setaffinity(0, affinity)
    i64 = ctypes.c_int64
    lib.ti2v_bgemm_threads.restype = ctypes.c_int
    lib.ti2v_bgemm_plan.argtypes = [
        i64, i64, ctypes.POINTER(i64), ctypes.POINTER(i64), ctypes.POINTER(i64)
    ]
    lib.ti2v_bgemm_plan.restype = ctypes.c_int
    lib.ti2v_bgemm_pack_weight.argtypes = [ctypes.c_void_p, ctypes.c_void_p, i64, i64]
    lib.ti2v_bgemm_pack_weight.restype = ctypes.c_int
    lib.ti2v_bgemm.argtypes = [ctypes.c_void_p] * 5 + [i64, i64, i64]
    lib.ti2v_bgemm.restype = ctypes.c_int
    lib.ti2v_flash_threads.argtypes = [i64]
    lib.ti2v_flash_threads.restype = ctypes.c_int
    lib.ti2v_flash_attn.argtypes = [ctypes.c_void_p] * 4 + [i64] * 5 + [ctypes.c_float]
    lib.ti2v_flash_attn.restype = ctypes.c_int
    print(
        f"ATTN_GEMM kutacc_bgemm threads {int(lib.ti2v_bgemm_threads())} "
        f"flash_threads_24 {int(lib.ti2v_flash_threads(24))} lib {lib_path}",
        flush=True,
    )
    return lib


def _workspace(k, n, blocks_k, rows):
    key = (k, n, blocks_k)
    work = _BGEMM_WORKSPACES.get(key)
    if work is None or work["rows"] < rows:
        work = {
            "rows": rows,
            "packed_x": torch.empty(rows, k, dtype=torch.bfloat16),
            "tmpc": torch.empty(blocks_k * rows * n + 1024, dtype=torch.bfloat16),
            "out": torch.empty(rows, n, dtype=torch.bfloat16),
        }
        _BGEMM_WORKSPACES[key] = work
    return work


class _KutaccLinear:
    def __init__(self, lib, weight):
        self.lib = lib
        self.weight = weight.detach().to(dtype=torch.bfloat16).contiguous()
        self.n, self.k = int(self.weight.shape[0]), int(self.weight.shape[1])
        tile_n, tile_k, blocks_k = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        rc = lib.ti2v_bgemm_plan(
            self.n, self.k, ctypes.byref(tile_n), ctypes.byref(tile_k), ctypes.byref(blocks_k)
        )
        if rc != 0:
            raise RuntimeError(f"no bgemm plan for N={self.n} K={self.k}")
        self.tile_n = int(tile_n.value)
        self.tile_k = int(tile_k.value)
        self.blocks_k = int(blocks_k.value)
        self.packed_w = torch.empty(self.n, self.k, dtype=torch.bfloat16)
        rc = lib.ti2v_bgemm_pack_weight(
            ctypes.c_void_p(self.weight.data_ptr()),
            ctypes.c_void_p(self.packed_w.data_ptr()),
            self.n,
            self.k,
        )
        if rc != 0:
            raise RuntimeError(f"bgemm_pack failed for N={self.n} K={self.k}")

    def __call__(self, act, bias):
        in_dtype = act.dtype
        act = act.to(dtype=torch.bfloat16)
        if int(act.shape[-1]) != self.k:
            raise RuntimeError(f"K {int(act.shape[-1])} != packed {self.k}")
        rows = int(act.numel() // self.k)
        flat = act.reshape(rows, self.k).contiguous()
        work = _workspace(self.k, self.n, self.blocks_k, rows)
        rc = self.lib.ti2v_bgemm(
            ctypes.c_void_p(flat.data_ptr()),
            ctypes.c_void_p(self.packed_w.data_ptr()),
            ctypes.c_void_p(work["out"].data_ptr()),
            ctypes.c_void_p(work["packed_x"].data_ptr()),
            ctypes.c_void_p(work["tmpc"].data_ptr()),
            rows,
            self.n,
            self.k,
        )
        if rc != 0:
            raise RuntimeError("bgemm failed")
        out = work["out"][:rows].view(*act.shape[:-1], self.n).clone()
        if bias is not None:
            out = out + bias.detach().to(dtype=torch.bfloat16)
        return out.to(dtype=in_dtype)


def _check_lib(lib):
    torch.manual_seed(0)
    weight = torch.randn(3072, 3072, dtype=torch.bfloat16) * 0.02
    act = torch.randn(64, 3072, dtype=torch.bfloat16) * 0.02
    bias = torch.randn(3072, dtype=torch.bfloat16) * 0.02
    got = _KutaccLinear(lib, weight)(act, bias)
    ref = torch.nn.functional.linear(act, weight, bias)
    err = float((got.float() - ref.float()).abs().max())
    print(f"KUTACC_CHECK M=64 N=3072 K=3072 max_abs={err:.6f}", flush=True)
    if not np.isfinite(err) or err > 0.05:
        raise RuntimeError(f"bgemm mismatch max_abs={err}")
    scale = 128 ** -0.5
    for heads in (6, 24):
        q = torch.randn(1, 64, heads, 128, dtype=torch.bfloat16) * 0.02
        k = torch.randn(1, 64, heads, 128, dtype=torch.bfloat16) * 0.02
        v = torch.randn(1, 64, heads, 128, dtype=torch.bfloat16) * 0.02
        out = _flash_call(lib, q, k, v, scale)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        ).transpose(1, 2)
        err = float((out.float() - ref.float()).abs().max())
        print(
            f"FLASH_CHECK q=64 k=64 heads={heads} threads={int(lib.ti2v_flash_threads(heads))} "
            f"max_abs={err:.6f}",
            flush=True,
        )
        if not np.isfinite(err) or err > 0.05:
            raise RuntimeError(f"flash mismatch heads={heads} max_abs={err}")


def _flash_call(lib, query, key, value, scale):
    query = query.to(dtype=torch.bfloat16).contiguous()
    key = key.to(dtype=torch.bfloat16).contiguous()
    value = value.to(dtype=torch.bfloat16).contiguous()
    out = torch.empty_like(query)
    batch, q_len, heads, dim = (int(v) for v in query.shape)
    rc = lib.ti2v_flash_attn(
        ctypes.c_void_p(query.data_ptr()),
        ctypes.c_void_p(key.data_ptr()),
        ctypes.c_void_p(value.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        batch,
        q_len,
        int(key.shape[1]),
        heads,
        dim,
        ctypes.c_float(scale),
    )
    if rc != 0:
        raise RuntimeError(f"flash attn failed rc={rc}")
    return out


def _prefix_len(length, lens):
    if lens is None:
        return length
    if torch.is_tensor(lens):
        flat = lens.detach().reshape(-1)
        if flat.numel() == 0:
            return length
        if int(flat.min()) != int(flat.max()):
            return None
        n = int(flat[0].item())
    else:
        n = int(lens)
    if n <= 0 or n > length:
        return None
    return n


def _install_flash(lib):
    import wan.modules.attention as attention

    original = attention.flash_attention

    def flash_attention(
        q,
        k,
        v,
        q_lens=None,
        k_lens=None,
        dropout_p=0.0,
        softmax_scale=None,
        q_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
        dtype=torch.bfloat16,
        version=None,
    ):
        global _FALLBACKS
        reason = None
        if causal or tuple(window_size) != (-1, -1) or dropout_p:
            reason = "mask"
        elif q.shape[-1] != 128 or k.shape[-1] != 128 or q.shape[2] != k.shape[2]:
            reason = f"shape q={tuple(q.shape)} k={tuple(k.shape)}"
        q_keep = _prefix_len(q.shape[1], q_lens) if reason is None else None
        k_keep = _prefix_len(k.shape[1], k_lens) if reason is None else None
        if reason is None and (q_keep is None or k_keep is None):
            reason = "varlen"
        if reason is not None:
            _FALLBACKS += 1
            if _FALLBACKS <= 5:
                print(f"FLASH_FALLBACK {reason}", flush=True)
            t0 = time.perf_counter()
            out = original(
                q, k, v, q_lens=q_lens, k_lens=k_lens, dropout_p=dropout_p,
                softmax_scale=softmax_scale, q_scale=q_scale, causal=causal,
                window_size=window_size, deterministic=deterministic, dtype=dtype,
                version=version,
            )
            _add(_OPS, "attention.sdpa", time.perf_counter() - t0)
            return out
        t0 = time.perf_counter()
        out_dtype = q.dtype
        full_q = q.shape[1]
        if q_scale is not None:
            q = q * q_scale
        q_run = q if q_keep == q.shape[1] else q[:, :q_keep]
        k_run = k if k_keep == k.shape[1] else k[:, :k_keep]
        v_run = v if k_keep == v.shape[1] else v[:, :k_keep]
        scale = float(softmax_scale) if softmax_scale is not None else float(q.shape[-1]) ** -0.5
        out = _flash_call(lib, q_run, k_run, v_run, scale)
        if out.shape[1] < full_q:
            pad = out.new_zeros(out.shape[0], full_q - out.shape[1], out.shape[2], out.shape[3])
            out = torch.cat([out, pad], dim=1)
        _add(_OPS, "attention.flash", time.perf_counter() - t0)
        return out.to(dtype=out_dtype)

    attention.flash_attention = flash_attention


def _bind_linears(model, lib, predicate, expected, label):
    bound = 0
    first = None
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or not predicate(name):
            continue
        runner = _KutaccLinear(lib, module.weight)

        def forward(x, runner=runner, module=module):
            return runner(x, module.bias)

        module.forward = forward
        bound += 1
        if first is None:
            first = (name, runner)
    if first is not None:
        name, runner = first
        print(
            f"KUTACC_BIND {label} {name} N={runner.n} K={runner.k} "
            f"tile_n={runner.tile_n} tile_k={runner.tile_k} blocks_k={runner.blocks_k}",
            flush=True,
        )
    print(f"KUTACC_{label} {bound}", flush=True)
    if bound != expected:
        names = [
            name for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        ]
        print("LINEAR_NAMES " + ",".join(names), flush=True)
        raise RuntimeError(f"expected {expected} {label} linears, bound {bound}")


def _bind_attention(model, lib):
    def is_attn(name):
        leaf = name.rsplit(".", 1)[-1]
        return leaf in ("q", "k", "v", "o") and (
            "self_attn" in name or "cross_attn" in name)

    def is_ffn(name):
        return name.endswith(".ffn.0") or name.endswith(".ffn.2")

    _bind_linears(model, lib, is_attn, 240, "ATTN_LINEAR")
    _bind_linears(model, lib, is_ffn, 60, "FFN_LINEAR")


def _op_name(qualname, module):
    if isinstance(module, torch.nn.Linear):
        leaf = qualname.rsplit(".", 1)[-1]
        if "self_attn" in qualname and leaf in ("q", "k", "v", "o"):
            return f"linear.self_{leaf}"
        if "cross_attn" in qualname and leaf in ("q", "k", "v", "o"):
            return f"linear.cross_{leaf}"
        if qualname.endswith(".ffn.0"):
            return "linear.ffn_up"
        if qualname.endswith(".ffn.2"):
            return "linear.ffn_down"
        if "text_embedding" in qualname:
            return "linear.text"
        if "time_embedding" in qualname or "time_projection" in qualname:
            return "linear.time"
        if qualname.endswith(".head") or ".head." in qualname:
            return "linear.head"
        return "linear.other"
    cls = type(module).__name__
    if "RMSNorm" in cls:
        return "norm.rms"
    if isinstance(module, torch.nn.LayerNorm):
        return "norm.layer"
    if isinstance(module, torch.nn.GELU):
        return "gelu"
    if isinstance(module, torch.nn.SiLU):
        return "silu"
    return None


def _hook_ops(model):
    for name, module in model.named_modules():
        if any(True for _ in module.children()):
            continue
        label = _op_name(name, module)
        if label is None:
            continue

        def pre(mod, inputs, label=label):
            mod._ti2v_t0 = time.perf_counter()

        def post(mod, inputs, output, label=label):
            _add(_OPS, label, time.perf_counter() - mod._ti2v_t0)

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)


def _time_call(obj, name, label):
    orig = getattr(obj, name)

    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            _add(_STAGES, label, dt)
            print(f"STAGE {label} rank={_rank()} {dt:.3f}", flush=True)

    setattr(obj, name, wrapped)


def _hook_dit(model):
    def pre(module, inputs):
        module._ti2v_t0 = time.perf_counter()

    def post(module, inputs, output):
        dt = time.perf_counter() - module._ti2v_t0
        _add(_STAGES, "dit_forward", dt)
        print(f"STAGE dit_forward rank={_rank()} {dt:.3f}", flush=True)

    model.register_forward_pre_hook(pre)
    model.register_forward_hook(post)


def _install_pipeline(lib):
    import wan.distributed.sequence_parallel as sequence_parallel
    import wan.distributed.ulysses as ulysses
    import wan.modules.attention as attention
    import wan.modules.model as wan_model
    import wan.textimage2video as ti2v

    # These modules bind flash_attention at import. Point both at the wrapper.
    wan_model.flash_attention = attention.flash_attention
    ulysses.flash_attention = attention.flash_attention

    orig_a2a = ulysses.all_to_all

    def all_to_all(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_a2a(*args, **kwargs)
        finally:
            _add(_OPS, "comm.all_to_all", time.perf_counter() - t0)

    ulysses.all_to_all = all_to_all
    orig_gather = sequence_parallel.gather_forward

    def gather_forward(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_gather(*args, **kwargs)
        finally:
            _add(_OPS, "comm.gather", time.perf_counter() - t0)

    sequence_parallel.gather_forward = gather_forward
    orig_init = ti2v.WanTI2V.__init__

    def init(self, *args, **kwargs):
        t0 = time.perf_counter()
        orig_init(self, *args, **kwargs)
        _bind_attention(self.model, lib)
        _hook_ops(self.model)
        _hook_dit(self.model)
        _time_call(self, "_prompt_contexts", "text_encode")
        _time_call(self.vae, "encode", "vae_encode")
        _time_call(self.vae, "decode", "vae_decode")
        _time_call(self, "generate", "generate")
        dt = time.perf_counter() - t0
        _add(_STAGES, "pipeline_init", dt)
        print(f"STAGE pipeline_init rank={_rank()} {dt:.3f}", flush=True)

    ti2v.WanTI2V.__init__ = init

    import wan.utils.utils as wan_utils

    orig_save = wan_utils.save_video

    def save_video(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_save(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            _add(_STAGES, "save_video", dt)
            print(f"STAGE save_video rank={_rank()} {dt:.3f}", flush=True)

    wan_utils.save_video = save_video


def _dump():
    rank = _rank()
    lines = [
        f"RANK {rank} WORLD {os.environ.get('WORLD_SIZE', '1')} "
        f"THREADS {os.environ.get('OMP_NUM_THREADS', '')}",
        f"FLASH_FALLBACKS {_FALLBACKS}",
    ]
    for name, (count, total) in sorted(_STAGES.items(), key=lambda item: -item[1][1]):
        lines.append(
            f"STAGE_SUM {name} count={count} total={total:.3f} mean={total / count:.3f}"
        )
    accounted = 0.0
    for name, (count, total) in sorted(_OPS.items(), key=lambda item: -item[1][1]):
        accounted += total
        lines.append(
            f"OP {name} count={count} total={total:.3f} mean={total / count:.6f}"
        )
    dit = _STAGES.get("dit_forward", [0, 0.0])[1]
    generate = _STAGES.get("generate", [0, 0.0])[1]
    save = _STAGES.get("save_video", [0, 0.0])[1]
    init = _STAGES.get("pipeline_init", [0, 0.0])[1]
    wall = time.perf_counter() - _WALL0
    lines.append(f"OPS_ACCOUNTED_S {accounted:.3f}")
    lines.append(f"DIT_UNACCOUNTED_S {dit - accounted:.3f}")
    lines.append(f"PIPELINE_INIT_S {init:.3f}")
    lines.append(f"GENERATE_S {generate:.3f}")
    lines.append(f"SAVE_VIDEO_S {save:.3f}")
    lines.append(f"PROMPT_TO_MP4_S {generate + save:.3f}")
    lines.append(f"PYTHON_WALL_S {wall:.3f}")
    text = "\n".join(lines)
    print(text, flush=True)
    if rank == 0:
        path = os.environ.get(
            "TI2V_E2E_SUMMARY",
            "/home/share/sibowen/zhenghao/Wan2.2/outputs/ulysses_kutacc_f5_s1_summary.txt",
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(f"SUMMARY {path}", flush=True)


def main():
    print(
        f"E2E_BEGIN rank={_rank()} world={os.environ.get('WORLD_SIZE', '1')} "
        f"omp={os.environ.get('OMP_NUM_THREADS', '')} "
        f"bgemm_threads={os.environ.get('TI2V_BGEMM_THREADS', '')} "
        f"flash_threads={os.environ.get('TI2V_FLASH_THREADS', '')}",
        flush=True,
    )
    lib = _load_lib()
    _check_lib(lib)
    _install_flash(lib)
    _install_pipeline(lib)
    sys.argv[0] = "/home/share/sibowen/zhenghao/Wan2.2/generate.py"
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        _dump()


if __name__ == "__main__":
    main()
