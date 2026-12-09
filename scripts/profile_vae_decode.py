"""Time Wan2.2 TI2V-5B VAE decode, then compare the conv2d fold.

VAE_BENCH_MODE=all (one process) prints a per-layer breakdown of the
current conv3d path and the max absolute error of the folded path.
VAE_BENCH_MODE=hsplit (one process per rank) decodes a height stripe and
compares the gathered video with the reference written by mode=all.
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.distributed as dist

from wan.modules.vae2_2 import CausalConv3d, Wan2_2_VAE


CKPT = os.environ.get(
    "WAN_CKPT", "/home/share/sibowen/zhenghao/Wan2.2-TI2V-5B")
LATENT_PATH = os.environ.get(
    "WAN_LATENT",
    "/home/share/sibowen/zhenghao/Wan2.2/outputs/"
    "ti2v5b_cpu_f5_s1_ulysses4_kutacc_die_latent.pt")
REF_DIR = os.environ.get(
    "WAN_VAE_REF_DIR",
    "/home/share/sibowen/zhenghao/Wan2.2/outputs")


def _rank():
    return int(os.environ.get("RANK", "0"))


def _world():
    return int(os.environ.get("WORLD_SIZE", "1"))


def _init_dist():
    if _world() > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo")


def _check_fold_matches_conv3d():
    torch.manual_seed(0)
    previous = os.environ.get("WAN_VAE_FOLD")
    os.environ["WAN_VAE_FOLD"] = "0"
    cases = [
        (CausalConv3d(4, 5, 3, padding=1), (1, 4, 2, 6, 7), None),
        (CausalConv3d(4, 8, (3, 1, 1), padding=(1, 0, 0)), (1, 4, 2, 5, 6),
         (1, 4, 1, 5, 6)),
    ]
    worst = 0.0
    try:
        for layer, shape, cache_shape in cases:
            x = torch.randn(*shape)
            cache = None if cache_shape is None else torch.randn(*cache_shape)
            os.environ["WAN_VAE_FOLD"] = "0"
            reference = layer(x, cache)
            os.environ["WAN_VAE_FOLD"] = "1"
            folded = layer(x, cache)
            worst = max(worst, (reference - folded).abs().max().item())
    finally:
        if previous is None:
            os.environ.pop("WAN_VAE_FOLD", None)
        else:
            os.environ["WAN_VAE_FOLD"] = previous
    print(f"VAE_FOLD_KERNEL max_abs={worst:.8e}", flush=True)
    if worst > 1e-3:
        raise SystemExit("conv2d fold does not match conv3d on the kernel check")


def _load_latent():
    if os.path.isfile(LATENT_PATH):
        latent = torch.load(LATENT_PATH, map_location="cpu")
        print(
            f"VAE_LATENT path={LATENT_PATH} shape={tuple(latent.shape)}",
            flush=True)
        return [latent.float()]
    generator = torch.Generator().manual_seed(42)
    latent = torch.randn(48, 2, 44, 80, generator=generator)
    print(
        f"VAE_LATENT synthetic shape={tuple(latent.shape)}",
        flush=True)
    return [latent]


def _load_vae():
    started = time.perf_counter()
    vae = Wan2_2_VAE(
        vae_pth=os.path.join(CKPT, "Wan2.2_VAE.pth"),
        device="cpu")
    print(f"VAE_LOAD_S {time.perf_counter() - started:.3f}", flush=True)
    return vae


def _decode(vae, latent):
    started = time.perf_counter()
    with torch.no_grad():
        video = vae.decode(latent)
    elapsed = time.perf_counter() - started
    return video[0], elapsed


def _attach_profiler(vae):
    rows = []

    def pre(_module, _inputs):
        _module._vae_t0 = time.perf_counter()

    def post(kind):
        def hook(module, inputs, output):
            elapsed = time.perf_counter() - module._vae_t0
            tensor = inputs[0] if inputs else None
            out = output if torch.is_tensor(output) else None
            weight = getattr(module, "weight", None)
            touched = 0
            for item in (tensor, out, weight):
                if torch.is_tensor(item):
                    touched += item.numel() * item.element_size()
            shape = tuple(tensor.shape) if torch.is_tensor(tensor) else ()
            kernel = tuple(getattr(module, "kernel_size", ()) or ())
            rows.append((kind, elapsed, touched, shape, kernel))
        return hook

    handles = []
    for module in vae.model.modules():
        if isinstance(module, CausalConv3d):
            kind = "conv3d"
        elif isinstance(module, torch.nn.Conv2d):
            kind = "conv2d"
        elif module.__class__.__name__ == "AttentionBlock":
            kind = "attn"
        elif module.__class__.__name__ == "Upsample":
            kind = "upsample"
        else:
            continue
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post(kind)))
    return rows, handles


def _report_profile(rows, wall):
    totals = {}
    calls = {}
    by_shape = {}
    for kind, elapsed, touched, shape, kernel in rows:
        totals[kind] = totals.get(kind, 0.0) + elapsed
        calls[kind] = calls.get(kind, 0) + 1
        key = (kind, shape, kernel)
        bucket = by_shape.setdefault(key, [0, 0.0, 0])
        bucket[0] += 1
        bucket[1] += elapsed
        bucket[2] += touched
    touched = sum(item[2] for item in rows if item[0] in ("conv3d", "conv2d"))
    conv_time = totals.get("conv3d", 0.0) + totals.get("conv2d", 0.0)
    print(
        f"VAE_PROFILE_WALL_S {wall:.3f} conv_touch_GiB {touched / 2**30:.3f} "
        f"conv_GBps {touched / conv_time / 1e9 if conv_time else 0:.2f}",
        flush=True)
    for kind in ("conv3d", "conv2d", "attn", "upsample"):
        print(
            f"VAE_PROFILE kind={kind} calls={calls.get(kind, 0)} "
            f"seconds={totals.get(kind, 0.0):.3f}",
            flush=True)
    ranked = sorted(by_shape.items(), key=lambda item: item[1][1], reverse=True)
    for (kind, shape, kernel), (count, elapsed, nbytes) in ranked[:12]:
        print(
            f"VAE_PROFILE_TOP kind={kind} calls={count} seconds={elapsed:.3f} "
            f"shape={shape} kernel={kernel} GiB={nbytes / 2**30:.3f}",
            flush=True)


def _save_ref(name, video):
    path = os.path.join(REF_DIR, name)
    torch.save(video, path)
    print(f"VAE_REF {path} shape={tuple(video.shape)}", flush=True)


def _run_all(vae, latent):
    _check_fold_matches_conv3d()
    os.environ["WAN_VAE_FOLD"] = "0"
    os.environ["WAN_VAE_CHANNELS_LAST"] = "0"
    reference, cold = _decode(vae, latent)
    print(
        f"VAE_BASELINE_S {cold:.3f} shape={tuple(reference.shape)}",
        flush=True)
    _save_ref("vae_ref_baseline.pt", reference)

    rows, handles = _attach_profiler(vae)
    _, hooked = _decode(vae, latent)
    for handle in handles:
        handle.remove()
    _report_profile(rows, hooked)

    os.environ["WAN_VAE_FOLD"] = "1"
    folded, fold_s = _decode(vae, latent)
    delta = (reference - folded).abs().max().item()
    print(
        f"VAE_FOLD_S {fold_s:.3f} max_abs={delta:.8e} "
        f"speedup_vs_cold={cold / fold_s if fold_s else 0:.3f} "
        f"speedup_vs_warm={hooked / fold_s if fold_s else 0:.3f}",
        flush=True)
    _save_ref("vae_ref_fold.pt", folded)

    os.environ["WAN_VAE_CHANNELS_LAST"] = "1"
    last, last_s = _decode(vae, latent)
    last_delta = (reference - last).abs().max().item()
    print(
        f"VAE_FOLD_LAST_S {last_s:.3f} max_abs={last_delta:.8e} "
        f"speedup_vs_warm={hooked / last_s if last_s else 0:.3f}",
        flush=True)
    os.environ["WAN_VAE_CHANNELS_LAST"] = "0"
    os.environ["WAN_VAE_FOLD"] = "0"


def _run_hsplit(vae, latent):
    _init_dist()
    fold = os.environ.get("WAN_VAE_FOLD", "0") == "1"
    ref_name = "vae_ref_fold.pt" if fold else "vae_ref_baseline.pt"
    ref_path = os.path.join(REF_DIR, ref_name)
    if not os.path.isfile(ref_path):
        raise SystemExit(f"missing reference {ref_path}")
    if dist.is_initialized():
        dist.barrier()
    video, elapsed = _decode(vae, latent)
    if dist.is_initialized():
        packed = torch.tensor([elapsed], dtype=torch.float64)
        gathered = [torch.empty_like(packed) for _ in range(_world())]
        dist.all_gather(gathered, packed)
        if _rank() == 0:
            reference = torch.load(ref_path, map_location="cpu")
            delta = (reference - video).abs().max().item()
            worst = max(float(item) for item in gathered)
            print(
                f"VAE_HSPLIT_S {worst:.3f} rank0_s={elapsed:.3f} "
                f"max_abs={delta:.8e} ref={ref_name} "
                f"fold={int(fold)} shape={tuple(video.shape)}",
                flush=True)
        dist.barrier()
    else:
        print(f"VAE_HSPLIT_S {elapsed:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        default=os.environ.get("VAE_BENCH_MODE", "all"))
    args, _unknown = parser.parse_known_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", "32"))
    torch.set_num_threads(threads)
    print(
        f"VAE_BENCH mode={args.mode} rank={_rank()}/{_world()} "
        f"threads={threads} host={os.uname().nodename}",
        flush=True)
    if args.mode != "hsplit" and _rank() != 0:
        return
    vae = _load_vae()
    latent = _load_latent()
    if args.mode == "hsplit":
        _run_hsplit(vae, latent)
    else:
        _run_all(vae, latent)
    print("VAE_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
