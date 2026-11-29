"""Time one real-weight DiT forward and one VAE decode. Does not build T5."""
import gc
import os
import sys
import time

sys.path.insert(0, "/home/share/sibowen/zhenghao/Wan2.2")

import torch
from wan.modules.model import WanModel
from wan.modules.vae2_2 import Wan2_2_VAE

CKPT = "/home/share/sibowen/zhenghao/Wan2.2-TI2V-5B"
# 5 frames at 1280x704: latent [48, 2, 44, 80], 1760 tokens.
LATENT_SHAPE = (48, 2, 44, 80)
SEQ_LEN = 1760
TEXT_DIM = 4096
TEXT_TOKENS = 32


def stamp(label, started):
    elapsed = time.perf_counter() - started
    print(f"{label} {elapsed:.1f}", flush=True)
    return elapsed


def main():
    print(f"torch {torch.__version__} cuda {torch.cuda.is_available()} "
          f"threads {torch.get_num_threads()}", flush=True)
    torch.manual_seed(42)

    started = time.perf_counter()
    model = WanModel.from_pretrained(CKPT)
    model.eval().requires_grad_(False)
    model.to(dtype=torch.bfloat16)
    stamp("DIT_LOAD_S", started)
    print(f"DIT in_dim {model.in_dim} dim {model.dim} layers {model.num_layers} "
          f"heads {model.num_heads} text_dim {model.text_dim}", flush=True)

    latent = torch.randn(*LATENT_SHAPE)
    context = torch.randn(TEXT_TOKENS, model.text_dim, dtype=torch.bfloat16)
    timestep = torch.full((1, SEQ_LEN), 500.0)

    def forward_once():
        with torch.amp.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
            return model([latent], t=timestep, context=[context], seq_len=SEQ_LEN)[0]

    started = time.perf_counter()
    out = forward_once()
    stamp("DIT_FORWARD_1_S", started)
    print(f"DIT_OUT {tuple(out.shape)} {out.dtype} mean {float(out.float().mean()):.4f}",
          flush=True)

    started = time.perf_counter()
    out = forward_once()
    stamp("DIT_FORWARD_2_S", started)

    del model, out
    gc.collect()

    started = time.perf_counter()
    vae = Wan2_2_VAE(
        vae_pth=os.path.join(CKPT, "Wan2.2_VAE.pth"),
        device="cpu",
    )
    stamp("VAE_LOAD_S", started)

    z = torch.randn(*LATENT_SHAPE)
    started = time.perf_counter()
    video = vae.decode([z])[0]
    stamp("VAE_DECODE_1_S", started)
    print(f"VAE_OUT {tuple(video.shape)} {video.dtype} "
          f"min {float(video.min()):.3f} max {float(video.max()):.3f}", flush=True)

    started = time.perf_counter()
    video = vae.decode([z])[0]
    stamp("VAE_DECODE_2_S", started)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
