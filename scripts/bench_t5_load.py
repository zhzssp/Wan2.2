"""Time umT5 checkpoint load without random initialization."""
import time

import torch
from wan.modules.t5 import T5EncoderModel

CKPT = "/home/share/sibowen/zhenghao/Wan2.2-TI2V-5B"


def rss_mib():
    with open("/proc/self/status", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return -1


def main():
    print(f"torch {torch.__version__} threads {torch.get_num_threads()} "
          f"rss_mib {rss_mib():.1f}", flush=True)
    started = time.perf_counter()
    encoder = T5EncoderModel(
        text_len=512,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        checkpoint_path=f"{CKPT}/models_t5_umt5-xxl-enc-bf16.pth",
        tokenizer_path=f"{CKPT}/google/umt5-xxl",
    )
    print(f"T5_LOAD_S {time.perf_counter() - started:.2f} rss_mib {rss_mib():.1f}",
          flush=True)
    weight = encoder.model.token_embedding.weight
    print(f"T5_WEIGHT dtype {weight.dtype} device {weight.device} "
          f"shape {tuple(weight.shape)}", flush=True)
    ids = torch.zeros(1, 8, dtype=torch.long)
    mask = torch.ones(1, 8, dtype=torch.long)
    started = time.perf_counter()
    with torch.no_grad():
        hidden = encoder.model(ids, mask)
    print(f"T5_FORWARD_S {time.perf_counter() - started:.2f} "
          f"shape {tuple(hidden.shape)}", flush=True)
    print("T5_LOAD_OK", flush=True)


if __name__ == "__main__":
    main()
