"""Check meta construction does not allocate the umT5 weights, then round-trip."""
import os
import time

import torch
from wan.modules.t5 import T5Encoder, _t5

ROOT = "/home/share/sibowen/zhenghao/Wan2.2"


def rss_mib():
    with open("/proc/self/status", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return -1


def main():
    started = time.perf_counter()
    with torch.device("meta"):
        model = T5Encoder(
            256384, 4096, 4096, 10240, 64, 24, 32, shared_pos=False, dropout=0.1)
    elapsed = time.perf_counter() - started
    param = next(model.parameters())
    numel = sum(p.numel() for p in model.parameters())
    print(f"META_BUILD_S {elapsed:.2f} rss_mib {rss_mib():.1f} "
          f"device {param.device} numel {numel}", flush=True)

    tiny = _t5(
        "tiny",
        encoder_only=True,
        vocab_size=32,
        dim=16,
        dim_attn=16,
        dim_ffn=32,
        num_heads=4,
        encoder_layers=1,
        decoder_layers=1,
        num_buckets=8,
        shared_pos=False,
        dropout=0.0,
        dtype=torch.float32,
        device="cpu",
    )
    with torch.no_grad():
        tiny.token_embedding.weight.fill_(1.25)
    path = os.path.join(ROOT, "outputs", "t5_meta_roundtrip.pth")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(tiny.state_dict(), path)
    loaded = _t5(
        "tiny",
        encoder_only=True,
        vocab_size=32,
        dim=16,
        dim_attn=16,
        dim_ffn=32,
        num_heads=4,
        encoder_layers=1,
        decoder_layers=1,
        num_buckets=8,
        shared_pos=False,
        dropout=0.0,
        dtype=torch.bfloat16,
        device="cpu",
        checkpoint_path=path,
    )
    value = float(loaded.token_embedding.weight.float().flatten()[0])
    print(f"ROUNDTRIP dtype {loaded.token_embedding.weight.dtype} "
          f"device {loaded.token_embedding.weight.device} value {value:.4f}",
          flush=True)
    os.remove(path)
    if loaded.token_embedding.weight.dtype != torch.bfloat16 or abs(value - 1.25) > 1e-2:
        raise SystemExit(1)
    print("T5_META_OK", flush=True)


if __name__ == "__main__":
    main()
