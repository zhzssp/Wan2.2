# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import contextlib
import functools

import torch


def as_device(device):
    """Resolve a device on machines that may not have CUDA."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int):
        if torch.cuda.is_available():
            return torch.device(f"cuda:{device}")
        return torch.device("cpu")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fp32_autocast(device_type):
    # CPU autocast only accepts fp16/bf16. Disabling it keeps the explicit
    # float32 casts in the modulation path. CUDA still forces fp32.
    if device_type == "cpu":
        return torch.amp.autocast(device_type, enabled=False)
    return torch.amp.autocast(device_type, dtype=torch.float32)


def disable_autocast(fn):
    """Turn autocast off on the tensor device, and on CUDA when it exists."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        device_types = ["cpu"]
        for value in list(args) + list(kwargs.values()):
            if torch.is_tensor(value) and value.device.type not in device_types:
                device_types.append(value.device.type)
        if torch.cuda.is_available() and "cuda" not in device_types:
            device_types.append("cuda")
        with contextlib.ExitStack() as stack:
            for device_type in device_types:
                stack.enter_context(
                    torch.amp.autocast(device_type, enabled=False))
            return fn(*args, **kwargs)

    return wrapper
