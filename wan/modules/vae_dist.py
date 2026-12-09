"""Optional VAE decode paths: fold conv3d into conv2d, or split height.

Both are off unless WAN_VAE_FOLD or WAN_VAE_HSPLIT is 1. The height split
uses the process group already created for Ulysses. Each rank keeps a
contiguous stripe of rows. A kernel whose height is 3 exchanges one row
with its neighbors; the first rank's top row and the last rank's bottom
row stay zero, which is the same padding the single-process conv applies
at the image border.
"""

import contextvars
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

_decode_split = contextvars.ContextVar("vae_hsplit_decode", default=False)


def fold_enabled():
    return os.environ.get("WAN_VAE_FOLD", "0") == "1"


def channels_last_enabled():
    return os.environ.get("WAN_VAE_CHANNELS_LAST", "0") == "1"


def hsplit_enabled():
    if not _decode_split.get():
        return False
    if os.environ.get("WAN_VAE_HSPLIT", "0") != "1":
        return False
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def enter_decode_split():
    return _decode_split.set(True)


def leave_decode_split(token):
    _decode_split.reset(token)


def _as_tuple(value, length):
    if isinstance(value, (tuple, list)):
        if len(value) == 1 and length > 1:
            return tuple(value[0] for _ in range(length))
        return tuple(value)
    return tuple(value for _ in range(length))


def halo_exchange(x, halo):
    """Attach ``halo`` rows above and below ``x`` along height (dim -2)."""
    if halo <= 0 or not hsplit_enabled():
        return x
    rank = dist.get_rank()
    world = dist.get_world_size()
    top = x[..., :halo, :].contiguous()
    bottom = x[..., -halo:, :].contiguous()
    tops = [torch.empty_like(top) for _ in range(world)]
    bottoms = [torch.empty_like(bottom) for _ in range(world)]
    dist.all_gather(tops, top)
    dist.all_gather(bottoms, bottom)
    recv_top = torch.zeros_like(top) if rank == 0 else bottoms[rank - 1]
    recv_bottom = (
        torch.zeros_like(bottom) if rank == world - 1 else tops[rank + 1])
    return torch.cat((recv_top, x, recv_bottom), dim=-2)


def conv3d_as_conv2d(module, x):
    """Match ``Conv3d`` with padding already applied, stride and dilation 1 in time.

    Returns None when this module is not the plain case the fold covers.
    """
    if module.groups != 1:
        return None
    kernel = _as_tuple(module.kernel_size, 3)
    stride = _as_tuple(module.stride, 3)
    dilation = _as_tuple(module.dilation, 3)
    if dilation != (1, 1, 1) or stride[0] != 1:
        return None
    k_t, k_h, k_w = kernel
    n, channels, time, _, _ = x.shape
    if channels != module.in_channels:
        return None
    time_out = time - k_t + 1
    if time_out < 1:
        return None

    weight = module.weight
    key = (weight.data_ptr(), channels_last_enabled(), str(x.dtype))
    cached = getattr(module, "_folded_weight", None)
    if getattr(module, "_folded_key", None) != key or cached is None:
        folded = (
            weight.permute(0, 2, 1, 3, 4).contiguous().view(
                weight.shape[0], channels * k_t, k_h, k_w))
        module._folded_weight = folded
        module._folded_key = key
        cached = folded
    weight_2d = cached.to(dtype=x.dtype)

    out_h = (x.shape[-2] - k_h) // stride[1] + 1
    out_w = (x.shape[-1] - k_w) // stride[2] + 1
    out = x.new_empty(n, weight.shape[0], time_out, out_h, out_w)
    use_last = channels_last_enabled()
    for index in range(time_out):
        taps = [
            x[:, :, index + offset]
            for offset in range(k_t)
        ]
        packed = taps[0] if k_t == 1 else torch.cat(taps, dim=1)
        if use_last:
            packed = packed.contiguous(memory_format=torch.channels_last)
        frame = F.conv2d(
            packed,
            weight_2d,
            module.bias,
            stride=(stride[1], stride[2]),
            padding=0,
        )
        out[:, :, index].copy_(frame)
    return out


_CONV2D_FORWARD = torch.nn.Conv2d.forward


def _conv2d_forward(self, x):
    kernel = _as_tuple(self.kernel_size, 2)
    stride = _as_tuple(self.stride, 2)
    padding = _as_tuple(self.padding, 2)
    dilation = _as_tuple(self.dilation, 2)
    if (not hsplit_enabled() or kernel[0] == 1 or stride[0] != 1
            or dilation != (1, 1) or self.groups != 1
            or padding[0] != kernel[0] // 2):
        return _CONV2D_FORWARD(self, x)
    halo = kernel[0] // 2
    x = F.pad(x, (padding[1], padding[1], 0, 0))
    x = halo_exchange(x, halo)
    return F.conv2d(
        x,
        self.weight,
        self.bias,
        stride=self.stride,
        padding=0,
        dilation=self.dilation,
        groups=self.groups,
    )


def install_conv2d_height_split():
    if torch.nn.Conv2d.forward is _conv2d_forward:
        return
    torch.nn.Conv2d.forward = _conv2d_forward
