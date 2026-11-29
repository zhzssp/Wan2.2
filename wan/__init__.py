# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from . import configs, distributed, modules
from .image2video import WanI2V
from .text2video import WanT2V
from .textimage2video import WanTI2V


def __getattr__(name):
    # S2V and Animate import decord at module scope. TI2V does not use them,
    # and the Kunpeng login node has no aarch64 decord wheel.
    if name == "WanS2V":
        from .speech2video import WanS2V
        return WanS2V
    if name == "WanAnimate":
        from .animate import WanAnimate
        return WanAnimate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")