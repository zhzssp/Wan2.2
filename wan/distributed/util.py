# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import ctypes
import os

import torch
import torch.distributed as dist

_A2A = None
_A2A_FAILED = False


def init_distributed_group():
    """Initialize the sequence-parallel process group.

    CUDA jobs use NCCL. CPU jobs on one node use gloo. generate.py normally
    initializes the group first; this remains for callers that have not.
    """
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)


def get_rank():
    return dist.get_rank()


def get_world_size():
    return dist.get_world_size()


def _gloo_all_to_all(x, scatter_dim, gather_dim, group=None, **kwargs):
    inputs = [u.contiguous() for u in x.chunk(get_world_size(), dim=scatter_dim)]
    outputs = [torch.empty_like(u) for u in inputs]
    dist.all_to_all(outputs, inputs, group=group, **kwargs)
    return torch.cat(outputs, dim=gather_dim).contiguous()


def _die_alltoall_lib():
    global _A2A, _A2A_FAILED
    if _A2A is not None or _A2A_FAILED:
        return _A2A
    lib_path = os.environ.get(
        "TI2V_BGEMM_LIB",
        "/home/share/sibowen/zhenghao/kutacc/ti2v/libti2v_bgemm.so",
    )
    try:
        affinity = os.sched_getaffinity(0)
        lib = ctypes.CDLL(lib_path)
        os.sched_setaffinity(0, affinity)
        lib.ti2v_die_alltoall_init.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        lib.ti2v_die_alltoall_init.restype = ctypes.c_int
        lib.ti2v_die_alltoall2d.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        lib.ti2v_die_alltoall2d.restype = ctypes.c_int
        rank = int(os.environ.get("RANK", "0"))
        rc = lib.ti2v_die_alltoall_init(rank, 4, 32 * 1024 * 1024)
        if rc != 0:
            raise RuntimeError(f"ti2v_die_alltoall_init returned {rc}")
    except (AttributeError, OSError, RuntimeError) as exc:
        _A2A_FAILED = True
        if rank_is_zero():
            print(f"TI2V_A2A fallback gloo: {exc}", flush=True)
        return None
    _A2A = lib
    return lib


def rank_is_zero():
    return os.environ.get("RANK", "0") == "0"


def _die_all_to_all(x, scatter_dim, gather_dim):
    """Ulysses exchange on one DIE via the 4-rank shm_alltoall2D."""
    if x.dtype != torch.bfloat16 or x.dim() != 4 or x.shape[0] != 1:
        return None
    lib = _die_alltoall_lib()
    if lib is None:
        return None
    _, seq, heads, dim = (int(v) for v in x.shape)
    flat = x.reshape(seq, heads * dim).contiguous()
    if scatter_dim == 2 and gather_dim == 1:
        if (heads * dim) % 4 != 0 or heads % 4 != 0:
            return None
        out_seq = seq * 4
        out_heads = heads // 4
        recv = torch.empty(out_seq, out_heads * dim, dtype=x.dtype)
        direction = 0
    elif scatter_dim == 1 and gather_dim == 2:
        if seq % 4 != 0:
            return None
        out_seq = seq // 4
        out_heads = heads * 4
        recv = torch.empty(out_seq, out_heads * dim, dtype=x.dtype)
        direction = 1
    else:
        return None
    rc = lib.ti2v_die_alltoall2d(
        ctypes.c_void_p(flat.data_ptr()),
        ctypes.c_void_p(recv.data_ptr()),
        int(flat.shape[0]),
        int(flat.shape[1]),
        direction,
    )
    if rc != 0:
        raise RuntimeError(f"ti2v_die_alltoall2d returned {rc}")
    return recv.view(1, out_seq, out_heads, dim)


def all_to_all(x, scatter_dim, gather_dim, group=None, **kwargs):
    """
    `scatter` along one dimension and `gather` along another.
    """
    world_size = get_world_size()
    if world_size == 4 and group is None:
        exchanged = _die_all_to_all(x, scatter_dim, gather_dim)
        if exchanged is not None:
            return exchanged
    if world_size > 1:
        return _gloo_all_to_all(x, scatter_dim, gather_dim, group=group, **kwargs)
    return x


def all_gather(tensor):
    world_size = dist.get_world_size()
    if world_size == 1:
        return [tensor]
    tensor_list = [torch.empty_like(tensor) for _ in range(world_size)]
    torch.distributed.all_gather(tensor_list, tensor)
    return tensor_list


def gather_forward(input, dim):
    # skip if world_size == 1
    world_size = dist.get_world_size()
    if world_size == 1:
        return input

    # gather sequence
    output = all_gather(input)
    return torch.cat(output, dim=dim).contiguous()
