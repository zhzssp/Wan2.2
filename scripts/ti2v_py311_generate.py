"""Run generate.py with numpy backing torch.linalg.solve.

This PyTorch build has USE_LAPACK=0. UniPC only solves tiny coefficient
systems, so numpy's own LAPACK is enough and the video tensors stay on torch.
"""
import runpy
import sys

sys.path.insert(0, "/home/share/sibowen/zhenghao/Wan2.2")

import numpy as np
import torch


def _solve(A, B, *, left=True):
    if left is False:
        raise RuntimeError("torch.linalg.solve left=False is not wrapped")
    a = A.detach().to(dtype=torch.float64).cpu().numpy()
    b = B.detach().to(dtype=torch.float64).cpu().numpy()
    x = np.linalg.solve(a, b)
    return torch.from_numpy(np.ascontiguousarray(x)).to(
        dtype=A.dtype, device=A.device)


torch.linalg.solve = _solve
sys.argv[0] = "/home/share/sibowen/zhenghao/Wan2.2/generate.py"
runpy.run_path(sys.argv[0], run_name="__main__")
