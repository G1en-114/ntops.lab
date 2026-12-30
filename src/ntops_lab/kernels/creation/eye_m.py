import torch

from .eye import run as _eye


def run(*inputs, n=512, m=None, device="cuda", dtype=torch.float32):
    return _eye(*inputs, n=n, m=m, device=device, dtype=dtype)
