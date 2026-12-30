"""Create rectangular identity matrices using a linear output grid."""

import functools

import ninetoothed
import torch
from ninetoothed import Tensor, block_size

from ntops_lab.device import resolve_default_device

BLOCK = block_size()


def _arrangement(out, cols):
    return out.tile((BLOCK,)), cols


def _application(out, cols):
    index = out.offsets(0)
    out = index // cols == index % cols


@functools.lru_cache(maxsize=64)
def _kernel(cols):
    return ninetoothed.make(
        _arrangement,
        _application,
        (Tensor(1), Tensor(0, constexpr=True, value=cols, name="cols")),
        kernel_name=f"ntops_lab_eye_{cols}",
    )


def run(*inputs, n=512, m=None, device="cuda", dtype=torch.float32):
    rows = int(n)
    cols = rows if m is None else int(m)
    if device == "cuda" and not torch.cuda.is_available():
        device = resolve_default_device(device)
    out = torch.empty((rows, cols), device=device, dtype=dtype)
    if out.numel():
        _kernel(cols)(out.view(-1), cols)
    return out
