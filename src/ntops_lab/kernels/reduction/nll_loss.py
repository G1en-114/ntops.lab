"""Read only the target class of each row."""

import ninetoothed
import torch
from ninetoothed import Tensor, block_size

ROWS = block_size()


def arrangement(x, target, out):
    return x, target.tile((ROWS,)), out.tile((ROWS,))


def application(x, target, out):
    out = 0.0 - x.source[out.offsets(0), target]


kernel = ninetoothed.make(
    arrangement,
    application,
    (Tensor(2), Tensor(1), Tensor(1)),
    kernel_name="ntops_lab_nll_loss",
)


def run(*inputs):
    x, target = inputs
    if x.ndim != 2 or target.shape != (x.shape[0],):
        raise ValueError("Expected one target per row.")
    out = torch.empty(target.shape, device=x.device, dtype=x.dtype)
    if out.numel():
        kernel(x, target, out)
    return out
