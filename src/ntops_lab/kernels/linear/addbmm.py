"""Contract the batch and inner axes of a sum of matrix products together."""

import ninetoothed
import torch
from ninetoothed import Tensor

from ._batched_matmul import accumulate
from .mm import BM, BN
from .mm import arrangement as arrange_mm


def arrangement(c, a, b, out):
    left = a.permute((1, 0, 2)).flatten(start_dim=1)
    right = b.flatten(end_dim=2)
    return c.tile((BM, BN)), *arrange_mm(left, right, out)


def application(c, a, b, out):
    acc = accumulate(a, b, out)
    out = c + acc


kernel = ninetoothed.make(
    arrangement,
    application,
    (Tensor(2), Tensor(3), Tensor(3), Tensor(2)),
    kernel_name="ntops_lab_addbmm",
)


def run(*inputs):
    c, a, b = inputs
    if (
        a.shape[0] != b.shape[0]
        or a.shape[2] != b.shape[1]
        or c.shape != (a.shape[1], b.shape[2])
    ):
        raise ValueError("Expected compatible matrix sizes for addbmm.")
    if not a.shape[0] or not a.shape[2]:
        return c.clone()
    out = torch.empty_like(c)
    if out.numel():
        kernel(c, a, b, out)
    return out
