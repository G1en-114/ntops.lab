"""Read the requested vocabulary rows directly from the source tensor."""

import ninetoothed
import torch
from ninetoothed import Tensor, block_size

BLOCK = block_size()


def arrangement(index, weight, out):
    rows = index[:, None].expand((-1, out.shape[1]))
    return rows.flatten().tile((BLOCK,)), weight, out.flatten().tile((BLOCK,))


def application(index, weight, out):
    out = weight.source[index, out.offsets(1)]


kernel = ninetoothed.make(
    arrangement,
    application,
    (Tensor(1), Tensor(2), Tensor(2)),
    kernel_name="ntops_lab_embedding",
)


def run(
    *inputs,
    padding_idx=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    sparse=False,
):
    index, weight = inputs
    if padding_idx is not None or max_norm is not None or scale_grad_by_freq or sparse:
        raise ValueError("embedding currently supports the basic lookup path only")
    dim = weight.shape[1]
    rows = index if index.ndim == 1 else index.reshape(-1)
    out = torch.empty((rows.numel(), dim), device=weight.device, dtype=weight.dtype)
    if out.numel():
        kernel(rows, weight, out)
    return out if index.ndim == 1 else out.view(*index.shape, dim)
