"""Share the batch grid across matrix products and their fused epilogues."""

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor, block_size

BM = block_size(upper_bound=64)
BN = block_size(upper_bound=64)
BK = block_size(upper_bound=64)


def accumulate(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k], input_precision="ieee")
    return acc


def _output_tile(tensor):
    result = tensor.tile((1, BM, BN))
    result.dtype = result.dtype.squeeze(0)
    return result


def arrangement(a, b, out):
    """Keep the batch axis in the grid and remove it from individual dot tiles."""
    result = _output_tile(out)

    left = a.tile((1, BM, BK))
    left.dtype = left.dtype.squeeze(0)
    left = left.tile((1, 1, -1)).expand((-1, -1, result.shape[2]))
    left.dtype = left.dtype.squeeze((0, 1))

    right = b.tile((1, BK, BN))
    right.dtype = right.dtype.squeeze(0)
    right = right.tile((1, -1, 1)).expand((-1, result.shape[1], -1))
    right.dtype = right.dtype.squeeze((0, 2))
    return left, right, result


def _with_addend(c, a, b, out):
    return _output_tile(c), *arrangement(a, b, out)


def make_kernel(application, name, *, addend=False):
    return ninetoothed.make(
        _with_addend if addend else arrangement,
        application,
        tuple(Tensor(3) for _ in range(4 if addend else 3)),
        kernel_name=name,
    )


def launch(kernel, a, b, *, addend=None):
    if (
        a.ndim != 3
        or b.ndim != 3
        or a.shape[0] != b.shape[0]
        or a.shape[2] != b.shape[1]
    ):
        raise ValueError("Expected compatible batched matrices.")
    shape = (a.shape[0], a.shape[1], b.shape[2])
    if addend is not None and addend.shape != shape:
        raise ValueError("The addend must match the batched product shape.")
    out = torch.empty(shape, device=a.device, dtype=a.dtype)
    if out.numel():
        if addend is None:
            kernel(a, b, out)
        else:
            kernel(addend, a, b, out)
    return out
