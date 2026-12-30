"""Compute condensed Euclidean distances without a dense pair matrix."""

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor


def arrangement(x, out):
    # Only the column coordinates are used. Read the two rows by source index.
    cols = x[:1, :].expand((out.shape[0], -1)).tile((1, -1))
    return cols, out.tile((1,))


def application(x, out):
    # Count backwards through rows of lengths 1, 2, ... in the packed triangle.
    rev = (out.source.shape[0] - 1 - out.offsets(0)).to(ntl.int64)
    q = ((ntl.sqrt((8 * rev + 1).to(ntl.float32)) - 1.0) * 0.5).to(ntl.int64)
    # Correct rounding near a triangular boundary using integer comparisons.
    q = ntl.where(q * (q + 1) // 2 > rev, q - 1, q)
    q = ntl.where((q + 1) * (q + 2) // 2 <= rev, q + 1, q)
    i = x.source.shape[0] - 2 - q
    j = x.source.shape[0] - 1 - (rev - q * (q + 1) // 2)
    col = x.offsets(1)
    diff = x.source[i[:, None], col[None, :]] - x.source[j[:, None], col[None, :]]
    out = ntl.sqrt(ntl.sum(diff * diff, axis=1))


kernel = ninetoothed.make(
    arrangement, application, (Tensor(2), Tensor(1)), kernel_name="ntops_lab_pdist"
)


def run(*inputs):
    (x,) = inputs
    rows, width = x.shape
    out = torch.empty((rows * (rows - 1) // 2,), device=x.device, dtype=x.dtype)
    if not width:
        return out.zero_()
    if out.numel():
        kernel(x, out)
    return out
