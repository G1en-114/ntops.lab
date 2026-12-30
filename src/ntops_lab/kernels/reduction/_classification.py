"""Share a masked row layout between losses that use one target per sample."""

import functools

import ninetoothed
import torch
from ninetoothed import Tensor, block_size

TILE_WIDTH = 1024


@functools.cache
def _row_block(width, max_rows):
    # Keep at least one legal candidate for a wide padded class axis.
    limit = max(1, min(max_rows, 2048 // width))
    if limit == 1:
        return 1
    return block_size(lower_bound=min(32, limit), upper_bound=limit)


def _arrange(x, target, out, *, width):
    rows = _row_block(width, 128)
    return x.tile((rows, width)), target.tile((rows,)), out.tile((rows,))


@functools.cache
def _kernel(application, name, width):
    return ninetoothed.make(
        functools.partial(_arrange, width=width),
        application,
        (Tensor(2, other=float("-inf")), Tensor(1), Tensor(1)),
        kernel_name=f"ntops_lab_{name}_w{width}",
    )


def _tiles(x, target, out):
    x = x.tile((1, TILE_WIDTH)).tile((1, -1))
    x.dtype = x.dtype.squeeze((0,))
    return x, target.tile((1,)), out.tile((1,))


@functools.cache
def _tiled_kernel(application, name):
    return ninetoothed.make(
        _tiles,
        application,
        (Tensor(2, other=float("-inf")), Tensor(1), Tensor(1)),
        kernel_name=f"ntops_lab_{name}_tiled",
    )


def launch(application, tiled, name, x, target):
    if x.ndim != 2 or target.shape != (x.shape[0],) or not x.shape[1]:
        raise ValueError("Expected one target per row and a nonempty class dimension.")
    out = torch.empty(target.shape, device=x.device, dtype=x.dtype)
    if out.numel():
        width = 1 << (x.shape[1] - 1).bit_length()
        if width > TILE_WIDTH:
            _tiled_kernel(tiled, name)(x, target, out)
        else:
            _kernel(application, name, width)(x, target, out)
    return out
