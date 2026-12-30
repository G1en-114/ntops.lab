"""Scatter each pooled value to its saved flat index within a channel."""

import functools
import math

import ninetoothed
import torch
from ninetoothed import Tensor, block_size

BLOCK = block_size()


def _arrangement(x, indices, out):
    # The launch grid follows the pooled input. Source stores can address
    # the whole output plane even though its logical tile is smaller.
    plane = math.prod(x.shape[2:])
    return (
        x.flatten().tile((BLOCK,)),
        indices.flatten().tile((BLOCK,)),
        out[:, :plane].flatten().tile((BLOCK,)),
    )


def _application(x, indices, out):
    out.source[out.offsets(0), indices] = x


@functools.cache
def _kernel(ndim):
    return ninetoothed.make(
        _arrangement,
        _application,
        (Tensor(ndim), Tensor(ndim, other=-1), Tensor(2)),
        kernel_name=f"ntops_lab_max_unpool{ndim - 2}d",
    )


def unpool(x, indices, ndim, kernel_size, stride, padding, output_size):
    if kernel_size != 2 or stride != 2 or padding != 0:
        raise ValueError("Expected kernel_size=2, stride=2 and padding=0.")
    if x.ndim != ndim + 2 or x.shape != indices.shape:
        raise ValueError("Expected matching batched input and index shapes.")
    default = tuple(2 * n for n in x.shape[2:])
    spatial = default
    if output_size is not None:
        if len(output_size) not in (ndim, ndim + 2):
            raise ValueError("Expected a spatial or batched output size.")
        spatial = tuple(int(n) for n in output_size[-ndim:])
        if any(n < 1 or abs(n - ref) >= stride for n, ref in zip(spatial, default)):
            raise ValueError("Incompatible unpooling output size.")
    n, channels = x.shape[:2]
    out = torch.zeros(
        (n * channels, math.prod(spatial)), device=x.device, dtype=x.dtype
    )
    if x.numel():
        _kernel(x.ndim)(x, indices, out)
    return out.view(n, channels, *spatial)
