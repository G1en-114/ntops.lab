"""Depthwise convolution with one spatial reduction per output element."""

import functools

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor, block_size

ROWS = block_size()


def arrangement(x, weight, bias, out):
    kh, kw = weight.shape[2:]
    image = x.pad(((0, 0), (0, 0), (1, 1), (1, 1)))
    windows = image.tile((1, 1, kh, kw), strides=(-1, -1, 1, 1), floor_mode=True)
    windows = windows.ravel().flatten(end_dim=4).flatten(start_dim=1)
    n, _, h, w = out.shape
    filters = weight.squeeze(1)[None, :, None, None, :, :]
    filters = (
        filters.expand((n, -1, h, w, -1, -1)).flatten(end_dim=4).flatten(start_dim=1)
    )
    bias = bias[None, :, None, None].expand((n, -1, h, w))
    return (
        windows.tile((ROWS, -1)),
        filters.tile((ROWS, -1)),
        bias.flatten().tile((ROWS,)),
        out.flatten().tile((ROWS,)),
    )


def application(x, weight, bias, out):
    product = x.to(ntl.float32) * weight.to(ntl.float32)
    out = ntl.sum(product, axis=1) + bias  # noqa: F841


@functools.cache
def _kernel(kh, kw):
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(4), Tensor(shape=(None, 1, kh, kw)), Tensor(1), Tensor(4)),
        kernel_name=f"ntops_lab_depthwise_conv2d_{kh}x{kw}",
    )


def run(*inputs):
    x, weight, bias = inputs
    n, channels, h, w = x.shape
    if weight.shape[:2] != (channels, 1) or bias.shape != (channels,):
        raise ValueError("Expected one depthwise filter and bias per channel.")
    kh, kw = weight.shape[2:]
    out = torch.empty(
        (n, channels, h + 3 - kh, w + 3 - kw), device=x.device, dtype=x.dtype
    )
    if out.numel():
        _kernel(kh, kw)(x, weight, bias, out)
    return out
