"""Unit-stride 3-D convolution as one implicit matrix multiplication."""

import functools

import ninetoothed
import torch
from ninetoothed import Tensor

from ..linear._batched_matmul import accumulate
from .conv2d import _mm_arrangement


def _arrange(x, weight, bias, out, *, transposed):
    if transposed:
        # Reverse the filter in the layout so no flipped copy is allocated.
        weight = weight.permute((1, 0, 2, 3, 4))[:, :, ::-1, ::-1, ::-1]
        padding = tuple((k - 1, k - 1) for k in weight.shape[2:])
        x = x.pad(((0, 0), (0, 0), *padding))

    # A matrix row spans one receptive field across every input channel.
    patches = x.tile((1, *weight.shape[1:]), strides=(-1, -1, 1, 1, 1), floor_mode=True)
    patches = patches.squeeze(1)
    patches.dtype = patches.dtype.squeeze(0)
    patches = patches.ravel().flatten(end_dim=4).flatten(start_dim=1)
    filters = weight.flatten(start_dim=1).permute((1, 0))

    bias = bias[None, None, None, None, :].expand((out.shape[0], *out.shape[2:], -1))
    bias = bias.flatten(end_dim=4).tile((32, 32))
    result = out.permute((0, 2, 3, 4, 1)).flatten(end_dim=4)
    patches, filters, result, _ = _mm_arrangement(patches, filters, result, None)
    return patches, filters, bias, result


def _application(patches, filters, bias, out):
    out = accumulate(patches, filters, out) + bias


@functools.cache
def _kernel(transposed):
    return ninetoothed.make(
        functools.partial(_arrange, transposed=transposed),
        _application,
        (
            Tensor(5),
            Tensor(5),
            Tensor(1),
            Tensor(5),
        ),
        kernel_name="ntops_lab_conv_transpose3d" if transposed else "ntops_lab_conv3d",
        max_num_configs=1,
    )


def _conv3d(x, weight, bias, *, transposed):
    channels, inputs = weight.shape[:2]
    if transposed:
        channels, inputs = inputs, channels
    if x.shape[1] != inputs or bias.shape != (channels,):
        raise ValueError("Convolution channel dimensions do not match.")
    spatial = tuple(
        n + k - 1 if transposed else n - k + 1
        for n, k in zip(x.shape[2:], weight.shape[2:])
    )
    if min(spatial) <= 0:
        raise ValueError("The convolution window must fit the input.")
    out = torch.empty((x.shape[0], channels, *spatial), device=x.device, dtype=x.dtype)
    if out.numel():
        _kernel(transposed)(x, weight, bias, out)
    return out


def run(*inputs):
    return _conv3d(*inputs, transposed=False)
