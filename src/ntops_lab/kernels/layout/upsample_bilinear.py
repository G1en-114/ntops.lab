"""Bilinear sampling with aligned corners in one NineToothed kernel."""

import functools

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor, block_size

from ._upsample_common import normalize_scale_factor

BLOCK = block_size()


def _align_corners_ratio(in_size, out_size):
    return 0.0 if out_size <= 1 else (in_size - 1.0) / (out_size - 1.0)


def arrangement(x, out, ratio_h, ratio_w):
    return x, out.flatten().tile((BLOCK,)), ratio_h, ratio_w


def application(x, out, ratio_h, ratio_w):
    n = out.offsets(0)
    c = out.offsets(1)
    src_y = out.offsets(2) * ratio_h
    src_x = out.offsets(3) * ratio_w
    y0 = src_y.to(ntl.int32)
    x0 = src_x.to(ntl.int32)
    y1 = ntl.minimum(y0 + 1, x.source.shape[2] - 1)
    x1 = ntl.minimum(x0 + 1, x.source.shape[3] - 1)
    fy = src_y - y0
    fx = src_x - x0
    top_left = x.source[n, c, y0, x0]
    top_right = x.source[n, c, y0, x1]
    bot_left = x.source[n, c, y1, x0]
    bot_right = x.source[n, c, y1, x1]
    top = top_left + (top_right - top_left) * fx
    bottom = bot_left + (bot_right - bot_left) * fx
    out = top + (bottom - top) * fy


@functools.cache
def _kernel(ratio_h, ratio_w):
    return ninetoothed.make(
        arrangement,
        application,
        (
            Tensor(4),
            Tensor(4),
            Tensor(0, constexpr=True, value=ratio_h, name="ratio_h"),
            Tensor(0, constexpr=True, value=ratio_w, name="ratio_w"),
        ),
        kernel_name="ntops_lab_upsample_bilinear",
    )


def _output_hw(x, size, scale_factor):
    if size is not None:
        if len(size) != 2:
            raise ValueError("upsample_bilinear size must have 2 values")
        return int(size[0]), int(size[1])
    scale_h, scale_w = normalize_scale_factor(scale_factor, 2)
    return x.shape[2] * scale_h, x.shape[3] * scale_w


def run(*inputs, size=None, scale_factor=2):
    (x,) = inputs
    out_h, out_w = _output_hw(x, size, scale_factor)
    if min(out_h, out_w, x.shape[2], x.shape[3]) < 1:
        raise ValueError("Spatial dimensions must be positive.")
    ratio_h = _align_corners_ratio(x.shape[2], out_h)
    ratio_w = _align_corners_ratio(x.shape[3], out_w)
    out = torch.empty(
        (x.shape[0], x.shape[1], out_h, out_w), device=x.device, dtype=x.dtype
    )
    if out.numel():
        _kernel(ratio_h, ratio_w)(x, out, ratio_h, ratio_w)
    return out
