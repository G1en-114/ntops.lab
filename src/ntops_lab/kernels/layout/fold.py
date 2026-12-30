"""Sum only patches that contain each output pixel."""

import functools

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor, block_size

BLOCK = block_size()


def _arrange(x, out, pad_h, pad_w):
    return x, out.flatten().tile((BLOCK,)), pad_h, pad_w


def _application(x, out, pad_h, pad_w):
    n = out.offsets(0)
    c = out.offsets(1)
    y = out.offsets(2) + pad_h
    z = out.offsets(3) + pad_w
    kh = x.source.shape[2]
    kw = x.source.shape[3]
    total = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(kh * kw):
        i = k // kw
        j = k % kw
        # Source bounds discard patch origins outside the unfolded grid.
        term = x.source[n, c, i, j, y - i, z - j]
        total += term.to(ntl.float32)
    out = total


@functools.cache
def _kernel(kh, kw, pad_h, pad_w):
    return ninetoothed.make(
        _arrange,
        _application,
        (
            Tensor(shape=(None, None, kh, kw, None, None)),
            Tensor(4),
            Tensor(0, constexpr=True, value=pad_h, name="pad_h"),
            Tensor(0, constexpr=True, value=pad_w, name="pad_w"),
        ),
        kernel_name=f"ntops_lab_fold_{kh}x{kw}_p{pad_h}x{pad_w}",
    )


def _pair(value):
    if isinstance(value, int):
        return value, value
    a, b = value
    return int(a), int(b)


def run(
    *inputs, output_size=(4, 4), kernel_size=(3, 3), dilation=1, padding=1, stride=1
):
    (x,) = inputs
    if _pair(dilation) != (1, 1) or _pair(stride) != (1, 1):
        raise ValueError("fold currently supports dilation=1 and stride=1")
    kh, kw = _pair(kernel_size)
    ph, pw = _pair(padding)
    h, w = _pair(output_size)
    rows = h + 2 * ph - kh + 1
    cols = w + 2 * pw - kw + 1
    if min(kh, kw, rows, cols, h, w) <= 0 or min(ph, pw) < 0:
        raise ValueError("Invalid fold geometry.")
    if x.ndim != 3 or x.shape[1] % (kh * kw) or x.shape[2] != rows * cols:
        raise ValueError("Input does not match the requested fold geometry.")
    n = x.shape[0]
    channels = x.shape[1] // (kh * kw)
    out = torch.empty((n, channels, h, w), device=x.device, dtype=x.dtype)
    if out.numel():
        patches = x.reshape(n, channels, kh, kw, rows, cols)
        _kernel(kh, kw, ph, pw)(patches, out, ph, pw)
    return out
