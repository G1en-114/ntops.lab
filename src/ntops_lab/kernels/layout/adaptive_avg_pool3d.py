"""Adaptive averages over disjoint or overlapping 3-D windows."""

import functools

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size

from .avg_pool3d import _pool3d

BLOCK = block_size()


def _arrange(x, out):
    return x, out.flatten().tile((BLOCK,))


def _application(x, out):
    n = out.offsets(0)
    c = out.offsets(1)
    d = out.offsets(2)
    h = out.offsets(3)
    w = out.offsets(4)
    depth = x.source.shape[2]
    height = x.source.shape[3]
    width = x.source.shape[4]
    od = out.source.shape[2]
    oh = out.source.shape[3]
    ow = out.source.shape[4]
    zd = d * depth // od
    yh = h * height // oh
    xw = w * width // ow
    count_d = ((d + 1) * depth + od - 1) // od - zd
    count_h = ((h + 1) * height + oh - 1) // oh - yh
    count_w = ((w + 1) * width + ow - 1) // ow - xw
    # A partially covered bin may touch one more cell than ceil(size / bins).
    kd = (depth + od - 1) // od + 1
    kh = (height + oh - 1) // oh + 1
    kw = (width + ow - 1) // ow + 1
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(kd * kh * kw):
        z = k // (kh * kw)
        y = (k // kw) % kh
        i = k % kw
        valid = (z < count_d) & (y < count_h) & (i < count_w)
        v = x.source[n, c, zd + z, yh + y, xw + i]
        acc += ntl.where(valid, v.to(ntl.float32), 0.0)
    out = acc / (count_d * count_h * count_w)


@functools.cache
def _kernel():
    return ninetoothed.make(
        _arrange,
        _application,
        (Tensor(5), Tensor(5)),
        kernel_name="ntops_lab_adaptive_avg_pool3d",
    )


def run(*inputs, output_size=(2, 8, 8)):
    (x,) = inputs
    if isinstance(output_size, int):
        output_size = (output_size,) * 3
    if x.ndim != 5 or len(output_size) != 3:
        raise ValueError("Expected a 5-D input and three output dimensions.")
    spatial = x.shape[2:]
    sizes = tuple(n if s is None else s for n, s in zip(spatial, output_size))
    if min(*spatial, *sizes) <= 0:
        raise ValueError("Spatial dimensions must be positive.")
    if not x.numel():
        return x.new_empty((*x.shape[:2], *sizes))
    if all(n % s == 0 for n, s in zip(spatial, sizes)):
        window = tuple(n // s for n, s in zip(spatial, sizes))
        return _pool3d(x, "avg", kernel_size=window, stride=window, padding=(0, 0, 0))
    out = x.new_empty((*x.shape[:2], *sizes))
    _kernel()(x, out)
    return out
