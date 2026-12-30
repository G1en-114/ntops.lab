"""Compute the log partition and target score in the same shifted domain."""

import ninetoothed.language as ntl

from ._classification import launch


def application(x, target, out):
    scores = x.to(ntl.float32)
    shifted = scores - ntl.max(scores, axis=1)[:, None]
    log_z = ntl.log(ntl.sum(ntl.exp(shifted), axis=1))
    matches = x.offsets(1)[None, :] == target[:, None]
    selected = ntl.sum(ntl.where(matches, shifted, 0.0), axis=1)
    out = ntl.where(target == -100, 0.0, log_z - selected)  # noqa: F841


def _tiled(x, target, out):
    # Accumulate a running maximum and a scaled sum per lane. A lane with
    # only negative infinities has zero mass until it gets a finite score.
    local = ntl.full(x.dtype.shape, float("-inf"), dtype=ntl.float32)
    counts = ntl.zeros(x.dtype.shape, dtype=ntl.float32)
    for i in range(x.shape[0]):
        block = ntl.cast(x[i], ntl.float32)
        newmax = ntl.maximum(local, block)
        safe = ntl.where(newmax == float("-inf"), 0.0, newmax)
        counts = counts * ntl.exp(local - safe) + ntl.exp(block - safe)
        local = newmax
    maximum = ntl.max(local, axis=1)
    total = ntl.sum(counts * ntl.exp(local - maximum[:, None]), axis=1)
    selected = x.source[out.offsets(0), target].to(ntl.float32)
    out = ntl.where(target == -100, 0.0, ntl.log(total) - (selected - maximum))


def run(*inputs):
    return launch(application, _tiled, "cross_entropy", *inputs)
