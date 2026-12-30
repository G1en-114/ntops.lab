"""Calculate per-row margins without replicated targets or class-id buffers."""

import ninetoothed.language as ntl

from ._classification import launch


def application(x, target, out):
    scores = x.to(ntl.float32)
    matches = x.offsets(1)[None, :] == target[:, None]
    selected = ntl.sum(ntl.where(matches, scores, 0.0), axis=1)
    hinge = ntl.maximum(0.0, 1.0 - selected[:, None] + scores)
    losses = ntl.where(matches, 0.0, hinge)
    out = ntl.sum(losses, axis=1) / x.source.shape[1]  # noqa: F841


def _tiled(x, target, out):
    selected = x.source[out.offsets(0), target].to(ntl.float32)
    total = ntl.zeros(x.dtype.shape, dtype=ntl.float32)
    for i in range(x.shape[0]):
        block = ntl.cast(x[i], ntl.float32)
        hinge = ntl.maximum(0.0, 1.0 - selected[:, None] + block)
        match = x[i].offsets(1)[None, :] == target[:, None]
        total += ntl.where(match, 0.0, hinge)
    out = ntl.sum(total, axis=1) / x.source.shape[1]


def run(*inputs, p=1, margin=1.0, weight=None, reduction="none"):
    if p != 1 or margin != 1.0 or weight is not None or reduction != "none":
        raise ValueError(
            "multi_margin_loss currently supports p=1, margin=1.0, weight=None, reduction='none'"
        )
    return launch(application, _tiled, "multi_margin_loss", *inputs)
