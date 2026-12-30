"""Reduce the margins of non-target classes over the valid label prefix."""

import functools

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor

from ._classification import _row_block


def _arrange(x, table, target, partial, *, width):
    # A row of this tile compares one class with every label of its sample.
    rows = _row_block(width, 64)
    labels = target[:, None, :].expand((-1, x.shape[1], -1)).flatten(end_dim=2)
    return (
        x.flatten().tile((rows,)),
        table,
        labels.tile((rows, width)),
        partial.flatten().tile((rows,)),
    )


def _margins(x, table, target, partial):
    classes = target.source.shape[1]
    position = target.offsets(1)[None, :]
    # PyTorch stops at the first negative label, including in unsorted rows.
    end = ntl.min(ntl.where(target < 0, position, classes).to(ntl.float32), axis=1)
    valid = position < end[:, None]
    match = target == partial.offsets(1)[:, None]
    count = ntl.sum(ntl.where(valid, match.to(ntl.float32), 0.0), axis=1)
    selected = table.source[partial.offsets(0)[:, None], target]
    raw = 1.0 - selected.to(ntl.float32) + x.to(ntl.float32)[:, None]
    losses = ntl.where(valid, ntl.maximum(raw, 0.0), 0.0)
    total = ntl.sum(losses, axis=1)
    partial = ntl.where(count > 0.0, 0.0, total)


def _reduce_arrangement(partial, out):
    width = 1 << (int(partial.shape[1]) - 1).bit_length()
    rows = _row_block(width, 64)
    return partial.tile((rows, -1)), out.tile((rows,))


def _reduce(partial, out):
    out = ntl.sum(partial, axis=1) / partial.source.shape[1]  # noqa: F841


@functools.cache
def _partial_kernel(width):
    return ninetoothed.make(
        functools.partial(_arrange, width=width),
        _margins,
        (Tensor(2), Tensor(2), Tensor(2, other=-1), Tensor(2)),
        kernel_name=f"ntops_lab_multilabel_margins_w{width}",
    )


@functools.cache
def _reduce_kernel(classes):
    return ninetoothed.make(
        _reduce_arrangement,
        _reduce,
        (Tensor(shape=(None, classes)), Tensor(1)),
        kernel_name=f"ntops_lab_multilabel_reduce_c{classes}",
    )


def run(*inputs, reduction="none"):
    x, target = inputs
    if reduction != "none":
        raise ValueError("multilabel_margin_loss currently supports reduction='none'")
    if x.ndim != 2 or x.shape != target.shape or not x.shape[1]:
        raise ValueError("Expected matching score and target matrices.")
    rows, classes = x.shape
    out = torch.empty((rows,), device=x.device, dtype=x.dtype)
    if rows:
        width = 1 << (classes - 1).bit_length()
        partial = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        _partial_kernel(width)(x, x, target, partial)
        _reduce_kernel(classes)(partial, out)
    return out
