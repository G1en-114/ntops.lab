"""Gather one vector for each index and reduce just the bag axis."""

import functools

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor, block_size

BLOCK = block_size()


def arrangement(index, weight, out):
    rows = index[:, None, :].expand((-1, out.shape[1], -1)).flatten(end_dim=2)
    return rows.tile((BLOCK, -1)), weight, out.flatten().tile((BLOCK,))


def application(index, weight, out):
    values = weight.source[index, out.offsets(1)[:, None]]
    out = ntl.sum(values, axis=1)


@functools.cache
def _kernel(bag):
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(shape=(None, bag)), Tensor(2), Tensor(2)),
        kernel_name=f"ntops_lab_embedding_bag_b{bag}",
    )


def run(
    *inputs,
    offsets=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    mode="sum",
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=None,
):
    index, weight = inputs
    if (
        index.ndim != 2
        or offsets is not None
        or max_norm is not None
        or scale_grad_by_freq
        or sparse
        or per_sample_weights is not None
        or include_last_offset
        or padding_idx is not None
        or mode != "sum"
    ):
        raise ValueError(
            "embedding_bag currently supports 2D input, offsets=None, mode='sum', no weights/options"
        )
    bag = index.shape[1]
    out = torch.empty(
        (index.shape[0], weight.shape[1]), device=weight.device, dtype=weight.dtype
    )
    if not bag:
        return out.zero_()
    if out.numel():
        _kernel(bag)(index, weight, out)
    return out
