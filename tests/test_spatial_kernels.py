"""Check identity, scatter and patch reconstruction on non-default shapes."""

import math
import os

import pytest

from ntops_lab import ops

torch = pytest.importorskip("torch")
F = torch.nn.functional
pytestmark = pytest.mark.skipif(
    os.environ.get("NTOPS_RUN_OPERATOR_VALIDATION") != "1",
    reason="set NTOPS_RUN_OPERATOR_VALIDATION=1 to run GPU regressions",
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(1229)


@pytest.mark.parametrize(
    "n,m", [(0, 5), (3, 0), (1, 1), (3, 17), (4, 1025), (257, 129), (129, 257)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.bool])
def test_rectangular_identity(n, m, dtype):
    expected = torch.eye(n, m, device="cuda", dtype=dtype)
    for make in (ops.eye, ops.eye_m):
        torch.testing.assert_close(make(n=n, m=m, dtype=dtype), expected)


def _strided(tensor):
    shape = (*tensor.shape[:-1], 2 * tensor.shape[-1])
    out = tensor.new_empty(shape)[..., ::2]
    return out.copy_(tensor)


@pytest.mark.parametrize(
    "spatial", [(11,), (16,), (7, 13), (10, 6), (5, 7, 9), (6, 8, 10)]
)
def test_max_unpool_strided_with_original_size(spatial):
    dim = len(spatial)
    pool = getattr(F, f"max_pool{dim}d")
    unpool = getattr(F, f"max_unpool{dim}d")
    apply = ops.get_op(f"max_unpool{dim}d")
    x = torch.randn((3, 5, *spatial), device="cuda")
    pooled, indices = pool(x, 2, 2, return_indices=True)
    expected = unpool(pooled, indices, 2, 2, output_size=x.shape)
    actual = apply(_strided(pooled), _strided(indices), output_size=spatial)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(apply(pooled, indices, output_size=x.shape), expected)


@pytest.mark.parametrize("shape", [(129,), (9, 17), (3, 7, 9)])
def test_max_unpool_follows_saved_indices(shape):
    # Each channel has a distinct address space. The saved indices need not
    # follow the order of the original pooling windows.
    dim = len(shape)
    unpool = getattr(F, f"max_unpool{dim}d")
    apply = ops.get_op(f"max_unpool{dim}d")
    values = torch.randn((3, 1, *shape), device="cuda").expand(3, 5, *shape)
    count = math.prod(shape)
    positions = torch.randperm(count * 2**dim, device="cuda")[:count].view(shape)
    indices = positions.expand_as(values)
    torch.testing.assert_close(apply(values, indices), unpool(values, indices, 2, 2))
    empty = apply(values[:0], indices[:0])
    assert empty.shape == (0, 5, *(2 * x for x in shape))


@pytest.mark.parametrize(
    "size,kernel,padding",
    [
        ((5, 9), (2, 4), 0),
        ((11, 7), (4, 3), (1, 2)),
        ((3, 5), 1, (2, 1)),
        ((9, 3), 3, 1),
        ((2, 3), (2, 3), 0),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fold_rectangular_patch_grid(size, kernel, padding, dtype):
    x = torch.randn((3, 5, *size), device="cuda", dtype=dtype)
    patches = F.unfold(x, kernel, padding=padding)
    kwargs = {"output_size": size, "kernel_size": kernel, "padding": padding}
    for data in (patches, _strided(torch.randn_like(patches))):
        expected = F.fold(data.cpu().double(), **kwargs).to(x)
        actual = ops.fold(data, **kwargs)
        torch.testing.assert_close(actual, expected)
    assert ops.fold(patches[:0], **kwargs).shape == x[:0].shape
