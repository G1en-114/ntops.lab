"""Check indexed reads and spatial reductions beyond the default specifications."""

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
    "shape", [(131, 13, 17, 3), (7, 1, 3, 1), (3, 71, 24, 5), (2, 19, 13, 257)]
)
def test_embedding_strided_bags(shape):
    rows, vocab, channels, bag = shape
    index = torch.randint(vocab, (rows, bag * 2), device="cuda")[:, ::2]
    weight = torch.randn((vocab, channels * 2), device="cuda")[:, ::2]
    torch.testing.assert_close(ops.embedding(index, weight), F.embedding(index, weight))
    torch.testing.assert_close(ops.embedding(index[0], weight), weight[index[0]])
    torch.testing.assert_close(
        ops.embedding_bag(index, weight), weight[index].sum(1), atol=3e-5, rtol=3e-5
    )


def test_embedding_empty_inputs():
    weight = torch.randn((7, 9), device="cuda")
    for rows, bag in ((0, 7), (17, 0)):
        index = torch.empty((rows, bag), dtype=torch.long, device="cuda")
        torch.testing.assert_close(ops.embedding(index, weight), weight[index])
        torch.testing.assert_close(
            ops.embedding_bag(index, weight), weight[index].sum(1)
        )


@pytest.mark.parametrize(
    "rows, width", [(0, 5), (1, 3), (23, 0), (2, 1), (33, 17), (129, 97)]
)
def test_condensed_distances(rows, width):
    x = torch.randn((rows, width * 2), device="cuda")[:, ::2]
    if rows > 1:
        x[0] = x[1]
    actual = ops.pdist(x)
    torch.testing.assert_close(actual, F.pdist(x), rtol=1e-5, atol=1e-5)


def test_packed_triangle_rounding_near_long_rows():
    # Beyond 4096 rows an FP32 square root alone can round up an interval.
    rows = 4101
    x = torch.arange(rows, device="cuda", dtype=torch.float32).reshape(-1, 1)
    values = ops.pdist(x)
    i = torch.arange(rows - 1, device="cuda")
    starts = i * (2 * rows - i - 1) // 2
    ends = starts + rows - 2 - i
    torch.testing.assert_close(values[starts], torch.ones_like(i, dtype=x.dtype))
    torch.testing.assert_close(values[ends], (rows - 1 - i).to(x.dtype))


@pytest.mark.parametrize(
    "dims", [(11, 5, 13, 21), (1, 2, 1, 4), (3, 4, 4, 1), (9, 7, 2, 3)]
)
def test_bilinear_endpoints_and_strides(dims):
    h, w, ho, wo = dims
    x = torch.randn((2, 3, h, 2 * w), device="cuda")[..., ::2]
    expected = F.interpolate(x, size=(ho, wo), mode="bilinear", align_corners=True)
    torch.testing.assert_close(
        ops.upsample_bilinear(x, size=(ho, wo)), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_non_cubic_convolution(transposed, dtype):
    x = torch.randn((2, 3, 6, 7, 10), device="cuda", dtype=dtype)[..., ::2]
    channels = (3, 5) if transposed else (5, 3)
    w = torch.randn((*channels, 2, 3, 1), device="cuda", dtype=dtype)
    b = torch.randn((5,), device="cuda", dtype=dtype)
    op = "conv_transpose3d" if transposed else "conv3d"
    actual = ops.get_op(op)(x, w, b)
    # A CUDA FP32 reference can itself round inputs to TF32 in cuDNN.
    reference = getattr(F, op)(x.cpu().double(), w.cpu().double(), b.cpu().double())
    reference = reference.to(device=x.device, dtype=dtype)
    tol = 1e-2 if dtype == torch.float16 else 3e-5
    torch.testing.assert_close(actual, reference, rtol=tol, atol=tol)


@pytest.mark.parametrize("window", [(3, 3), (1, 1), (2, 5)])
def test_strided_depthwise_convolution(window):
    x = torch.randn((2, 7, 13, 18), device="cuda")[..., ::2]
    w = torch.randn((7, 1, *window), device="cuda")
    b = torch.randn((7,), device="cuda")
    expected = F.conv2d(x, w, b, padding=1, groups=7)
    torch.testing.assert_close(ops.conv_depthwise2d(x, w, b), expected)


@pytest.mark.parametrize(
    "spatial, size",
    [
        ((6, 16, 24), (2, 8, 8)),
        ((5, 7, 11), (2, 3, 5)),
        ((2, 3, 1), (4, 3, 7)),
        ((3, 2, 5), 1),
    ],
)
def test_adaptive_pool_windows(spatial, size):
    x = torch.randn((2, 3, *spatial), device="cuda")
    expected = F.adaptive_avg_pool3d(x, size)
    output = ops.adaptive_avg_pool3d(x, output_size=size)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)
