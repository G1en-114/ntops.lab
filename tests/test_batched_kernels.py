"""Exercise the shared batch layout on strided tiles and boundary shapes."""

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


@pytest.mark.parametrize("dtype", (torch.float16, torch.float32, torch.bfloat16))
@pytest.mark.parametrize(
    "shape", [(1, 1, 1, 1), (3, 43, 17, 55), (5, 67, 71, 129), (2, 16, 0, 31)]
)
def test_batched_products_and_addends(dtype, shape):
    batch, m, k, n = shape
    a = torch.randn((batch, m, 2 * k), device="cuda", dtype=dtype)[:, :, ::2]
    b = torch.randn((batch, n, k), device="cuda", dtype=dtype).transpose(1, 2)
    c = torch.randn((batch, n, m), device="cuda", dtype=dtype).transpose(1, 2)
    before = a.clone(), b.clone(), c.clone()
    tol = 4e-5 if dtype == torch.float32 else 0.02
    product = torch.bmm(a.float(), b.float())
    for name in ("bmm", "grouped_mm", "bmm_out"):
        result = ops.get_op(name)(a, b)
        torch.testing.assert_close(result, product.to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(
        ops.baddbmm(c, a, b), (c.float() + product).to(dtype), rtol=tol, atol=tol
    )
    torch.testing.assert_close(
        ops.addbmm(c[0], a, b),
        (c[0].float() + product.sum(0)).to(dtype),
        rtol=tol,
        atol=tol,
    )
    for actual, original in zip((a, b, c), before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "epilogue"),
    [
        ("abs", torch.abs),
        ("cube", lambda t: t**3),
        ("elu", F.elu),
        ("gelu", F.gelu),
        ("hardshrink", F.hardshrink),
        ("hardsigmoid", F.hardsigmoid),
        ("hardtanh", F.hardtanh),
        ("leaky_relu", F.leaky_relu),
        ("logsigmoid", F.logsigmoid),
        ("neg", torch.neg),
        ("relu", F.relu),
        ("relu6", F.relu6),
        ("sigmoid", torch.sigmoid),
        ("silu", F.silu),
        ("softshrink", F.softshrink),
        ("square", torch.square),
        ("tanh", torch.tanh),
        ("tanhshrink", F.tanhshrink),
    ],
)
def test_fused_bmm_uses_output_precision(name, epilogue):
    a = torch.randn((3, 19, 29), device="cuda") * 0.25
    b = torch.randn((3, 37, 29), device="cuda").transpose(1, 2)
    actual = ops.get_op("bmm_" + name)(a, b)
    expected = epilogue(torch.bmm(a, b))
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)


def test_zero_batches_and_empty_columns():
    for b, m, k, n in ((0, 5, 7, 3), (2, 0, 3, 4), (3, 5, 7, 0)):
        x = torch.empty((b, m, k), device="cuda")
        y = torch.empty((b, k, n), device="cuda")
        z = torch.ones((m, n), device="cuda")
        torch.testing.assert_close(ops.bmm(x, y), torch.bmm(x, y))
        torch.testing.assert_close(ops.addbmm(z, x, y), torch.addbmm(z, x, y))


@pytest.mark.parametrize("name", ("tanh", "tanhshrink", "logsigmoid", "hardshrink"))
def test_saturation_and_shrink_thresholds(name):
    x = torch.tensor([[[-200.0], [-0.5], [0.0], [0.5], [200.0]]], device="cuda")
    y = torch.ones((1, 1, 1), device="cuda")
    expected = getattr(F, name)(x)
    actual = ops.get_op("bmm_" + name)(x, y)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
