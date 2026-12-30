"""Check class selection, padding and per-row masks on strided inputs."""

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


@pytest.mark.parametrize("classes", [1, 3, 7, 13, 33, 257, 1025, 4097])
def test_indexed_classification_nonuniform_rows(classes):
    scores = torch.randn((131, 2 * classes), device="cuda")[:, ::2]
    labels = torch.randint(classes, (262,), device="cuda")[::2]
    margin = F.multi_margin_loss(scores, labels, reduction="none")
    torch.testing.assert_close(
        ops.multi_margin_loss(scores, labels), margin, rtol=3e-5, atol=3e-5
    )
    labels[1::7] = -100
    shifted = scores + 32768.0
    expected = F.cross_entropy(shifted, labels, reduction="none")
    torch.testing.assert_close(
        ops.cross_entropy(shifted, labels), expected, rtol=2e-5, atol=2e-5
    )
    logits = scores.log_softmax(1)
    torch.testing.assert_close(
        ops.nll_loss(logits, labels), F.nll_loss(logits, labels, reduction="none")
    )


@pytest.mark.parametrize("classes", [1, 3, 7, 10, 16, 33, 67, 257, 1025])
def test_multilabel_margin_uses_valid_label_prefix(classes):
    rows = 19
    scores = torch.randn((rows, classes * 2), device="cuda")[:, ::2]
    labels = torch.full((rows, classes * 2), -1, device="cuda", dtype=torch.long)[
        :, ::2
    ]
    labels[1] = torch.arange(classes, device="cuda")
    labels[2, 0] = 0
    if classes > 2:
        labels[3, :2] = 1
        labels[4, :3] = torch.tensor([2, -1, 0], device="cuda")
        labels[5:, :3] = torch.tensor([1, 0, 2], device="cuda")
    expected = F.multilabel_margin_loss(scores, labels, reduction="none")
    actual = ops.multilabel_margin_loss(scores, labels)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_cross_entropy_vocabulary_axis():
    scores = torch.randn((5, 65538), device="cuda")[:, ::2]
    labels = torch.tensor([0, 12, 32768, -100, 999], device="cuda")
    scores[0, 1:1025] = -torch.inf
    scores[1, 10::1024] = -torch.inf
    scores[2, :32768] = -torch.inf
    scores[3, :] = -torch.inf
    expected = F.cross_entropy(scores, labels, reduction="none")
    actual = ops.cross_entropy(scores, labels)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_classification_empty_batches():
    scores = torch.empty((0, 7), device="cuda")
    labels = torch.empty((0,), device="cuda", dtype=torch.long)
    for name in ("cross_entropy", "multi_margin_loss", "nll_loss"):
        out = ops.get_op(name)(scores, labels)
        assert out.shape == (0,) and out.dtype == scores.dtype
    out = ops.multilabel_margin_loss(scores, labels.reshape(0, 7))
    assert out.shape == (0,) and out.dtype == scores.dtype
