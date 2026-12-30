"""Unit tests for cross-platform device compatibility routing."""

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from ntops_lab import device as shim

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


class FakeDevice:
    def __init__(self, type_, index=None):
        if ":" in type_ and index is None:
            type_, index = type_.split(":")
            index = int(index)
        self.type = type_
        self.index = index

    def __eq__(self, other):
        return isinstance(other, FakeDevice) and (self.type, self.index) == (
            other.type,
            other.index,
        )

    def __repr__(self):
        return f"FakeDevice({self.type!r}, {self.index!r})"


def _mock_torch():
    calls = []

    def factory(name):
        def function(*args, **kwargs):
            calls.append((name, args, kwargs))
            return name

        function.__name__ = name
        return function

    class Tensor:
        def to(self, *args, **kwargs):
            calls.append(("Tensor.to", args, kwargs))
            return self

        def cuda(self, *args, **kwargs):
            raise AssertionError("the original Tensor.cuda must not run")

    torch_mod = types.SimpleNamespace(
        device=FakeDevice,
        Tensor=Tensor,
        cuda=types.SimpleNamespace(
            synchronize="cuda.synchronize", is_available="cuda.is_available"
        ),
        musa=types.SimpleNamespace(
            synchronize="musa.synchronize",
            is_available="musa.is_available",
            current_device="musa.current_device",
        ),
        **{name: factory(name) for name in ("empty", "zeros", "randn", "eye")},
    )
    return torch_mod, calls


@pytest.mark.parametrize(
    ("dev", "expected"),
    (
        ("cuda", "musa"),
        ("cuda:0", "musa:0"),
        ("cuda:3", "musa:3"),
        ("cpu", "cpu"),
        ("meta", "meta"),
        ("cudax", "cudax"),
        ("cuda:", "cuda:"),
        (0, 0),
        (None, None),
    ),
)
def test_translate_device_strings_and_plain_values(dev, expected):
    torch_mod, _ = _mock_torch()
    assert shim.translate_device(dev, torch_mod, "musa") == expected


def test_translate_device_objects():
    torch_mod, _ = _mock_torch()
    assert shim.translate_device(
        FakeDevice("cuda", 0), torch_mod, "musa"
    ) == FakeDevice("musa", 0)
    assert shim.translate_device(FakeDevice("cuda"), torch_mod, "musa") == FakeDevice(
        "musa"
    )
    assert shim.translate_device(FakeDevice("cpu"), torch_mod, "musa") == FakeDevice(
        "cpu"
    )


def test_factories_and_tensor_methods_rewrite_cuda_to_target():
    torch_mod, calls = _mock_torch()
    patched = shim.install_device_shim(torch_mod, "musa")
    assert {"empty", "zeros", "randn", "eye"} <= set(patched)

    torch_mod.zeros((2, 3), device="cuda", dtype="float32")
    torch_mod.randn(4, device=FakeDevice("cuda", 1))
    torch_mod.empty(5)
    torch_mod.eye(3, device="cpu")

    tensor = torch_mod.Tensor()
    tensor.to("cuda:1", non_blocking=True)
    tensor.to(device="cuda")
    tensor.cuda()
    tensor.cuda(2)

    assert calls == [
        ("zeros", ((2, 3),), {"device": "musa", "dtype": "float32"}),
        ("randn", (4,), {"device": FakeDevice("musa", 1)}),
        ("empty", (5,), {}),
        ("eye", (3,), {"device": "cpu"}),
        ("Tensor.to", ("musa:1",), {"non_blocking": True}),
        ("Tensor.to", (), {"device": "musa"}),
        ("Tensor.to", ("musa",), {"non_blocking": False}),
        ("Tensor.to", ("musa:2",), {"non_blocking": False}),
    ]
    assert torch_mod.cuda.synchronize == "musa.synchronize"
    assert torch_mod.cuda.is_available == "musa.is_available"


def _run_subprocess(code, env_shim=None, fake_pkg=None, tmp_path=None):
    env = {k: v for k, v in os.environ.items() if k != "NTOPS_DEVICE_SHIM"}
    paths = [str(SRC)]
    if fake_pkg is not None:
        pkg_name, pkg_src = fake_pkg
        package = tmp_path / pkg_name
        package.mkdir(exist_ok=True)
        (package / "__init__.py").write_text(textwrap.dedent(pkg_src))
        paths.insert(0, str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if env_shim is not None:
        env["NTOPS_DEVICE_SHIM"] = env_shim
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_native_cuda_or_disabled_shim_is_noop():
    res = _run_subprocess(
        """
        from ntops_lab.device import ensure_device_compat
        assert ensure_device_compat() is None
        print("noop-ok")
        """,
        env_shim="0",
    )
    assert res.returncode == 0, res.stderr
    assert "noop-ok" in res.stdout


def test_unknown_shim_raises_error():
    res = _run_subprocess(
        "from ntops_lab.device import ensure_device_compat; ensure_device_compat()",
        env_shim="invalid_backend",
    )
    assert res.returncode != 0
    assert "Unknown NTOPS_DEVICE_SHIM" in res.stderr


def test_musa_shim_routes_testing_import(tmp_path):
    pytest.importorskip("torch")
    fake_musa = """
    import types
    import torch
    torch.utils.rename_privateuse1_backend("musa")
    torch.musa = types.SimpleNamespace(
        synchronize=lambda device=None: "musa-sync-ok",
        is_available=lambda: True,
        device_count=lambda: 1,
    )
    """
    res = _run_subprocess(
        """
        import ntops_lab.testing
        import torch
        from ntops_lab import device as shim
        assert shim.ACTIVE_SHIM == "musa:install_device_shim"
        assert torch.cuda.synchronize() == "musa-sync-ok"
        assert torch.cuda.is_available() is True
        print("musa-testing-ok")
        """,
        env_shim="musa",
        fake_pkg=("torch_musa", fake_musa),
        tmp_path=tmp_path,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "musa-testing-ok" in res.stdout
