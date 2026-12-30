"""Cross-platform accelerator device compatibility for ntops.lab.

Upstream specs and creation kernels default to ``device="cuda"`` and call
``torch.cuda.synchronize()``.  Platforms whose PyTorch backend already exposes
``cuda`` (NVIDIA, MetaX MACA, Iluvatar CoreX, Hygon DTK/ROCm) execute with zero
wrapping or runtime overhead.  Platforms with distinct PyTorch backend names
(Ascend ``npu`` via ``torch_npu``, Moore Threads ``musa`` via ``torch_musa``)
are automatically routed when CUDA is absent, or explicitly selected via
``NTOPS_DEVICE_SHIM=npu|musa|0``.
"""

import functools
import importlib
import importlib.util
import os
import re
import sys

MUSA_TRANSFER_MODULES = (
    "torch_musa.contrib.transfer_to_musa",
    "torch_musa.utils.transfer_to_musa",
)

FACTORY_FUNCTIONS = (
    "empty",
    "zeros",
    "ones",
    "full",
    "rand",
    "randn",
    "randint",
    "randperm",
    "tensor",
    "as_tensor",
    "arange",
    "range",
    "eye",
    "linspace",
    "logspace",
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
    "rand_like",
    "randn_like",
    "randint_like",
    "empty_strided",
    "normal",
    "from_numpy",
)

CUDA_ATTRIBUTES = (
    "is_available",
    "synchronize",
    "current_device",
    "device_count",
    "get_device_name",
    "get_device_properties",
    "set_device",
    "Event",
    "Stream",
    "current_stream",
    "default_stream",
    "stream",
    "empty_cache",
    "manual_seed",
    "manual_seed_all",
    "memory_allocated",
    "max_memory_allocated",
    "reset_peak_memory_stats",
    "device",
)

_CUDA_DEVICE = re.compile(r"^cuda(:\d+)?$")
_INITIALIZED = False
ACTIVE_SHIM = None


def translate_device(device, torch_mod, target):
    """Rewrite ``"cuda"`` / ``"cuda:N"`` / ``torch.device("cuda", N)`` to ``target``."""
    if isinstance(device, str):
        match = _CUDA_DEVICE.match(device)
        return target + (match.group(1) or "") if match else device

    if isinstance(device, torch_mod.device) and device.type == "cuda":
        if device.index is None:
            return torch_mod.device(target)
        return torch_mod.device(target, device.index)

    return device


def install_device_shim(torch_mod, target):
    """Route CUDA device requests on ``torch_mod`` to the ``target`` backend."""
    patched = []
    translate = functools.partial(translate_device, torch_mod=torch_mod, target=target)

    def with_device(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = translate(kwargs["device"])
            return function(*args, **kwargs)

        return call

    for name in FACTORY_FUNCTIONS:
        function = getattr(torch_mod, name, None)
        if callable(function):
            setattr(torch_mod, name, with_device(function))
            patched.append(name)

    tensor = getattr(torch_mod, "Tensor", None)
    to = getattr(tensor, "to", None)

    if to is not None:

        @functools.wraps(to)
        def tensor_to(self, *args, **kwargs):
            args = tuple(translate(arg) for arg in args)
            if "device" in kwargs:
                kwargs["device"] = translate(kwargs["device"])
            return to(self, *args, **kwargs)

        tensor.to = tensor_to
        patched.append("Tensor.to")

        def tensor_cuda(self, device=None, non_blocking=False, **kwargs):
            if device is None:
                device = target
            elif isinstance(device, int):
                device = f"{target}:{device}"
            else:
                device = translate(device)
            return tensor_to(self, device, non_blocking=non_blocking, **kwargs)

        tensor.cuda = tensor_cuda
        patched.append("Tensor.cuda")

    vendor = getattr(torch_mod, target, None)
    cuda = getattr(torch_mod, "cuda", None)

    if vendor is not None and cuda is not None:
        for name in CUDA_ATTRIBUTES:
            value = getattr(vendor, name, None)
            if value is not None:
                setattr(cuda, name, value)
                patched.append(f"cuda.{name}")

    return tuple(patched)


def _activate_npu():
    if "torch_npu" not in sys.modules:
        os.environ.setdefault("TORCH_NPU_USE_COMPATIBLE_IMPL", "1")
    importlib.import_module("torch")
    importlib.import_module("torch_npu")
    importlib.import_module("torch_npu.contrib.transfer_to_npu")
    return "npu:transfer_to_npu"


def _activate_musa():
    torch_mod = importlib.import_module("torch")
    importlib.import_module("torch_musa")
    for name in MUSA_TRANSFER_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            continue
        return f"musa:{name}"
    install_device_shim(torch_mod, "musa")
    return "musa:install_device_shim"


def ensure_device_compat():
    """Activate non-CUDA vendor device routing once when needed."""
    global _INITIALIZED, ACTIVE_SHIM
    if _INITIALIZED:
        return ACTIVE_SHIM

    mode = os.environ.get("NTOPS_DEVICE_SHIM", "").strip().lower()
    if mode in ("0", "off", "none", "false"):
        _INITIALIZED = True
        return None

    if mode == "npu":
        ACTIVE_SHIM = _activate_npu()
        _INITIALIZED = True
        return ACTIVE_SHIM

    if mode == "musa":
        ACTIVE_SHIM = _activate_musa()
        _INITIALIZED = True
        return ACTIVE_SHIM

    if mode:
        raise RuntimeError(f"Unknown NTOPS_DEVICE_SHIM={mode!r}")

    if importlib.util.find_spec("torch") is None:
        _INITIALIZED = True
        return None

    if importlib.util.find_spec("torch_npu") is not None and "torch" not in sys.modules:
        # Activate before importing plain torch so TORCH_NPU_USE_COMPATIBLE_IMPL takes effect.
        try:
            ACTIVE_SHIM = _activate_npu()
            _INITIALIZED = True
            return ACTIVE_SHIM
        except ImportError:
            pass

    torch_mod = importlib.import_module("torch")
    cuda = getattr(torch_mod, "cuda", None)
    if (
        cuda is not None
        and callable(getattr(cuda, "is_available", None))
        and cuda.is_available()
    ):
        _INITIALIZED = True
        return None

    if importlib.util.find_spec("torch_npu") is not None:
        ACTIVE_SHIM = _activate_npu()
    elif importlib.util.find_spec("torch_musa") is not None:
        ACTIVE_SHIM = _activate_musa()

    _INITIALIZED = True
    return ACTIVE_SHIM


def resolve_default_device(device="cuda"):
    """Resolve default ``"cuda"`` device for zero-input creation kernels."""
    if not (isinstance(device, str) and _CUDA_DEVICE.match(device)):
        return device
    import torch

    if torch.cuda.is_available():
        return device
    ensure_device_compat()
    if torch.cuda.is_available():
        return device
    for backend in ("npu", "musa"):
        mod = getattr(torch, backend, None)
        if (
            mod is not None
            and callable(getattr(mod, "is_available", None))
            and mod.is_available()
        ):
            suffix = device[4:]
            return backend + suffix
    return device
