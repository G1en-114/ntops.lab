"""Pytest hook to activate non-CUDA device compatibility before test imports."""

from ntops_lab.device import ensure_device_compat

ensure_device_compat()
