"""Pytest session setup.

On macOS, PyTorch and LightGBM link separate OpenMP runtimes (libomp.dylib).
When pytest runs both test suites in the same process, limiting OpenMP to one
thread avoids thread-pool collisions without affecting standalone training runs.
"""
from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
