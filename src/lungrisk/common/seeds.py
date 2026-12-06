"""Seed every random number generator the project uses.

Call :func:`set_global_seed` once at the start of every run (``tracking.start_run``
does it for you). Pass explicit ``seed`` / ``random_state`` arguments to library
calls as well; the global seed is a safety net, not a substitute.
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np


def set_global_seed(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy and, if this process has already imported it, PyTorch.

    torch is never imported here: loading it into a tabular (XGBoost) process puts two
    OpenMP runtimes in one process, which segfaults on macOS (see CLAUDE.md). CT code
    imports torch at module level, before ``start_run``, so it is always seeded.

    Args:
        seed: Non-negative integer seed.
        deterministic_torch: Also force deterministic cuDNN kernels. This is slower on
            GPU but makes CT training runs repeatable. For stricter guarantees, also call
            ``torch.use_deterministic_algorithms(True)`` or ``monai.utils.set_determinism``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    random.seed(seed)
    # Legacy global NumPy RNG: still used implicitly by some third-party libraries.
    np.random.seed(seed)  # noqa: NPY002
    # Only affects hashing in subprocesses (e.g. DataLoader workers), not this process.
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch = sys.modules.get("torch")
    if torch is None:  # this process does not use torch (tabular stages)
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # no-op without CUDA
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_rng(seed: int) -> np.random.Generator:
    """Return a fresh, independent NumPy ``Generator``. Prefer this over global state."""
    return np.random.default_rng(seed)
