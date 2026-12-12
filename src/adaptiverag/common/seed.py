"""Reproducible seeding for the libraries that happen to be installed.

NumPy and PyTorch are seeded when importable. Phase 1 tests do not require
those packages to be installed yet.
"""

from __future__ import annotations

import random


def set_global_seed(seed: int) -> None:
    """Seed the Python random module and any installed numeric libraries.

    Args:
        seed: Non-negative integer stored in the experiment configuration.

    Raises:
        ValueError: ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        np = None
    else:
        np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
