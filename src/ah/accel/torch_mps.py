"""Device selection helper for PyTorch.

This module encapsulates the logic for choosing an appropriate torch device
given the user's configuration.  When the configuration specifies
``"mps"`` and a compatible GPU is available, the MPS device will be used;
otherwise the CPU is selected.
"""

from __future__ import annotations

import torch

def pick_device(cfg_device: str) -> str:
    """Return the device string to use for computations.

    Parameters
    ----------
    cfg_device : str
        Desired device from the configuration (``"cpu"``, ``"mps"`` or ``"rust"``).

    Returns
    -------
    str
        Actual device string to use.  If the requested device is ``"mps"``
        but no MPS backend is available, ``"cpu"`` is returned.
    """
    if cfg_device == "mps" and torch.backends.mps.is_available():
        return "mps"
    # In future, you could add support for a Rust backend by checking cfg_device == "rust"
    return "cpu"
