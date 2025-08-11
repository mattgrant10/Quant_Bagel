"""Acceleration backends for the blowout model.

This package contains modules that interface with hardware accelerators or
alternative language implementations.  Currently it includes a helper to
select between CPU and Metal (MPS) devices for PyTorch and stubs for a
possible Rust implementation of key kernels.
"""

from .torch_mps import pick_device

__all__ = ["pick_device"]
