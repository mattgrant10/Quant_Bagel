"""Configuration loading utilities.

This module centralises loading and merging of YAML configuration files.
You can extend it to support environment variable overrides or command
line flags.  Currently it simply reads a YAML file into a dictionary.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Dict

def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
