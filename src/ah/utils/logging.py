"""Logging configuration for the blowout model.

Defines a simple helper to initialise a consistent logging format across
the project.  You can call `setup_logging()` at the entry point of
your scripts to ensure that log messages include timestamps and log
levels.
"""

import logging
from typing import Optional

def setup_logging(level: int = logging.INFO, handler: Optional[logging.Handler] = None) -> None:
    """Configure the root logger.

    Parameters
    ----------
    level : int
        Logging level (e.g. logging.INFO, logging.DEBUG).
    handler : logging.Handler, optional
        Custom handler.  If None, a StreamHandler to stdout will be used.
    """
    root = logging.getLogger()
    if root.handlers:
        # Already configured
        return
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    h = handler or logging.StreamHandler()
    h.setFormatter(fmt)
    root.setLevel(level)
    root.addHandler(h)
