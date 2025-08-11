"""Simple timing utilities.

Provides a context manager for measuring execution time of code blocks.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

@contextmanager
def time_block(name: str) -> Iterator[None]:
    """Context manager that logs the elapsed time for a code block.

    Parameters
    ----------
    name : str
        Description of the timed block.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        print(f"{name} took {end - start:.4f} seconds")
