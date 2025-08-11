"""Writer utilities for datasets and report outputs.

These functions encapsulate the specifics of writing dataframes and
models to disk, so that the rest of the codebase can remain clean.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

def write_table(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to a CSV file.

    Parameters
    ----------
    df: pd.DataFrame
        Data to write.
    path: str or Path
        Destination file.  Parent directories will be created if necessary.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
