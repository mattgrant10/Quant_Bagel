"""Reader utilities for datasets used in the blowout model.

These helper functions centralise the logic for loading parquet files and
validating them against the pydantic schemas defined in `ah.io.schema`.
"""

from __future__ import annotations

from typing import List
from pathlib import Path
import pandas as pd
from pydantic import ValidationError

from .schema import MatchRecord

def load_matches(path: str | Path) -> List[MatchRecord]:
    df = pd.read_parquet(path)
    matches: List[MatchRecord] = []
    for _, row in df.iterrows():
        try:
            matches.append(MatchRecord(**row.to_dict()))
        except ValidationError as e:
            raise ValueError(f"Invalid record in {path}: {e}")
    return matches
