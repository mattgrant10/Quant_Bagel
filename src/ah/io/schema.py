"""Data schema definitions for IO routines.

This module defines simple pydantic models that describe the expected
structure of processed datasets.  When loading data from external sources
you can validate against these schemas to ensure that all required
fields are present and correctly typed.
"""

from __future__ import annotations

from typing import List
from pydantic import BaseModel

class MatchRecord(BaseModel):
    match_id: str
    s1: int
    xA: List[List[float]]
    xB: List[List[float]]
    z: List[List[int]]
    s: List[List[float]]
    wA: List[List[float]]
    wB: List[List[float]]
    beta: List[float]
    is_blowout: int | None = None
