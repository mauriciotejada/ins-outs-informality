# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Load the harmonized monthly ENE data and list the harmonized ENOE quarters, to LAST_YEAR."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import LAST_YEAR
from .ene import assign_state
from .paths import ENE_MONTHLY, ENOE_QUARTERLY


def month_index(year, month):
    """Absolute month number (year * 12 + month - 1)."""
    return year * 12 + month - 1


def enoe_files(quarter: str = "*") -> list[Path]:
    """Harmonized ENOE quarter files to LAST_YEAR (quarter="1": first quarters only)."""
    files = sorted(ENOE_QUARTERLY.glob(f"enoe_*q{quarter}.parquet"))
    return [f for f in files if int(f.stem[5:9]) <= LAST_YEAR]


def load_monthly(first_year: int = 2010, last_year: int = LAST_YEAR, min_age: int = 15,
                 **state_kw) -> pd.DataFrame:
    files = sorted(ENE_MONTHLY.glob("ene_*.parquet"))
    files = [f for f in files if first_year <= int(f.stem.split("_")[1]) <= last_year]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df["age"] >= min_age].reset_index(drop=True)
    df["tm"] = month_index(df["year"].astype(int), df["month"].astype(int))
    df["state"] = assign_state(df, **state_kw)
    return df
