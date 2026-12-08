# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Locations of the raw microdata, the derived data and the outputs.

The raw ENE and ENOE files are read from data/raw/ene and data/raw/enoe, or from the folders
named by the environment variables ENE_RAW and ENOE_RAW. Output folders are created on import.
"""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

ENE_RAW = Path(os.environ.get("ENE_RAW", PROJECT / "data" / "raw" / "ene")).expanduser()
ENOE_RAW = Path(os.environ.get("ENOE_RAW", PROJECT / "data" / "raw" / "enoe")).expanduser()

DERIVED = PROJECT / "data" / "derived"
ENE_MONTHLY = DERIVED / "ene_monthly"
ENOE_QUARTERLY = DERIVED / "enoe_quarterly"
FIGURES = PROJECT / "output" / "figures"
TABLES = PROJECT / "output" / "tables"

for _d in (DERIVED, FIGURES, TABLES):
    _d.mkdir(parents=True, exist_ok=True)
