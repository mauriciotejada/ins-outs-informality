# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 1: harmonized monthly ENE person records, one parquet file per year.

Writes data/derived/ene_monthly/ene_YYYY.parquet; complete years already built are skipped.
Usage: uv run python scripts/01_build_ene.py [first_year last_year] [--force]
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from insouts import LAST_YEAR
from insouts.ene import build_month
from insouts.paths import ENE_MONTHLY

FIRST_YEAR = 2010  # INE's current release starts in January-March 2010


def build_year(year: int, force: bool = False) -> str:
    out = ENE_MONTHLY / f"ene_{year}.parquet"
    complete = out.exists() and pd.read_parquet(out, columns=["month"])["month"].nunique() == 12
    if complete and not force:
        return f"{year}: complete, skipped"  # a partial year is rebuilt, to add new months
    t0 = time.time()
    months = []
    for m in range(1, 13):
        d = build_month(year, m)
        if d is not None:
            months.append(d)
    if not months:
        return f"{year}: no data"
    df = pd.concat(months, ignore_index=True)
    df.to_parquet(out, index=False)
    n_by_month = df.groupby("month").size().to_dict()
    return f"{year}: {len(df):,} rows, months {sorted(n_by_month)} ({time.time() - t0:.0f}s)"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    first, last = (int(args[0]), int(args[1])) if args else (FIRST_YEAR, LAST_YEAR)
    ENE_MONTHLY.mkdir(parents=True, exist_ok=True)
    years = list(range(first, last + 1))
    with ProcessPoolExecutor(max_workers=4) as ex:
        for msg in ex.map(build_year, years, [force] * len(years)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
