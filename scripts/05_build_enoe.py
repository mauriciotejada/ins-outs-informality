# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 5: harmonized ENOE person records (Mexico), one parquet file per quarter.

Writes data/derived/enoe_quarterly/enoe_YYYYqQ.parquet; quarters already built are skipped.
Usage: uv run python scripts/05_build_enoe.py [first_year last_year] [--force]
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

from insouts import LAST_YEAR
from insouts.enoe import build_quarter
from insouts.paths import ENOE_QUARTERLY


def build(args: tuple[int, int, bool]) -> str:
    year, q, force = args
    out = ENOE_QUARTERLY / f"enoe_{year}q{q}.parquet"
    if out.exists() and not force:
        return f"{year}q{q}: exists, skipped"
    t0 = time.time()
    df = build_quarter(year, q)
    if df is None:
        return f"{year}q{q}: no data"
    df.to_parquet(out, index=False)
    st = df["state"].value_counts(normalize=True).round(3).to_dict()
    return (f"{year}q{q}: {len(df):,} rows, ext={bool(df['ext'].iloc[0])}, "
            f"months {sorted(df['tm'].unique() % 12 + 1)}, {st} ({time.time() - t0:.0f}s)")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    first, last = (int(args[0]), int(args[1])) if args else (2005, LAST_YEAR)
    ENOE_QUARTERLY.mkdir(parents=True, exist_ok=True)
    jobs = [(y, q, force) for y in range(first, last + 1) for q in range(1, 5)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for msg in ex.map(build, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
