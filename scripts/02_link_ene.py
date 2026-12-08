# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 2: link each ENE respondent in month t to the same person in month t+3.

Keys: idrph, or household identifier and line number, whichever links more people that month,
from 2012; a match needs the same sex and an age change of -1 to +2 years.
Writes data/derived/panel_t_t3.parquet and output/tables/panel_match_rates.csv.
"""

import pandas as pd

from insouts.data import load_monthly
from insouts.paths import DERIVED, TABLES

KEEP = ["tm", "year", "month", "idrph", "hid", "hogar", "nro_linea", "sex", "age", "lf", "cat",
        "state", "pension", "tenure_m", "start_year", "search_m", "search_start_year",
        "since_lastjob_m", "weight"]


def _link_on(a: pd.DataFrame, b: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    a, b = a.dropna(subset=key), b.dropna(subset=key)
    a = a.drop_duplicates(subset=key, keep=False)
    b = b.drop_duplicates(subset=key, keep=False)
    other = [k for k in ["idrph", "hid", "hogar", "nro_linea"] if k not in key]
    m = a.merge(b.drop(columns=other), on=key, suffixes=("_0", "_3"))
    for k in key:  # keep both-wave naming consistent across keys
        m[f"{k}_3"] = m[k]
    m = m.rename(columns={k: f"{k}_0" for k in key})
    ok = (m["sex_0"] == m["sex_3"]) & (m["age_3"] - m["age_0"]).between(-1, 2)
    return m[ok]


def link(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Link on idrph and on household id + line number; keep the key with more matches.

    Identifiers are recoded around December 2019 and in late 2020, so some months do not link.
    """
    best, best_key = None, ""
    for key in (["idrph"], ["hid", "hogar", "nro_linea"]):
        m = _link_on(a, b, key)
        if best is None or len(m) > len(best):
            best, best_key = m, "+".join(key)
    return best, best_key


def main() -> None:
    df = load_monthly(first_year=2012)[KEEP]
    by_tm = {tm: g for tm, g in df.groupby("tm")}
    pairs, rates = [], []
    for tm in sorted(by_tm):
        if tm + 3 not in by_tm:
            continue
        a, b = by_tm[tm], by_tm[tm + 3]
        m, key = link(a, b)
        y, mo = divmod(tm, 12)
        rates.append({"year": y, "month": mo + 1, "key": key, "n_t": len(a),
                      "matched": len(m), "match_rate": len(m) / len(a)})
        pairs.append(m)
    panel = pd.concat(pairs, ignore_index=True)
    panel.to_parquet(DERIVED / "panel_t_t3.parquet", index=False)
    rates = pd.DataFrame(rates)
    TABLES.mkdir(parents=True, exist_ok=True)
    rates.to_csv(TABLES / "panel_match_rates.csv", index=False)
    print(f"matched pairs: {len(panel):,}")
    print(rates.groupby("year")[["match_rate"]].agg(["mean", "min", "max"]).round(3).to_string())
    print(rates.groupby("key").size())


if __name__ == "__main__":
    main()
