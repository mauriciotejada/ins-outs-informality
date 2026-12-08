# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 6: link ENOE respondents across interviews (Mexico).

Persons are linked on the dwelling, household and line identifiers with the visit number
advancing by the number of quarters, the same sex and an age change of -1 to +2 years (0 to +2
over four quarters). Columns are suffixed _0 and _3 for the two interviews.
Writes data/derived/enoe_panel_{q,y,h6}.parquet (one, four and two quarters apart; the last
links 2020Q1 to 2020Q3 across the missing 2020Q2) and output/tables/enoe_match_rates.csv.
"""

import pandas as pd

from insouts import LAST_YEAR
from insouts.enoe import PERSON
from insouts.paths import DERIVED, ENOE_QUARTERLY, TABLES

KEEP = PERSON + ["tm", "year", "month", "svy_year", "svy_q", "n_ent", "sex", "age", "lf", "cat",
                 "seg_soc", "state", "tenure_m", "start_year", "search_m", "search_start_year",
                 "weight", "ext"]


def load(y: int, q: int) -> pd.DataFrame | None:
    f = ENOE_QUARTERLY / f"enoe_{y}q{q}.parquet"
    return pd.read_parquet(f, columns=KEEP) if f.exists() and y <= LAST_YEAR else None


def shift(y: int, q: int, k: int) -> tuple[int, int]:
    i = y * 4 + q - 1 + k
    return i // 4, i % 4 + 1


DWELLING = ["cd_a", "ent", "con", "v_sel"]


def eligible(a: pd.DataFrame, b: pd.DataFrame, lag_q: int) -> pd.Series:
    """People whose dwelling is due an interview lag_q quarters later: up to its fifth visit in
    the standard rotation; beyond it (2020-2021, when INEGI kept some dwellings longer), only if
    the dwelling was interviewed again, since the rest of its rotation group left the sample."""
    nxt = a["n_ent"] + lag_q
    due = a["n_ent"].isin(set(b["n_ent"].dropna().astype(int) - lag_q))
    kept = pd.MultiIndex.from_frame(a[DWELLING].assign(n_ent=nxt)).isin(
        pd.MultiIndex.from_frame(b[DWELLING + ["n_ent"]]))
    standard = (nxt <= 5).fillna(False).to_numpy(dtype=bool)
    return due & (standard | kept)


def link(a: pd.DataFrame, b: pd.DataFrame, lag_q: int) -> pd.DataFrame:
    a = a[eligible(a, b, lag_q)].drop_duplicates(subset=PERSON, keep=False)
    b = b.drop_duplicates(subset=PERSON, keep=False)
    m = a.merge(b, on=PERSON, suffixes=("_0", "_3"))
    age_lo = -1 if lag_q < 4 else 0
    ok = ((m["n_ent_3"] == m["n_ent_0"] + lag_q) & (m["sex_0"] == m["sex_3"])
          & (m["age_3"] - m["age_0"]).between(age_lo, 2))
    return m[ok]


def main() -> None:
    quarters = [(y, q) for y in range(2005, LAST_YEAR + 1) for q in range(1, 5)]
    cache: dict[tuple[int, int], pd.DataFrame | None] = {}

    def get(yq):
        if yq not in cache:
            cache[yq] = load(*yq)
        return cache[yq]

    out = {1: [], 4: [], 2: []}
    rates = []
    for yq in quarters:
        a = get(yq)
        if a is None:
            continue
        for lag in (1, 4, 2):
            b = get(shift(*yq, lag))
            if b is None:
                continue
            m = link(a, b, lag)
            elig = eligible(a, b, lag).sum()
            rates.append({"year": yq[0], "q": yq[1], "lag_q": lag, "eligible": elig,
                          "matched": len(m), "match_rate": len(m) / elig,
                          "tm_gap_mode": int((m["tm_3"] - m["tm_0"]).mode().iloc[0]),
                          "tm_gap_share": float(((m["tm_3"] - m["tm_0"]) == 3 * lag).mean())})
            out[lag].append(m)
        cache.pop(shift(*yq, -4), None)  # keep memory bounded
    for lag, name in ((1, "q"), (4, "y"), (2, "h6")):
        p = pd.concat(out[lag], ignore_index=True)
        p.to_parquet(DERIVED / f"enoe_panel_{name}.parquet", index=False)
        print(f"{name}: {len(p):,} matched pairs")
    r = pd.DataFrame(rates)
    r.to_csv(TABLES / "enoe_match_rates.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.groupby(["lag_q", "year"])[["match_rate", "tm_gap_share"]].mean().unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
