# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 7, 2026

"""Step 15: panel flows of Donovan, Lu and Schoellman (2023, DLS) against spell dates.

DLS measure quarterly transition probabilities from reported states. For each transition into
a dated state, this script splits the movers by whether the spell they report at the second
interview began before the first one (an old spell: the same job or business, by the
respondent's own dating) or after it (a new spell). It writes, for Chile and Mexico:

1. Quarterly transitions (weights at t), for ages 16-65 as in DLS and for the letter's
   population, ages 15 and over: the panel probability, the probability counting only movers in a new spell, and the share of
   movers in an old spell. Includes DLS's relative wage work-finding rate (U->W over S->W,
   their Figure VI and Table VI) both ways. Samples of Table 1: in the ENE, second interview
   in or before 2019; in the ENOE, fourth to first quarter, second interview in 2010-2020 (only
   the first-quarter questionnaire dates jobs).
2. Three-quarter paths (DLS Figures IV and V): among a->b movers, the state at t+6, for all
   movers and separately for movers in a new and an old spell at t+3. Uses the triples of
   script 09 (ages 15 and over), second interview in or before 2019.
3. Temporary self-employment (DLS Table VII): among workers reported W -> S -> W, the share
   whose wage job at t+6 began before t and the share whose business at t+3 began before t,
   against W -> W -> W; and, for W -> U -> W and W -> N -> W, the share whose job at t+6 began
   before t.
4. The age of the old spells reported at t+3 by movers, for the same two age groups.

W pools formal and informal wage work (F and I). Not a replication of DLS: no urban
restriction, no attrition reweighting, no seasonal adjustment, and the letter's states
(unpaid family workers are I here; DLS count them as self-employed above 15 hours).

Reads data/derived/{panel_t_t3,enoe_panel_q}.parquet (scripts 02 and 06) and uses the triples
of script 09. Writes output/tables/dls_{flows,paths,wsw,spell_age}.csv.
Usage: uv run python scripts/15_dls_compare.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from insouts.paths import DERIVED, TABLES
from insouts.rates import panel_old, spell, tm_to_date

STATES = ["F", "I", "S", "U", "N"]
LAST_YEAR = 2019
MEX_YEARS = (2010, 2020)  # second interview in the first quarter, as in Table 1
AGES = {"15+": (15, 200), "16-65": (16, 65)}


def script(name: str):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def wmean(x: pd.Series, w: pd.Series) -> float:
    w = w.astype("float64")
    return float((x.astype("float64") * w).sum() / w.sum()) if len(w) else np.nan


# ------------------------------------------------------------------ quarterly transitions

def pairs(country: str) -> pd.DataFrame:
    """Matched t -> t+3 pairs on the windows of Table 1, all ages (15 and over)."""
    if country == "Chile":
        p = pd.read_parquet(DERIVED / "panel_t_t3.parquet")
        p = p[p["year_3"] <= LAST_YEAR]
    else:
        p = pd.read_parquet(DERIVED / "enoe_panel_q.parquet")
        q1 = (p["svy_q_3"] == 1) & p["ext_3"].astype(bool)
        p = p[q1 & p["svy_year_3"].between(*MEX_YEARS)]
    p = p[p["state_0"].isin(STATES) & p["state_3"].isin(STATES)]
    p = p.copy()
    p["old"] = panel_old(p, 3).astype("float64")
    for c in ("state_0", "state_3"):
        p[c] = p[c].astype(object)
    p["w"] = p["weight_0"].astype("float64")
    p["g0"] = p["state_0"].replace({"F": "W", "I": "W"})
    p["g3"] = p["state_3"].replace({"F": "W", "I": "W"})
    return p


FLOWS = [("U", "W"), ("N", "W"), ("U", "S"), ("N", "S"), ("S", "W"), ("W", "S")]
EXITS = [("S", "U"), ("S", "N"), ("W", "U"), ("W", "N"), ("F", "UN"), ("I", "UN"), ("W", "UN")]


def flows(p: pd.DataFrame, country: str, ages: str) -> list[dict]:
    rows = []
    for a, b in FLOWS:
        orig = p[p["g0"] == a]
        move = orig["g3"] == b
        dated = ~(move & orig["old"].isna())  # drop movers whose spell cannot be dated
        o = orig[dated]
        mv = o[o["g3"] == b]
        rows.append(dict(country=country, ages=ages, flow=f"{a}->{b}",
                         panel=wmean(o["g3"] == b, o["w"]),
                         new_spell=wmean((o["g3"] == b) * (1 - o["old"].fillna(0)), o["w"]),
                         share_old=wmean(mv["old"], mv["w"]), n_movers=len(mv)))
    for a, b in EXITS:
        col = "state_0" if a in ("F", "I") else "g0"
        orig = p[p[col] == a]
        dest = orig["state_3"].isin(["U", "N"]) if b == "UN" else orig["g3"] == b
        rows.append(dict(country=country, ages=ages, flow=f"{a}->{b}", panel=wmean(dest, orig["w"]),
                         n_movers=int(dest.sum())))
    r = {x["flow"]: x for x in rows}
    for src, lab in (("U", "U/S"), ("N", "N/S")):
        rows.append(dict(country=country, ages=ages, flow=f"relative wage work-finding {lab}",
                         panel=r[f"{src}->W"]["panel"] / r["S->W"]["panel"],
                         new_spell=r[f"{src}->W"]["new_spell"] / r["S->W"]["new_spell"]))
    return rows


def spell_age(p: pd.DataFrame, country: str, ages: str) -> list[dict]:
    """Age at t+3 of the old spells reported by movers, in months.

    A start dated by its year only counts as over 12 months when its lower bound is (always so
    in the ENOE, which records the month for starts in the current or previous year).
    """
    d, lower = spell(p, p["state_3"], "_3")
    d, lower = d.astype("float64"), lower.astype("float64")
    rows = []
    for a, b in [("N", "S"), ("U", "S"), ("W", "S"), ("S", "W"), ("N", "W"), ("U", "W"), ("S", "S")]:
        m = (p["g0"] == a) & (p["g3"] == b) & (p["old"] == 1)
        dm, lm, w = d[m], lower[m], p.loc[m, "w"]
        known = dm.notna()
        med = np.nan
        if known.any():
            o = np.argsort(dm[known].to_numpy())
            cw = np.cumsum(w[known].to_numpy()[o]) / w[known].sum()
            med = float(dm[known].to_numpy()[o][np.searchsorted(cw, 0.5)])
        rows.append(dict(country=country, ages=ages, flow=f"{a}->{b}", n=int(m.sum()),
                         share_over_12m=wmean((dm > 12) | (dm.isna() & (lm > 12)), w),
                         share_year_only=wmean(dm.isna(), w),
                         median_months_if_month_known=med,
                         median_lower_bound_year_only=float(np.nanmedian(lower[m & d.isna()]))
                         if (m & d.isna()).any() else np.nan))
    return rows


# ------------------------------------------------------------------ three-quarter paths

def triples(country: str, s09) -> pd.DataFrame:
    if country == "Chile":
        t = s09.triples_chile()
        t = t[tm_to_date(t["tm"]).year <= LAST_YEAR]
    else:
        t = s09.triples_mexico()
        t = t[t["my"] <= LAST_YEAR]
    for c in ("s0", "s3", "s6"):
        t[c] = t[c].astype(object)
    for c in ("w", "old03", "old06"):
        t[c] = t[c].astype("float64")
    t["ext3"], t["ext6"] = t["ext3"].astype(bool), t["ext6"].astype(bool)
    t = t[t["s0"].isin(STATES) & t["s3"].isin(STATES) & t["s6"].isin(STATES)].copy()
    for c in ("0", "3", "6"):
        t[f"g{c}"] = t[f"s{c}"].replace({"F": "W", "I": "W"})
    return t


def paths(t: pd.DataFrame, country: str) -> list[dict]:
    rows = []
    for a, b in [("U", "S"), ("N", "S"), ("S", "W"), ("U", "W"), ("N", "W")]:
        mv = t[(t["g0"] == a) & (t["g3"] == b) & t["ext3"] & t["old03"].notna()]
        for lab, sub in (("all", mv), ("new spell", mv[mv["old03"] == 0]),
                         ("old spell", mv[mv["old03"] == 1])):
            r = dict(country=country, path=f"{a},{b}", group=lab, n=len(sub),
                     share_old=wmean(sub["old03"], sub["w"]) if lab == "all" else np.nan)
            for d in ("U", "N", "S", "W"):
                r[f"to_{d}"] = wmean(sub["g6"] == d, sub["w"])
            rows.append(r)
    return rows


def wsw(t: pd.DataFrame, country: str) -> list[dict]:
    def old06(m):
        s = t[m & t["ext6"] & t["old06"].notna()]
        return wmean(s["old06"], s["w"]), len(s)

    rows = []
    for mid in ("S", "W", "U", "N"):
        m = (t["g0"] == "W") & (t["g3"] == mid) & (t["g6"] == "W")
        share6, n6 = old06(m)
        r = dict(country=country, path=f"W-{mid}-W", job_t6_began_before_t=share6, n6=n6)
        if mid == "S":
            s = t[m & t["ext3"] & t["old03"].notna()]
            r["business_t3_began_before_t"], r["n3"] = wmean(s["old03"], s["w"]), len(s)
        rows.append(r)
    return rows


def main() -> None:
    s09 = script("09_roundtrips.py")
    f, a, pth, ws = [], [], [], []
    for country in ("Chile", "Mexico"):
        p = pairs(country)
        for ages, (lo, hi) in AGES.items():
            sub = p[p["age_0"].between(lo, hi)]
            f += flows(sub, country, ages)
            a += spell_age(sub, country, ages)
        del p, sub
        t = triples(country, s09)
        pth += paths(t, country)
        ws += wsw(t, country)
        del t
    out = {"dls_flows": f, "dls_spell_age": a, "dls_paths": pth, "dls_wsw": ws}
    pd.set_option("display.width", 200)
    for name, rows in out.items():
        df = pd.DataFrame(rows)
        df.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"\n{name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
