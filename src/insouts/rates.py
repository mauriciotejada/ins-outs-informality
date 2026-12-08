# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Spell dating and exit hazards: from stocks and spell dates, and from matched pairs.

Equation (1) of the letter: n_k(t+h) - s_k(t+h) = exp(-h sigma_k) n_k(t). With d the months
between the spell's start month and the interview month, a spell that began after the
interview at t has d <= h-1, or d = h with probability one half: s_k = #{d <= h-1} + #{d = h}/2.
Jobs are dated by the start with the current employer or business, unemployment by the
start of the search.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import logm

STATES = ["F", "I", "S", "U", "N"]
EXIT_STATES = ["F", "I", "S", "U"]


def spell(df: pd.DataFrame, state: pd.Series, sfx: str = "") -> tuple[pd.Series, pd.Series]:
    """Spell length d (calendar months) and a lower bound for d when only the year is known.

    Employment states use job tenure (b17); unemployment uses search duration (e6).
    """
    is_u = state == "U"
    d = df[f"tenure_m{sfx}"].where(~is_u, df[f"search_m{sfx}"]).astype("Float64")
    y0 = df[f"start_year{sfx}"].where(~is_u, df[f"search_start_year{sfx}"]).astype("Float64")
    lower = (df[f"year{sfx}"] - y0) * 12 + df[f"month{sfx}"] - 12
    return d, lower


def short_spell(d: pd.Series, lower: pd.Series, h: int) -> pd.Series:
    """Weight of 'spell started after the interview h months earlier'; NaN if undeterminable."""
    dd = d.astype("float64")  # NA -> NaN; comparisons with NaN are False
    short = pd.Series(np.where(dd <= h - 1, 1.0, np.where(dd == h, 0.5, 0.0)), index=d.index)
    short[np.isnan(dd)] = np.nan
    old_by_year = np.isnan(dd) & (lower.astype("float64") >= h + 1)  # year alone shows it is old
    short[old_by_year] = 0.0
    return short


def panel_old(p: pd.DataFrame, h: int = 3) -> pd.Series:
    """Weight of 'the spell at t+h began before the interview at t' for matched pairs.

    As 1 - short_spell, except for spells that began in month t (d = h): old if the state is
    unchanged, or if the spell held at t also began in month t on the same clock (job tenure for
    F/I/S, search for U); new otherwise.
    """
    d3, lower3 = spell(p, p["state_3"], "_3")
    d0, _ = spell(p, p["state_0"], "_0")
    old = 1.0 - short_spell(d3, lower3, h)
    dd3, dd0 = d3.astype("float64"), d0.astype("float64")
    edge = (dd3 == h).to_numpy()
    same_state = (p["state_0"] == p["state_3"]).to_numpy()
    same_clock = (((p["state_0"] == "U") == (p["state_3"] == "U")) & (p["state_0"] != "N")).to_numpy()
    known0 = (~np.isnan(dd0) & (p["state_0"] != "N")).to_numpy()
    zero0 = (dd0 == 0).to_numpy()
    mover = edge & ~same_state
    old[edge & same_state] = 1.0
    old[mover & same_clock & zero0] = 1.0
    old[mover & ((known0 & ~zero0) | ~same_clock)] = 0.0
    return old


def population_growth(df: pd.DataFrame) -> pd.Series:
    """Monthly growth of the 15+ population by year, from the expansion factors.

    A month's population is the total of its source file (pop_file, a rolling quarter), whose
    factors INE calibrates to the population projections. The month's own records carry the
    quarterly factors too, but their share of the quarter's interviews is not a stable third:
    three times their total ranges from 10.3 to 17.8 million in 2020.
    """
    pop = df.groupby(["year", "month"])["pop_file"].first().groupby("year").mean()
    g = np.log(pop / pop.shift(1)) / 12
    return g.bfill()


def fill_weighted_mean(x: pd.Series, w: pd.Series, by: list[pd.Series]) -> pd.Series:
    """Fill missing x with the weighted mean of the known x in its group (by), which leaves the
    weighted group mean of x as if the missing were dropped."""
    known = x.notna()
    num = (x.where(known, 0.0) * w).groupby(by).transform("sum")
    den = w.where(known, 0.0).groupby(by).transform("sum")
    return x.fillna(num / den)


def cross_section_rates(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Monthly exit hazards lambda_k from stocks and short-spell stocks over an h-month window."""
    d = df[df["state"].isin(STATES)].copy()
    tot = d.groupby("tm")["weight"].sum()
    sh = d.groupby(["tm", "state"])["weight"].sum().unstack().div(tot, axis=0)

    dur, lower = spell(d, d["state"])
    d["short"] = short_spell(dur, lower, h)
    e = d[d["state"].isin(EXIT_STATES) & d["short"].notna()]
    frac_short = (e["weight"] * e["short"]).groupby([e["tm"], e["state"]]).sum() \
        / e.groupby(["tm", "state"])["weight"].sum()
    ss = sh[EXIT_STATES] * frac_short.unstack()[EXIT_STATES]  # undeterminable: missing at random

    g = population_growth(d)
    rows = {}
    for tm in sh.index:
        if tm + h not in sh.index:
            continue
        surv = (sh.loc[tm + h, EXIT_STATES] - ss.loc[tm + h, EXIT_STATES]) / sh.loc[tm, EXIT_STATES]
        rows[tm] = -np.log(surv.astype(float)) / h - g.get(tm // 12, 0.0)
    res = pd.DataFrame(rows).T
    res.columns = [f"cs{h}_{k}" for k in res.columns]
    res.index.name = "tm"
    return res


def panel_rates(panel: pd.DataFrame) -> pd.DataFrame:
    """Exit measures from matched t -> t+3 pairs (weights at t), as in Table F.1.

    job_exit_k    -(1/3) log of the share of k at t in k at t+3 in the same spell
    state_exit_k  -Q_kk, Q = logm(P) / 3
    inplace_k     arrivals in k within a spell, relative to n_k(t)
    newjob_same_k share of k at t in k at t+3 in a new spell
    P_stay_k      P_kk, for the bound of Proposition 1(c)
    """
    p = panel[panel["state_0"].isin(STATES) & panel["state_3"].isin(STATES)].copy()
    p["old"] = panel_old(p, 3)
    p.loc[p["state_3"] == "N", "old"] = 0.0  # irrelevant for N
    # Undeterminable spells: impute the mean within (month, origin, destination).
    cell = p.groupby(["tm_0", "state_0", "state_3"])["old"].transform("mean")
    p["old"] = p["old"].fillna(cell).fillna(p.groupby(["state_0", "state_3"])["old"].transform("mean"))

    rows = []
    for tm, g in p.groupby("tm_0"):
        w = g["weight_0"]
        r = {"tm": tm, "n_matched": len(g)}
        P = pd.crosstab(g["state_0"], g["state_3"], values=w, aggfunc="sum").reindex(
            index=STATES, columns=STATES).fillna(0.0)
        P = P.div(P.sum(axis=1), axis=0)
        try:
            Q = np.real(logm(P.values)) / 3
            r["embeddable"] = bool(np.all(Q[~np.eye(len(STATES), dtype=bool)] > -1e-3))
        except Exception:
            Q, r["embeddable"] = np.full((len(STATES),) * 2, np.nan), False
        for i, k in enumerate(STATES):
            if k not in EXIT_STATES:
                continue
            k0, k3 = g["state_0"] == k, g["state_3"] == k
            n0 = w[k0].sum()
            r[f"job_exit_{k}"] = -np.log((w * g["old"])[k0 & k3].sum() / n0) / 3
            r[f"state_exit_{k}"] = -Q[i, i]
            r[f"inplace_{k}"] = (w * g["old"])[~k0 & k3].sum() / n0
            r[f"newjob_same_{k}"] = (w * (1 - g["old"]))[k0 & k3].sum() / n0
            r[f"P_stay_{k}"] = P.loc[k, k]
        rows.append(r)
    return pd.DataFrame(rows).set_index("tm")


def tm_to_date(tm) -> pd.DatetimeIndex:
    tm = np.asarray(tm, dtype=int)
    return pd.DatetimeIndex(pd.to_datetime({"year": tm // 12, "month": tm % 12 + 1, "day": 15}))
