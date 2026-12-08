# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 7: hazards and inflows in Mexico, from spell dates and from the panel, by window.

Spell dates: sigma_k (calendar-corrected, net of population growth) and c_k for windows of
h = 3 (fourth to first quarter) and h = 12 (first quarter to first quarter) for F, I and S,
and h = 3 every month for U. Panel: q_k and inflows from Q = logm(P)/h for pairs 3, 12 and 6
months apart, and rho_k where the second interview dates jobs.
Writes output/tables/mexico_windows.csv (one row per window) and mexico_stocks.csv.
"""

import numpy as np
import pandas as pd
from scipy.linalg import logm

from insouts.data import enoe_files
from insouts.estimators import inflow_volume, panel_estimator, shimer
from insouts.paths import DERIVED, TABLES
from insouts.rates import STATES, fill_weighted_mean, panel_old, short_spell, spell

K4 = ["F", "I", "S", "U"]
KE = ["F", "I", "S"]
N_IDX = STATES.index("N")
COLS = ["tm", "year", "month", "state", "weight", "ext", "tenure_m", "start_year", "search_m",
        "search_start_year"]


def load() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f, columns=COLS) for f in enoe_files()], ignore_index=True)
    d = d[d["state"].isin(STATES)].reset_index(drop=True)
    d["tm"] = d["tm"].astype(int)
    return d


def growth(d: pd.DataFrame) -> pd.Series:
    """Monthly growth of the 15+ population by year (monthly subsamples carry quarterly factors)."""
    pop = d.groupby("tm")["weight"].sum().mul(3)
    pop = pop.groupby(pop.index // 12).mean()
    return (np.log(pop / pop.shift(1)) / 12).bfill()


def stocks(d: pd.DataFrame) -> pd.DataFrame:
    w = d.groupby(["tm", "state"])["weight"].sum().unstack()[STATES]
    return w.div(w.sum(axis=1), axis=0)


def short_share(d: pd.DataFrame, h: int, tot: pd.Series) -> pd.DataFrame:
    """s_k(T; h): share of the population in k at T whose spell began after T - h.

    tot is the total weight of the 15+ population by month (d may be a subset of records)."""
    dur, lower = spell(d, d["state"])
    sh = short_spell(dur, lower, h).astype("float64")
    sh[d["state"] == "N"] = np.nan
    known = sh.groupby([d["tm"], d["state"]]).count().unstack()
    sh = fill_weighted_mean(sh, d["weight"], [d["tm"], d["state"]])
    s = (d["weight"] * sh).groupby([d["tm"], d["state"]]).sum(min_count=1).unstack().div(tot, axis=0)
    return s.reindex(columns=K4).where(known.reindex(columns=K4).fillna(0) > 0)


def cross_section(n: pd.DataFrame, s: pd.DataFrame, g: pd.Series, h: int) -> pd.DataFrame:
    rows = []
    for T in s.index:
        if T - h not in n.index:
            continue
        r = {"T": T, "h": h}
        for k in K4:
            n0, n1, s1 = n.loc[T - h, k], n.loc[T, k], s.loc[T, k]
            if not np.isfinite(s1):
                continue
            gg = g.get((T - h) // 12, 0.0)
            raw = -np.log((n1 - s1) / n0) / h - gg
            sig = float(shimer(np.ones(1), np.exp(-h * np.array([raw])), np.zeros(1), h, calendar=True)[0])
            r[f"sig_{k}"], r[f"c_{k}"], r[f"s_{k}"] = sig, float(inflow_volume(s1, sig, h)), s1
        rows.append(r)
    return pd.DataFrame(rows)


def panel(p: pd.DataFrame, n: pd.DataFrame, h: int) -> pd.DataFrame:
    """Panel measures by window, indexed by the end month T = tm_0 + h."""
    p = p[p["state_0"].isin(STATES) & p["state_3"].isin(STATES)].copy()
    p["tm_0"] = p["tm_0"].astype(int)
    dated = p["ext_3"].astype(bool)
    p["old"] = np.nan
    if dated.any():
        q = p[dated]
        old = panel_old(q, h)
        old[q["state_3"] == "N"] = 1.0
        p.loc[dated, "old"] = old
        p.loc[dated, "old"] = p.loc[dated, "old"].fillna(
            p[dated].groupby(["tm_0", "state_0", "state_3"])["old"].transform("mean"))
        p.loc[dated, "old"] = p.loc[dated, "old"].fillna(
            p[dated].groupby(["state_0", "state_3"])["old"].transform("mean"))
    rows = []
    for tm, g in p.groupby("tm_0"):
        if tm not in n.index:
            continue
        P = pd.crosstab(g["state_0"], g["state_3"], values=g["weight_0"], aggfunc="sum") \
            .reindex(index=STATES, columns=STATES).fillna(0.0).to_numpy()
        r = {"T": tm + h, "h": h, "n_pairs": len(g)}
        nn = n.loc[tm, STATES].to_numpy(float)
        Pn = P / P.sum(1, keepdims=True)
        if g["ext_3"].iloc[0]:
            Po = pd.crosstab(g["state_0"], g["state_3"], values=g["weight_0"] * g["old"],
                             aggfunc="sum").reindex(index=STATES, columns=STATES).fillna(0.0).to_numpy()
            _, rho, _, Q = panel_estimator(P, Po, h, undated=(N_IDX,))
            for i, k in enumerate(STATES):
                if k in K4:
                    r[f"rho_{k}"] = max(rho[i], 0.0)
                    r[f"stay_new_{k}"] = 1 - Po[i, i] / P[i, i] if P[i, i] > 0 else np.nan
                    others = [j for j in range(len(STATES)) if j != i]
                    r[f"inplace_{k}"] = Po[others, i].sum() / P[i].sum()
                    r[f"Ro_{k}"] = Po[i, i] / P[i].sum()
        else:
            Q = np.real(logm(Pn)) / h
        off = np.clip(np.real(Q), 0.0, None)
        np.fill_diagonal(off, 0.0)
        for i, k in enumerate(STATES):
            if k in K4:
                r[f"q_{k}"], r[f"in_{k}"] = off[i].sum(), nn @ off[:, i]
                r[f"Pstay_{k}"] = Pn[i, i]
        r["P"] = Pn.round(6).tolist()
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    n, g = stocks(d), growth(d)
    ext_months = sorted(d.loc[d["ext"], "tm"].unique())
    tot = d.groupby("tm")["weight"].sum()
    windows = []
    for h in (3, 12):
        s = short_share(d[d["tm"].isin(ext_months) | (d["state"] == "U")], h, tot)
        s.loc[~s.index.isin(ext_months), KE] = np.nan
        windows.append(cross_section(n, s, g, h))
    cs = pd.concat(windows, ignore_index=True)
    pq = panel(pd.read_parquet(DERIVED / "enoe_panel_q.parquet"), n, 3)
    py = panel(pd.read_parquet(DERIVED / "enoe_panel_y.parquet"), n, 12)
    p6 = panel(pd.read_parquet(DERIVED / "enoe_panel_h6.parquet"), n, 6)
    pan = pd.concat([pq, py, p6], ignore_index=True)
    out = cs.merge(pan, on=["T", "h"], how="outer").sort_values(["h", "T"])
    nn = n.add_prefix("n_")
    out = out.merge(nn, left_on="T", right_index=True, how="left")
    out["g"] = out["T"].map(lambda t: g.get(t // 12, np.nan))
    out["g0"] = (out["T"] - out["h"]).map(lambda t: g.get(t // 12, np.nan))  # used in sigma
    out.insert(1, "date", pd.to_datetime({"year": out["T"] // 12, "month": out["T"] % 12 + 1, "day": 15}))
    out.to_csv(TABLES / "mexico_windows.csv", index=False)
    n.assign(date=pd.to_datetime({"year": n.index // 12, "month": n.index % 12 + 1, "day": 15})) \
        .to_csv(TABLES / "mexico_stocks.csv")
    print(f"windows: {len(out)}; cross-section h=3: {out[(out.h == 3) & out.sig_F.notna()].shape[0]}, "
          f"h=12: {out[(out.h == 12) & out.sig_F.notna()].shape[0]}")


if __name__ == "__main__":
    main()
