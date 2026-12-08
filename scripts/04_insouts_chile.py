# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 4: ins and outs of informality in Chile, three-month windows (Appendices B, E and F).

For each state and window t -> t+3: from spell dates, the hazard sigma_k (calendar-corrected,
net of population growth) and the inflow c_k; from the panel, q_k and the inflow sum_j n_j Q_jk
with Q = logm(P)/3; net of renewals, sigma_k - rho_k and c_k - rho_k n_k with the panel's rho_k.
Three interleaved chains of three-month steps give monthly paths. Contributions to informality
I/(F+I) and to the shares of employment n_j/(F+I+S) hold one margin at its mean over the period
times its month-of-year factor. 2020: chains from January 2020, margins held at their October
2018 - September 2019 means.

Writes output/tables/insouts_chile_{monthly,levels,betas,covid,covid_summary}.csv and
output/figures/insouts_chile_{rates,covid}.{pdf,png}.
Usage: uv run python scripts/04_insouts_chile.py [--reuse]   (--reuse skips the measurement)
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from insouts.estimators import inflow_volume, panel_estimator, shimer
from insouts.paths import DERIVED, FIGURES, TABLES
from insouts.rates import (STATES, fill_weighted_mean, panel_old, population_growth, short_spell,
                           spell, tm_to_date)

H = 3
K4 = ["F", "I", "S", "U"]
EMP = ["F", "I", "S"]  # employment sectors
N_IDX = STATES.index("N")
SA_YEARS = (2012, 2019)
PRE = (2012 * 12, 2019 * 12 + 8)  # windows Jan 2012 - Sep 2019 (the panel has a gap after)
COVID = (2020 * 12, 2022 * 12 + 11)  # windows Jan 2020 - Dec 2022
COVID_REF = (2018 * 12 + 9, 2019 * 12 + 8)  # Oct 2018 - Sep 2019
SOURCES = {"cross-section": ("c", "sig"), "net of renewals": ("cn", "sn"), "panel": ("in", "q")}


# ------------------------------------------------------------------ measurement

def cross_section(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d["state"].isin(STATES)].copy()
    dur, lower = spell(d, d["state"])
    d["short"] = short_spell(dur, lower, H).astype("float64")
    d.loc[d["state"] == "N", "short"] = 0.0
    d["short"] = fill_weighted_mean(d["short"], d["weight"], [d["tm"], d["state"]])
    w = d["weight"]
    tot = w.groupby(d["tm"]).sum()
    n = w.groupby([d["tm"], d["state"]]).sum().unstack().div(tot, axis=0)[STATES]
    s = (w * d["short"]).groupby([d["tm"], d["state"]]).sum().unstack().div(tot, axis=0)[K4]
    g = population_growth(d)
    rows = {}
    for t in n.index:
        r = {f"n_{k}": n.loc[t, k] for k in STATES}
        r["g"] = g.get(t // 12, 0.0)
        if t + H in n.index:
            n0, n1 = n.loc[t, K4].to_numpy(float), n.loc[t + H, K4].to_numpy(float)
            s1 = s.loc[t + H].to_numpy(float)
            raw = -np.log((n1 - s1) / n0) / H - r["g"]
            sig = shimer(np.ones(4), np.exp(-H * raw), np.zeros(4), H, calendar=True)
            c = inflow_volume(s1, sig, H)
            for i, k in enumerate(K4):
                r[f"sig_{k}"], r[f"c_{k}"] = sig[i], c[i]
        rows[t] = r
    return pd.DataFrame(rows).T


def panel(n_cs: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_parquet(DERIVED / "panel_t_t3.parquet")
    p = p[p["state_0"].isin(STATES) & p["state_3"].isin(STATES)].copy()
    p["old"] = panel_old(p, H)
    p.loc[p["state_3"] == "N", "old"] = 1.0
    p["old"] = p["old"].fillna(p.groupby(["tm_0", "state_0", "state_3"])["old"].transform("mean"))
    p["old"] = p["old"].fillna(p.groupby(["state_0", "state_3"])["old"].transform("mean"))
    rows = {}
    for tm, g in p.groupby("tm_0"):
        if tm not in n_cs.index:
            continue
        P = pd.crosstab(g["state_0"], g["state_3"], values=g["weight_0"], aggfunc="sum") \
            .reindex(index=STATES, columns=STATES).fillna(0.0).to_numpy()
        Po = pd.crosstab(g["state_0"], g["state_3"], values=g["weight_0"] * g["old"],
                         aggfunc="sum").reindex(index=STATES, columns=STATES).fillna(0.0).to_numpy()
        _, rho, _, Q = panel_estimator(P, Po, H, undated=(N_IDX,))
        off = np.clip(np.real(Q), 0.0, None)
        np.fill_diagonal(off, 0.0)
        nn = n_cs.loc[tm, [f"n_{k}" for k in STATES]].to_numpy(float)
        r = {"n_matched": len(g)}
        for i, k in enumerate(STATES):
            if k in K4:
                r[f"q_{k}"], r[f"in_{k}"] = off[i].sum(), nn @ off[:, i]
                r[f"rho_{k}"] = max(rho[i], 0.0)
        rows[tm] = r
    return pd.DataFrame(rows).T


def seasonal_adjust(x: pd.Series) -> pd.Series:
    """Classical multiplicative adjustment: month-of-year factors of log x around a 2x12 MA."""
    full = range(int(x.index.min()), int(x.index.max()) + 1)
    lx = np.log(x.astype(float)).reindex(full).interpolate(limit_area="inside")
    trend = lx.rolling(12, center=True).mean().rolling(2).mean().shift(-1)
    idx = lx.index.to_series()
    yr, m = idx // 12, idx % 12
    sel = (yr >= SA_YEARS[0]) & (yr <= SA_YEARS[1])
    f = (lx - trend)[sel].groupby(m[sel]).mean()
    f -= f.mean()
    return np.exp(lx - m.map(f).to_numpy()).reindex(x.index)


# ------------------------------------------------------------------ dynamics

def step(src: str, n, c, o, g):
    if src == "cross-section":  # exact: reproduces the observed stock
        r = o - np.log(np.sinh(o) / o) / H
        return n * np.exp(-H * (r + g)) + c * -np.expm1(-H * o) / o
    return n * np.exp(-H * (o + g)) + c * -np.expm1(-H * o) / o


def propagate(src: str, n_obs: pd.Series, c: pd.Series, o: pd.Series, g: pd.Series) -> pd.Series:
    """Three interleaved chains of 3-month steps; returns predicted n at t + 3."""
    t_idx = c.index
    out = pd.Series(np.nan, index=t_idx + H)
    for r in range(H):
        ts = t_idx[r::H]
        n = n_obs.loc[ts[0]]
        for t in ts:
            n = step(src, n, c.loc[t], o.loc[t], g.loc[t])
            out.loc[t + H] = n
    return out


def seasonal_factor(x: pd.Series) -> pd.Series:
    """2012-2019 month-of-year factors of x, mapped onto x's index."""
    ok = x.notna() & (x > 0)
    f = (x[ok] / seasonal_adjust(x[ok]))
    yr = f.index // 12
    f = f[(yr >= SA_YEARS[0]) & (yr <= SA_YEARS[1])]
    prof = f.groupby(f.index % 12).mean()
    return pd.Series((x.index % 12).map(prof).to_numpy(), index=x.index)


def held(x: pd.Series, full: pd.Series, ref: tuple[int, int] | None = None) -> pd.Series:
    """x held at its reference-period mean (default: x's own span), with normal seasonality."""
    f = seasonal_factor(full).reindex(x.index)
    r = (full / seasonal_factor(full)).loc[ref[0]:ref[1]] if ref else x / f
    return r.mean() * f


def inputs(df: pd.DataFrame, src: str, k: str, t0: int, t1: int) -> tuple[pd.Series, pd.Series]:
    cin, cout = SOURCES[src]
    x = df.loc[t0:t1, [f"{cin}_{k}", f"{cout}_{k}"]].interpolate(limit_area="inside")
    return x[f"{cin}_{k}"], x[f"{cout}_{k}"]


def _beta(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    return np.cov(a[ok], b[ok])[0, 1] / a[ok].var()


def betas(actual: pd.Series, cf: dict[str, pd.Series]) -> dict[str, float]:
    """Full-sample betas, plus min and max over the three subsample chains."""
    sm = lambda s, w: s.rolling(w, center=True).mean().diff(w)
    a = sm(actual, 12)
    out = {}
    for name, s in cf.items():
        out[name] = _beta(a, sm(s, 12))
        per = []
        for r in range(H):
            sel = actual.index % H == r
            per.append(_beta(sm(actual[sel], 4), sm(s[sel], 4)))
        out[f"{name} min"], out[f"{name} max"] = min(per), max(per)
    return out


def fit_stats(pred: pd.Series, obs: pd.Series) -> tuple[float, float]:
    o = obs.reindex(pred.index)
    ok = o.notna() & pred.notna()
    sm = lambda s: s.rolling(12, center=True).mean().diff(12)
    a, b = sm(o[ok]), sm(pred[ok])
    okk = a.notna() & b.notna()
    return float(np.corrcoef(a[okk], b[okk])[0, 1]), float((pred[ok] / o[ok] - 1).abs().mean())


def decompose(df: pd.DataFrame, t0: int, t1: int, label: str) -> list[dict]:
    rows = []
    g = df["g"]
    for src in SOURCES:
        sims = {}
        for k in EMP:
            c, o = inputs(df, src, k, t0, t1)
            n = df[f"n_{k}"]
            cin, cout = SOURCES[src]
            sims[k] = {"both": propagate(src, n, c, o, g),
                       "in": propagate(src, n, c, held(o, df[f"{cout}_{k}"]), g),
                       "out": propagate(src, n, held(c, df[f"{cin}_{k}"]), o, g)}
        F, I = sims["F"], sims["I"]
        ratio = I["both"] / (F["both"] + I["both"])
        Fbar = held(F["both"], F["both"])
        Ibar = held(I["both"], I["both"])
        cf = {"inflow F": Ibar / (F["in"] + Ibar), "outflow F": Ibar / (F["out"] + Ibar),
              "inflow I": I["in"] / (Fbar + I["in"]), "outflow I": I["out"] / (Fbar + I["out"])}
        corr, mape = fit_stats(ratio, df["n_I"] / (df["n_F"] + df["n_I"]))
        rows.append(dict(period=label, source=src, series="informality I/(F+I)", fit_corr=corr,
                         fit_mape=mape, **betas(ratio, cf)))
        bars = {k: held(sims[k]["both"], sims[k]["both"]) for k in EMP}
        emp = df[[f"n_{k}" for k in EMP]].sum(axis=1)
        for j, (y, cf) in composition(sims, bars).items():
            corr, mape = fit_stats(y, df[f"n_{j}"] / emp)
            rows.append(dict(period=label, source=src, series=f"{j}/(F+I+S)", fit_corr=corr,
                             fit_mape=mape, **betas(y, cf)))
    return rows


def composition(sims: dict, bars: dict) -> dict:
    """Shares of employment n_j / (n_F + n_I + n_S) and their six counterfactuals.

    The counterfactual for a margin of sector k moves only that margin of k (its inflow-only or
    outflow-only path) and holds the other two sectors at their means (bars)."""
    tot = sum(sims[k]["both"] for k in EMP)
    out = {}
    for j in EMP:
        cf = {}
        for k in EMP:
            for x, name in (("in", "inflow"), ("out", "outflow")):
                part = {m: sims[m][x] if m == k else bars[m] for m in EMP}
                cf[f"{name} {k}"] = part[j] / sum(part.values())
        out[j] = (sims[j]["both"] / tot, cf)
    return out


def covid(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    g = df["g"]
    for src in SOURCES:
        for k in K4:
            c, o = inputs(df, src, k, COVID[0], COVID[1])
            cin, cout = SOURCES[src]
            variants = {"both": (c, o),
                        "inflows only": (c, held(o, df[f"{cout}_{k}"], COVID_REF)),
                        "outflows only": (held(c, df[f"{cin}_{k}"], COVID_REF), o)}
            for v, (cc, oo) in variants.items():
                s = propagate(src, df[f"n_{k}"], cc, oo, g)
                out += [dict(source=src, state=k, variant=v, tm=t, n=val) for t, val in s.items()]
    return pd.DataFrame(out)


# ------------------------------------------------------------------ COVID summary

def sa_stock(df: pd.DataFrame, k: str) -> tuple[pd.Series, pd.Series]:
    """Observed share and its month-of-year factor (2012-2019)."""
    obs = df[f"n_{k}"].astype(float)
    return obs, seasonal_factor(obs)


def covid_summary(cv: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Change in the seasonally adjusted share from Jan-Mar 2020 to two later periods."""
    start = slice(COVID[0], COVID[0] + 2)
    horizons = {"trough (Jun-Aug 2020)": slice(2020 * 12 + 5, 2020 * 12 + 7),
                "late 2021 (Oct-Dec)": slice(2021 * 12 + 9, 2021 * 12 + 11)}
    paths, pre = {}, {}
    for k in ("F", "I"):
        obs, f = sa_stock(df, k)
        pre[k] = (obs / f).loc[start].mean()
        for src in SOURCES:
            for v in ("both", "inflows only", "outflows only"):
                s = cv[(cv.source == src) & (cv.state == k) & (cv.variant == v)].set_index("tm")["n"]
                paths[src, k, v] = s / f.reindex(s.index)
        paths["observed", k] = obs / f
    rows = []
    for hname, hs in horizons.items():
        for src in SOURCES:
            for k in ("F", "I"):
                d = {v: paths[src, k, v].loc[hs].mean() - pre[k]
                     for v in ("both", "inflows only", "outflows only")}
                rows.append(dict(horizon=hname, source=src, series=f"share {k}",
                                 observed=paths["observed", k].loc[hs].mean() - pre[k],
                                 model=d["both"], inflows=d["inflows only"],
                                 outflows=d["outflows only"]))
            r0 = pre["I"] / (pre["F"] + pre["I"])
            F = {v: paths[src, "F", v].loc[hs].mean() for v in ("both", "inflows only", "outflows only")}
            I = {v: paths[src, "I", v].loc[hs].mean() for v in ("both", "inflows only", "outflows only")}
            Fo, Io = paths["observed", "F"].loc[hs].mean(), paths["observed", "I"].loc[hs].mean()
            rows.append(dict(horizon=hname, source=src, series="informality I/(F+I)",
                             observed=Io / (Fo + Io) - r0,
                             model=I["both"] / (F["both"] + I["both"]) - r0,
                             **{"inflow F": pre["I"] / (F["inflows only"] + pre["I"]) - r0,
                                "outflow F": pre["I"] / (F["outflows only"] + pre["I"]) - r0,
                                "inflow I": I["inflows only"] / (pre["F"] + I["inflows only"]) - r0,
                                "outflow I": I["outflows only"] / (pre["F"] + I["outflows only"]) - r0}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

COLORS = {"cross-section": "#257de0", "panel": "#f47230", "net of renewals": "#00b894"}
TITLES = {"F": "Formal wage", "I": "Informal wage", "S": "Self-employed", "U": "Unemployed"}
INK2 = "#666666"


def style(ax, years: int = 4):
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.xaxis.set_major_locator(mdates.YearLocator(years))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def fig_rates(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4), sharex=True)
    x = df.loc[2012 * 12:]
    order = ["cross-section", "net of renewals", "panel"]
    for j, k in enumerate(K4):
        for i, (lab, pos) in enumerate([("inflow (share of population, monthly)", 0),
                                        ("exit hazard (monthly)", 1)]):
            ax = axes[i, j]
            for src in order:
                if src == "net of renewals":  # adjusted gross minus the renewal term, so net <= gross
                    gross = x[f"{SOURCES['cross-section'][pos]}_{k}"]
                    rem = gross - x[f"{SOURCES[src][pos]}_{k}"]
                    s = (seasonal_adjust(gross.dropna()) - rem).dropna()
                else:
                    s = x[f"{SOURCES[src][pos]}_{k}"].dropna()
                    s = seasonal_adjust(s[s > 0])
                ax.plot(tm_to_date(s.index + 1), s.rolling(3, center=True).mean(),
                        color=COLORS[src], lw=1.4, label=src)
            ax.set_ylim(bottom=0)
            style(ax)
            if i == 0:
                ax.set_title(TITLES[k], fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"insouts_chile_rates.{ext}", dpi=200)
    plt.close(fig)


def fig_covid(cv: pd.DataFrame, df: pd.DataFrame) -> None:
    order = ["cross-section", "net of renewals", "panel"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey="row")
    styles = {"both": ("#191919", "both margins"), "inflows only": ("#257de0", "inflows only"),
              "outflows only": ("#f47230", "outflows only")}
    ma = lambda s: s.rolling(3, center=True).mean()
    for j, k in enumerate(["I", "F"]):
        obs, f = sa_stock(df, k)
        o = ma(obs / f).loc[COVID[0]:COVID[1] + H]
        for i, src in enumerate(order):
            ax = axes[j, i]
            ax.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2020-09-30"), color="#f2f2f2",
                       lw=0, zorder=0)
            ax.plot(tm_to_date(o.index), o, color="#b3b3b3", lw=3.5, label="observed")
            for v, (col, lab) in styles.items():
                s = cv[(cv.source == src) & (cv.state == k) & (cv.variant == v)].set_index("tm")["n"]
                ax.plot(tm_to_date(s.index), ma(s / f.reindex(s.index)), color=col, lw=1.5,
                        label=lab)
            ax.set_title(f"{TITLES[k]}: {src}", fontsize=10, loc="left")
            style(ax, years=1)
        axes[j, 0].set_ylabel("share of population 15+", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"insouts_chile_covid.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main

def add_net(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-section margins net of renewals, with the panel's rho_k.

    rho_k is averaged over three consecutive windows (one per subsample) and capped at 90% of
    the cross-section hazard, so that the net hazard stays positive in noisy windows.
    """
    for k in K4:
        rho = df[f"rho_{k}"].interpolate(limit_area="inside")
        rho = rho.rolling(3, center=True, min_periods=1).mean()
        sig = df[f"sig_{k}"]
        rem = np.minimum(rho, 0.9 * sig.clip(lower=0))
        df[f"cn_{k}"] = df[f"c_{k}"] - rem * df[f"n_{k}"]
        df[f"sn_{k}"] = sig - rem
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    path = TABLES / "insouts_chile_monthly.csv"
    if args.reuse and path.exists():
        df = pd.read_csv(path, index_col=0).drop(columns="date")
    else:
        from insouts.data import load_monthly
        cs = cross_section(load_monthly(2010))
        df = cs.join(panel(cs), how="left")
        df.insert(0, "date", tm_to_date(df.index))
        df.to_csv(path)
        df = df.drop(columns="date")
    df = add_net(df)
    pd.set_option("display.width", 250)
    m = df.loc[PRE[0]:PRE[1]]
    lev = pd.DataFrame({k: [m[f"{c}_{k}"].mean() for c in
                            ("n", "c", "sig", "rho", "cn", "sn", "in", "q")] for k in K4},
                       index=["n", "c", "sig", "rho", "cn", "sn", "in", "q"])
    lev.to_csv(TABLES / "insouts_chile_levels.csv")
    print("means, windows 2012-2019:")
    print(lev.round(4))
    b = pd.DataFrame(decompose(df, PRE[0], PRE[1], "2012-2019"))
    b.to_csv(TABLES / "insouts_chile_betas.csv", index=False)
    show = ["inflow F", "outflow F", "inflow I", "outflow I", "inflow S", "outflow S"]
    print(b[["period", "source", "series", "fit_corr"] + show].round(2).to_string())
    cv = covid(df)
    cv.to_csv(TABLES / "insouts_chile_covid.csv", index=False)
    cs = covid_summary(cv, df)
    cs.to_csv(TABLES / "insouts_chile_covid_summary.csv", index=False)
    print("\nCOVID: change in seasonally adjusted shares from Jan-Mar 2020 (percentage points)")
    print((cs.set_index(["horizon", "source", "series"]) * 100).round(2).to_string())
    fig_rates(df)
    fig_covid(cv, df)


if __name__ == "__main__":
    main()
