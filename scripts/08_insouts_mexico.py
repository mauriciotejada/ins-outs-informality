# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 8: ins and outs of informality in Mexico, annual windows (Appendices B, E and F).

Jobs are dated once a year, so the decomposition uses windows of 12 months ending in January,
February and March: three chains of annual steps, from spell dates, net of renewals (rho from
the 12-month panel) and from the 12-month panel. Contributions are pooled over the chains on
annual changes. 2020: chains from Q1 2020 with margins held at the window ending in Q1 2020;
the trough uses only the panel, pairs 2020Q1 -> 2020Q3, with margins held at the 2019 rates.
The three-month panel gives monthly chains for 2009-2019 (insouts.decomp), the check on the
length of the panel's window in Appendix E.

Writes output/tables/mexico_{levels,betas,betas_panel3,covid,trough}.csv and
output/figures/insouts_mexico_rates.{pdf,png}.
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from insouts import decomp
from insouts.paths import FIGURES, TABLES

K4 = ["F", "I", "S", "U"]
EMP = ["F", "I", "S"]  # employment sectors
H = 12
PRE = (2010, 2020)  # windows ending in Q1 2010 - Q1 2020 (start years 2009-2019)
SOURCES = {"cross-section": ("c", "sig"), "net of renewals": ("cn", "sn"), "panel": ("in", "q")}


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    w = pd.read_csv(TABLES / "mexico_windows.csv")
    n = pd.read_csv(TABLES / "mexico_stocks.csv", index_col=0).drop(columns="date")
    n.index = n.index.astype(int)
    a = w[(w["h"] == H) & (w["T"] % 12 < 3)].set_index("T").sort_index()
    yr = a.index // 12
    for k in K4:
        rho = a[f"rho_{k}"].groupby(yr).transform("mean").fillna(0.0)
        sig = a[f"sig_{k}"]
        rem = np.minimum(rho, 0.9 * sig.clip(lower=0))
        n0 = n[k].reindex(a.index - H).to_numpy()
        a[f"rho_{k}"] = rho
        a[f"cn_{k}"] = a[f"c_{k}"] - rem * n0
        a[f"sn_{k}"] = sig - rem
    return a, n, w


def step(src: str, n, c, o, g, h: int = H):
    if src == "cross-section":
        r = o - np.log(np.sinh(o) / o) / h
        return n * np.exp(-h * (r + g)) + c * -np.expm1(-h * o) / o
    return n * np.exp(-h * (o + g)) + c * -np.expm1(-h * o) / o


def chains(src: str, k: str, a: pd.DataFrame, n: pd.DataFrame, y0: int, y1: int,
           hold: str | None = None, ref: tuple[int, int] = PRE) -> pd.Series:
    """Predicted n_k at the Q1 months of y0-1..y1; three chains of annual steps."""
    cin, cout = SOURCES[src]
    out = {}
    for m in range(3):
        Ts = [y * 12 + m for y in range(y0, y1 + 1)]
        refT = [y * 12 + m for y in range(ref[0], ref[1] + 1)]
        c, o = a.loc[Ts, f"{cin}_{k}"].copy(), a.loc[Ts, f"{cout}_{k}"].copy()
        if hold == "out":  # inflows only
            o[:] = a.loc[refT, f"{cout}_{k}"].mean()
        if hold == "in":  # outflows only
            c[:] = a.loc[refT, f"{cin}_{k}"].mean()
        x = n.loc[Ts[0] - H, k]
        out[Ts[0] - H] = x
        for T in Ts:
            x = step(src, x, c[T], o[T], a.loc[T, "g0"])
            out[T] = x
    return pd.Series(out).sort_index()


def annual(s: pd.Series) -> pd.Series:
    return s.groupby(s.index // 12).mean()


def _beta(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    return float(np.cov(a[ok], b[ok])[0, 1] / a[ok].var())


def betas(both: pd.Series, cf: dict[str, pd.Series]) -> dict[str, float]:
    """Pooled over the three chains (sum of covariances over sum of variances of annual
    changes), which is a variance-weighted average of the chain betas; plus their range."""
    out = {}
    for name, s in cf.items():
        cov = var = 0.0
        per = []
        for m in range(3):
            sel = both.index % 12 == m
            a, b = both[sel].diff(), s[sel].diff()
            ok = a.notna() & b.notna()
            cov += np.cov(a[ok], b[ok])[0, 1]
            var += a[ok].var()
            per.append(_beta(a, b))
        out[name] = cov / var
        out[f"{name} min"], out[f"{name} max"] = min(per), max(per)
    return out


def fit_stats(pred: pd.Series, obs: pd.Series) -> tuple[float, float]:
    o = obs.reindex(pred.index)
    a, b = annual(o).diff(), annual(pred).diff()
    ok = a.notna() & b.notna()
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), float((pred / o - 1).abs().mean())


def decompose(a, n, y0, y1, label) -> list[dict]:
    rows = []
    for src in SOURCES:
        sims = {}
        for k in EMP:
            sims[k] = {"both": chains(src, k, a, n, y0, y1),
                       "in": chains(src, k, a, n, y0, y1, hold="out"),
                       "out": chains(src, k, a, n, y0, y1, hold="in")}
        F, I = sims["F"], sims["I"]
        ratio = I["both"] / (F["both"] + I["both"])
        m = F["both"].index % 12
        Fbar = F["both"].groupby(m).transform("mean")
        Ibar = I["both"].groupby(m).transform("mean")
        cf = {"inflow F": Ibar / (F["in"] + Ibar), "outflow F": Ibar / (F["out"] + Ibar),
              "inflow I": I["in"] / (Fbar + I["in"]), "outflow I": I["out"] / (Fbar + I["out"])}
        corr, mape = fit_stats(ratio, n["I"] / (n["F"] + n["I"]))
        rows.append(dict(period=label, source=src, series="informality I/(F+I)", fit_corr=corr,
                         fit_mape=mape, **betas(ratio, cf)))
        bars = {k: sims[k]["both"].groupby(m).transform("mean") for k in EMP}
        emp = n[EMP].sum(axis=1)
        for j, (y, cf) in composition(sims, bars).items():
            corr, mape = fit_stats(y, n[j] / emp)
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
                part = {mm: sims[mm][x] if mm == k else bars[mm] for mm in EMP}
                cf[f"{name} {k}"] = part[j] / sum(part.values())
        out[j] = (sims[j]["both"] / tot, cf)
    return out


def covid(a, n) -> pd.DataFrame:
    """Changes from Q1 2020 to Q1 2021 and Q1 2022, inputs held at the window ending Q1 2020."""
    rows = []
    for y1 in (2021, 2022):
        obs = {k: annual(n[k].loc[[y * 12 + m for y in (2020, y1) for m in range(3)]]) for k in ("F", "I")}
        for src in SOURCES:
            p = {k: {v: annual(chains(src, k, a, n, 2021, y1, hold=hv, ref=(2020, 2020)))
                     for v, hv in (("both", None), ("inflows only", "out"), ("outflows only", "in"))}
                 for k in ("F", "I")}
            for k in ("F", "I"):
                d = {v: p[k][v].loc[y1] - p[k][v].loc[2020] for v in p[k]}
                rows.append(dict(horizon=f"Q1 2020 - Q1 {y1}", source=src, series=f"share {k}",
                                 observed=obs[k].loc[y1] - obs[k].loc[2020], model=d["both"],
                                 inflows=d["inflows only"], outflows=d["outflows only"]))
            F0, I0 = obs["F"].loc[2020], obs["I"].loc[2020]
            r0 = I0 / (F0 + I0)
            Fb, Ib = p["F"]["both"].loc[y1], p["I"]["both"].loc[y1]
            Fo, Io = obs["F"].loc[y1], obs["I"].loc[y1]
            rows.append(dict(horizon=f"Q1 2020 - Q1 {y1}", source=src, series="informality I/(F+I)",
                             observed=Io / (Fo + Io) - r0, model=Ib / (Fb + Ib) - r0,
                             **{"inflow F": I0 / (p["F"]["inflows only"].loc[y1] + I0) - r0,
                                "outflow F": I0 / (p["F"]["outflows only"].loc[y1] + I0) - r0,
                                "inflow I": p["I"]["inflows only"].loc[y1] / (F0 + p["I"]["inflows only"].loc[y1]) - r0,
                                "outflow I": p["I"]["outflows only"].loc[y1] / (F0 + p["I"]["outflows only"].loc[y1]) - r0}))
    return pd.DataFrame(rows)


def trough(w: pd.DataFrame, n: pd.DataFrame, ref_years=(2019,)) -> pd.DataFrame:
    """Panel decomposition of Q1 2020 -> Q3 2020 (pairs six months apart), with margins held at
    the six-month panel rates of ref_years: spurious transitions make rates depend on the
    panel's window (Proposition 2)."""
    six = w[w["h"] == 6].set_index("T")
    res = {}
    T20 = [T for T in six.index if T // 12 == 2020 and T % 12 in (6, 7, 8)]
    for k in ("F", "I"):
        paths = {v: [] for v in ("both", "inflows only", "outflows only")}
        q_ref_all, in_ref_all = [], []
        for T in T20:
            t0 = T - 6
            ref = six.loc[[T - 12 * (2020 - y) for y in ref_years]]
            q_ref, in_ref = ref[f"q_{k}"].mean(), ref[f"in_{k}"].mean()
            q_ref_all.append(q_ref)
            in_ref_all.append(in_ref)
            q, inn, g = six.loc[T, f"q_{k}"], six.loc[T, f"in_{k}"], six.loc[T, "g0"]
            x0 = n.loc[t0, k]
            paths["both"].append(step("panel", x0, inn, q, g, 6))
            paths["inflows only"].append(step("panel", x0, inn, q_ref, g, 6))
            paths["outflows only"].append(step("panel", x0, in_ref, q, g, 6))
        res[k] = {v: np.mean(p) for v, p in paths.items()}
        res[k]["start"] = n.loc[[T - 6 for T in T20], k].mean()
        res[k]["observed"] = n.loc[T20, k].mean()
        res[k]["q"], res[k]["q_ref"] = six.loc[T20, f"q_{k}"].mean(), np.mean(q_ref_all)
        res[k]["in"], res[k]["in_ref"] = six.loc[T20, f"in_{k}"].mean(), np.mean(in_ref_all)
    F, I = res["F"], res["I"]
    r0 = I["start"] / (F["start"] + I["start"])
    rows = [dict(series=f"share {k}", start=res[k]["start"], observed=res[k]["observed"] - res[k]["start"],
                 model=res[k]["both"] - res[k]["start"], inflows=res[k]["inflows only"] - res[k]["start"],
                 outflows=res[k]["outflows only"] - res[k]["start"], q=res[k]["q"], q_ref=res[k]["q_ref"],
                 inflow=res[k]["in"], inflow_ref=res[k]["in_ref"]) for k in ("F", "I")]
    rows.append(dict(series="informality I/(F+I)", start=r0,
                     observed=I["observed"] / (F["observed"] + I["observed"]) - r0,
                     model=I["both"] / (F["both"] + I["both"]) - r0,
                     **{"inflow F": I["start"] / (F["inflows only"] + I["start"]) - r0,
                        "outflow F": I["start"] / (F["outflows only"] + I["start"]) - r0,
                        "inflow I": I["inflows only"] / (F["start"] + I["inflows only"]) - r0,
                        "outflow I": I["outflows only"] / (F["start"] + I["outflows only"]) - r0}))
    return pd.DataFrame(rows)


def levels(w: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """Means over the windows ending in Q1 2010 - Q1 2020 (Table 1 of the letter and Table E.2).

    Net of renewals as in the decomposition (load) and in Chile's Table E.1: window by window,
    rho_k averaged over the year's three windows (one per monthly subsample) and capped at 90% of
    sigma_k, and the inflow net of rho_k times the stock at the start of the window.
    """
    yr = w["T"] // 12
    rows = []
    for h in (3, 12):
        x = w[(w["h"] == h) & w["sig_F"].notna() & (yr >= PRE[0]) & (yr <= PRE[1])]
        for k in K4:
            r = {"h": h, "state": k, "windows": len(x)}
            for v in ("n", "c", "sig", "rho", "q", "in", "inplace", "Ro", "stay_new"):
                col = f"{v}_{k}"
                r[v] = x[col].mean() if col in x else np.nan
            r["rho"] = 0.0 if np.isnan(r["rho"]) else r["rho"]
            sig = x[f"sig_{k}"]
            rho = x[f"rho_{k}"].groupby(x["T"] // 12).transform("mean").fillna(0.0)
            rem = np.minimum(rho, 0.9 * sig.clip(lower=0))
            n0 = n[k].reindex(x["T"] - h).to_numpy()
            r["cn"], r["sn"] = (x[f"c_{k}"] - rem * n0).mean(), (sig - rem).mean()
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figure

COLORS = {"cross-section": "#257de0", "panel": "#f47230", "net of renewals": "#00b894"}
TITLES = {"F": "Formal wage", "I": "Informal wage", "S": "Self-employed", "U": "Unemployed"}


def fig_rates(a: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharex=True)
    a = a[a.index // 12 >= 2009]
    yrs = a.index // 12
    order = ["cross-section", "net of renewals", "panel"]
    for j, k in enumerate(["F", "I", "S"]):
        for i, (lab, pos) in enumerate([("inflow (share of population, monthly)", 0),
                                        ("exit hazard (monthly)", 1)]):
            ax = axes[i, j]
            for src in order:
                s = a[f"{SOURCES[src][pos]}_{k}"].groupby(yrs).mean()
                x = pd.to_datetime({"year": s.index, "month": 2, "day": 15})  # window end
                ax.plot(x, s.values, color=COLORS[src], lw=1.4, marker="o", ms=3, label=src)
            ax.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2021-02-15"), color="#f2f2f2", lw=0, zorder=0)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8, colors="#666666")
            ax.xaxis.set_major_locator(mdates.YearLocator(4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            if i == 0:
                ax.set_title(TITLES[k], fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"insouts_mexico_rates.{ext}", dpi=200)
    plt.close(fig)


def panel_quarterly(w: pd.DataFrame, n: pd.DataFrame, t0: int = 2009 * 12, t1: int = 2019 * 12 + 11) -> list[dict]:
    """Contributions from the three-month panel, windows starting t0..t1: informality among wage
    earners and the composition of employment."""
    p = w[(w["h"] == 3) & w["q_F"].notna()].set_index("T").sort_index()
    x = p.reindex(np.arange(t0, t1 + 1) + 3)
    nn = n.reindex(np.arange(t0, t1 + 4))
    assert x["q_F"].notna().all() and nn["F"].notna().all()
    g = x["g0"].to_numpy()
    out = decomp.informality(nn["F"].to_numpy(), nn["I"].to_numpy(), x["in_F"].to_numpy(),
                             x["q_F"].to_numpy() + g, x["in_I"].to_numpy(), x["q_I"].to_numpy() + g,
                             3, False)
    rows = [dict(period="2009-2019", source="panel, three months", series="informality I/(F+I)", **out)]
    comp = decomp.composition({k: nn[k].to_numpy() for k in EMP},
                              {k: x[f"in_{k}"].to_numpy() for k in EMP},
                              {k: x[f"q_{k}"].to_numpy() + g for k in EMP}, 3, False)
    rows += [dict(period="2009-2019", source="panel, three months", series=f"{j}/(F+I+S)", **v)
             for j, v in comp.items()]
    return rows


def main() -> None:
    a, n, w = load()
    pd.set_option("display.width", 250)
    lev = levels(w, n)
    lev.to_csv(TABLES / "mexico_levels.csv", index=False)
    print("levels, windows ending Q1 2010 - Q1 2020:")
    print(lev.round(4).to_string(index=False))
    b = pd.DataFrame(decompose(a, n, PRE[0], PRE[1], "2009-2019"))
    b.to_csv(TABLES / "mexico_betas.csv", index=False)
    show = ["inflow F", "outflow F", "inflow I", "outflow I", "inflow S", "outflow S"]
    print(b[["period", "source", "series", "fit_corr"] + show].round(2).to_string())
    p3 = pd.DataFrame(panel_quarterly(w, n))
    p3.to_csv(TABLES / "mexico_betas_panel3.csv", index=False)
    print("\nthree-month panel, monthly chains 2009-2019:")
    print(p3.round(2).to_string(index=False))
    cv = covid(a, n)
    cv.to_csv(TABLES / "mexico_covid.csv", index=False)
    print("\n2020: changes from Q1 2020 (percentage points)")
    print((cv.set_index(["horizon", "source", "series"]) * 100).round(2).to_string())
    tr = trough(w, n)
    tr.to_csv(TABLES / "mexico_trough.csv", index=False)
    print("\nTrough, panel Q1 2020 -> Q3 2020, reference 2019 Q1 -> Q3")
    print(tr.round(4).to_string(index=False))
    fig_rates(a)


if __name__ == "__main__":
    main()
