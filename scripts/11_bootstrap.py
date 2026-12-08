# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 11: bootstrap over dwellings of the contributions (Tables 2, E.4 and E.6).

The measures of scripts 04 (Chile) and 07-08 (Mexico) are functions of weighted sums by
dwelling: stocks, short spells and matched pairs. A draw resamples dwellings with replacement,
with all their interviews, and reruns the measurement and decomposition code of scripts 04 and
08. Population growth and the imputation of undated spells are not resampled. Dwellings: Chile
`hid` (recoded in 2020), Mexico (cd_a, ent, con, v_sel). Each country draws from its own random
stream, so changes in one country's data leave the other's draws unchanged.
`--check` only verifies that unit counts reproduce the outputs of scripts 04 and 08.
Writes output/tables/bootstrap_draws.csv and bootstrap_summary.csv.
Usage: uv run python scripts/11_bootstrap.py --draws 2000 --workers 6
"""

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from insouts.estimators import inflow_volume, panel_estimator, shimer
from insouts.paths import DERIVED, TABLES
from insouts.rates import (STATES, fill_weighted_mean, panel_old, population_growth, short_spell,
                           spell)

K4 = ["F", "I", "S", "U"]
N_IDX = STATES.index("N")
SIDX = {k: i for i, k in enumerate(STATES)}
MARGINS = ["inflow F", "outflow F", "inflow I", "outflow I"]
MARGINS6 = MARGINS + ["inflow S", "outflow S"]
# series of scripts 04 and 08 -> (short name used in the outputs, margins)
SERIES = {"informality I/(F+I)": ("I/(F+I)", MARGINS), "F/(F+I+S)": ("F/E", MARGINS6),
          "I/(F+I+S)": ("I/E", MARGINS6), "S/(F+I+S)": ("S/E", MARGINS6)}


def collect(country: str, rows: list[dict]) -> dict:
    """Contributions and fit of every series in SERIES, keyed country|source|short: stat."""
    out = {}
    for row in rows:
        if row["series"] in SERIES:
            short, margins = SERIES[row["series"]]
            for m in margins:
                out[f"{country}|{row['source']}|{short}: {m}"] = row[m]
            out[f"{country}|{row['source']}|{short}: fit"] = row["fit_corr"]
    return out


def script(name: str):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Cells:
    """Sparse matrix of dwelling sums (dwellings x moments) and the part that is not resampled."""

    def __init__(self, n_cells: int):
        self.n_cells = n_cells
        self.rows, self.cols, self.vals = [], [], []
        self.fixed = np.zeros(n_cells)

    def add(self, cluster: np.ndarray, col: np.ndarray, val: np.ndarray) -> None:
        ok = np.isfinite(val) & (val != 0)
        free = ok & (cluster < 0)
        np.add.at(self.fixed, col[free], val[free])
        ok &= cluster >= 0
        self.rows.append(cluster[ok]); self.cols.append(col[ok]); self.vals.append(val[ok])

    def matrix(self, n_clusters: int):
        m = coo_matrix((np.concatenate(self.vals), (np.concatenate(self.rows), np.concatenate(self.cols))),
                       shape=(n_clusters, self.n_cells))
        return m.T.tocsr()  # moments x dwellings

    def draw(self, mt, counts: np.ndarray) -> np.ndarray:
        return mt @ counts + self.fixed


# ------------------------------------------------------------------ Chile

def chile_cells():
    from insouts.data import load_monthly
    H = 3
    d = load_monthly(2010)
    d = d[d["state"].isin(STATES)].copy()
    dur, lower = spell(d, d["state"])
    d["short"] = short_spell(dur, lower, H).astype("float64")
    d.loc[d["state"] == "N", "short"] = 0.0
    d["short"] = fill_weighted_mean(d["short"], d["weight"], [d["tm"], d["state"]])
    g = population_growth(d)
    tms = np.sort(d["tm"].unique())
    pos = {t: i for i, t in enumerate(tms)}
    Tm = len(tms)

    def cluster_key(hid: pd.Series, tm: pd.Series) -> pd.Series:
        era = (tm >= 2020 * 12).astype("int64")
        return (hid.fillna(-1).astype("int64") * 2 + era).where(hid.notna(), -1)

    p = pd.read_parquet(DERIVED / "panel_t_t3.parquet")
    p = p[p["state_0"].isin(STATES) & p["state_3"].isin(STATES)].copy()
    p["old"] = panel_old(p, H)
    p.loc[p["state_3"] == "N", "old"] = 1.0
    p["old"] = p["old"].fillna(p.groupby(["tm_0", "state_0", "state_3"])["old"].transform("mean"))
    p["old"] = p["old"].fillna(p.groupby(["state_0", "state_3"])["old"].transform("mean"))
    p = p[p["tm_0"].isin(tms)]
    kd = cluster_key(d["hid"], d["tm"])
    kp = cluster_key(p["hid"].fillna(p["hid_0"]), p["tm_0"])
    codes, uniq = pd.factorize(pd.concat([kd[kd >= 0], kp[kp >= 0]]))
    lookup = pd.Series(np.arange(len(uniq)), index=uniq)
    cd = np.where(kd >= 0, lookup.reindex(kd).to_numpy(), -1).astype(np.int64)
    cp = np.where(kp >= 0, lookup.reindex(kp).to_numpy(), -1).astype(np.int64)

    oA, oS, oP, oPo, oN = 0, Tm * 5, Tm * 9, Tm * 34, Tm * 59
    cells = Cells(Tm * 60)
    ti = d["tm"].map(pos).to_numpy()
    si = d["state"].map(SIDX).to_numpy()
    w = d["weight"].to_numpy(float)
    cells.add(cd, oA + ti * 5 + si, w)
    k4 = si < 4
    cells.add(cd[k4], oS + ti[k4] * 4 + si[k4], (w * d["short"].to_numpy(float))[k4])
    tp = p["tm_0"].map(pos).to_numpy()
    s0, s3 = p["state_0"].map(SIDX).to_numpy(), p["state_3"].map(SIDX).to_numpy()
    wp = p["weight_0"].to_numpy(float)
    cells.add(cp, oP + tp * 25 + s0 * 5 + s3, wp)
    cells.add(cp, oPo + tp * 25 + s0 * 5 + s3, wp * p["old"].to_numpy(float))
    cells.add(cp, oN + tp, np.ones(len(p)))
    meta = dict(tms=tms, g={int(k): float(v) for k, v in g.items()}, H=H)
    return cells, cells.matrix(len(uniq)), len(uniq), meta


def chile_table(v: np.ndarray, meta: dict) -> pd.DataFrame:
    """The monthly table of script 04 (insouts_chile_monthly.csv) from a vector of moments."""
    tms, g, H = meta["tms"], meta["g"], meta["H"]
    Tm = len(tms)
    A = v[:Tm * 5].reshape(Tm, 5)
    S = v[Tm * 5:Tm * 9].reshape(Tm, 4)
    P = v[Tm * 9:Tm * 34].reshape(Tm, 5, 5)
    Po = v[Tm * 34:Tm * 59].reshape(Tm, 5, 5)
    npairs = v[Tm * 59:]
    tot = A.sum(1, keepdims=True)
    n, s = A / tot, S / tot
    pos = {t: i for i, t in enumerate(tms)}
    rows = {}
    for i, t in enumerate(tms):
        r = {f"n_{k}": n[i, j] for j, k in enumerate(STATES)}
        r["g"] = g.get(int(t) // 12, 0.0)
        if t + H in pos:
            j = pos[t + H]
            raw = -np.log((n[j, :4] - s[j]) / n[i, :4]) / H - r["g"]
            sig = shimer(np.ones(4), np.exp(-H * raw), np.zeros(4), H, calendar=True)
            c = inflow_volume(s[j], sig, H)
            for a, k in enumerate(K4):
                r[f"sig_{k}"], r[f"c_{k}"] = sig[a], c[a]
        if npairs[i] > 0:
            _, rho, _, Q = panel_estimator(P[i], Po[i], H, undated=(N_IDX,))
            off = np.clip(np.real(Q), 0.0, None)
            np.fill_diagonal(off, 0.0)
            r["n_matched"] = npairs[i]
            for a, k in enumerate(K4):
                r[f"q_{k}"], r[f"in_{k}"] = off[a].sum(), n[i] @ off[:, a]
                r[f"rho_{k}"] = max(rho[a], 0.0)
        rows[int(t)] = r
    return pd.DataFrame(rows).T


def chile_stats(v: np.ndarray, meta: dict, s04) -> dict:
    df = s04.add_net(chile_table(v, meta))
    out = collect("Chile", s04.decompose(df, s04.PRE[0], s04.PRE[1], "2012-2019"))
    lev = df.loc[s04.PRE[0]:s04.PRE[1]]
    for k in K4:
        out[f"Chile|level|sig_{k}"], out[f"Chile|level|q_{k}"] = lev[f"sig_{k}"].mean(), lev[f"q_{k}"].mean()
    return out


# ------------------------------------------------------------------ Mexico

def mexico_cells():
    """Annual windows ending in the first quarter (script 08): stocks and 12-month short spells
    in Q1 months, and pairs matched a year apart that start in a Q1 month."""
    from insouts.data import enoe_files
    H = 12
    key = ["cd_a", "ent", "con", "v_sel"]
    cols = key + ["tm", "year", "month", "state", "weight", "ext", "tenure_m", "start_year", "search_m",
                  "search_start_year"]
    files = enoe_files("1")
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    d = d[d["state"].isin(STATES)].reset_index(drop=True)
    d["tm"] = d["tm"].astype(int)
    dur, lower = spell(d, d["state"])
    sh = short_spell(dur, lower, H).astype("float64")
    sh[d["state"] == "N"] = np.nan
    sh[~d["ext"].to_numpy() & (d["state"] != "U").to_numpy()] = np.nan
    sh = fill_weighted_mean(sh, d["weight"], [d["tm"], d["state"]])
    d["short"] = sh
    tms = np.sort(d["tm"].unique())
    pos = {t: i for i, t in enumerate(tms)}
    Tm = len(tms)
    p = pd.read_parquet(DERIVED / "enoe_panel_y.parquet")
    p = p[p["state_0"].isin(STATES) & p["state_3"].isin(STATES)].copy()
    p["tm_0"] = p["tm_0"].astype(int)
    p = p[p["tm_0"].isin(tms) & p["ext_3"].astype(bool)].copy()
    old = panel_old(p, H)
    old[p["state_3"] == "N"] = 1.0
    p["old"] = old
    p["old"] = p["old"].fillna(p.groupby(["tm_0", "state_0", "state_3"])["old"].transform("mean"))
    p["old"] = p["old"].fillna(p.groupby(["state_0", "state_3"])["old"].transform("mean"))

    def cluster_key(x: pd.DataFrame) -> pd.Series:
        a = x[key].astype("int64")
        assert a["ent"].max() < 100 and a["con"].max() < 10 ** 6 and a["v_sel"].max() < 1000
        return ((a["cd_a"] * 100 + a["ent"]) * 10 ** 6 + a["con"]) * 1000 + a["v_sel"]

    kd, kp = cluster_key(d), cluster_key(p)
    _, uniq = pd.factorize(pd.concat([kd, kp]))
    lookup = pd.Series(np.arange(len(uniq)), index=uniq)
    cd, cp = lookup.reindex(kd).to_numpy(), lookup.reindex(kp).to_numpy()
    oA, oS, oP, oPo, oN = 0, Tm * 5, Tm * 9, Tm * 34, Tm * 59
    cells = Cells(Tm * 60)
    ti, si = d["tm"].map(pos).to_numpy(), d["state"].map(SIDX).to_numpy()
    w = d["weight"].to_numpy(float)
    cells.add(cd, oA + ti * 5 + si, w)
    k4 = si < 4
    cells.add(cd[k4], oS + ti[k4] * 4 + si[k4], (w * d["short"].to_numpy(float))[k4])
    tp = p["tm_0"].map(pos).to_numpy()
    s0, s3 = p["state_0"].map(SIDX).to_numpy(), p["state_3"].map(SIDX).to_numpy()
    wp = p["weight_0"].to_numpy(float)
    cells.add(cp, oP + tp * 25 + s0 * 5 + s3, wp)
    cells.add(cp, oPo + tp * 25 + s0 * 5 + s3, wp * p["old"].to_numpy(float))
    cells.add(cp, oN + tp, np.ones(len(p)))
    w0 = pd.read_csv(TABLES / "mexico_windows.csv")
    g0 = w0[w0["h"] == H].set_index("T")["g0"].to_dict()
    meta = dict(tms=tms, g0=g0, H=H, ext={int(t) for t in d.loc[d["ext"], "tm"].unique()})
    return cells, cells.matrix(len(uniq)), len(uniq), meta


def mexico_tables(v: np.ndarray, meta: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The annual windows `a` and stocks `n` that script 08 builds from mexico_windows.csv."""
    tms, H = meta["tms"], meta["H"]
    Tm = len(tms)
    A = v[:Tm * 5].reshape(Tm, 5)
    S = v[Tm * 5:Tm * 9].reshape(Tm, 4)
    P = v[Tm * 9:Tm * 34].reshape(Tm, 5, 5)
    Po = v[Tm * 34:Tm * 59].reshape(Tm, 5, 5)
    npairs = v[Tm * 59:]
    tot = A.sum(1, keepdims=True)
    nn, s = A / tot, S / tot
    pos = {t: i for i, t in enumerate(tms)}
    n = pd.DataFrame(nn, index=[int(t) for t in tms], columns=STATES)
    rows = {}
    for j, T in enumerate(tms):
        T = int(T)
        if T - H not in pos or T % 12 >= 3 or T not in meta["ext"]:
            continue
        i = pos[T - H]
        r = {"g0": meta["g0"][T]}
        raw = -np.log((nn[j, :4] - s[j]) / nn[i, :4]) / H - r["g0"]
        sig = shimer(np.ones(4), np.exp(-H * raw), np.zeros(4), H, calendar=True)
        c = inflow_volume(s[j], sig, H)
        for a, k in enumerate(K4):
            r[f"sig_{k}"], r[f"c_{k}"] = sig[a], c[a]
        if npairs[i] > 0:
            _, rho, _, Q = panel_estimator(P[i], Po[i], H, undated=(N_IDX,))
            off = np.clip(np.real(Q), 0.0, None)
            np.fill_diagonal(off, 0.0)
            for a, k in enumerate(K4):
                r[f"q_{k}"], r[f"in_{k}"] = off[a].sum(), nn[i] @ off[:, a]
                r[f"rho_{k}"] = max(rho[a], 0.0)
        rows[T] = r
    a = pd.DataFrame(rows).T.sort_index()
    yr = a.index // 12
    for k in K4:  # as load() in script 08
        rho = a[f"rho_{k}"].groupby(yr).transform("mean").fillna(0.0)
        sig = a[f"sig_{k}"]
        rem = np.minimum(rho, 0.9 * sig.clip(lower=0))
        a[f"rho_{k}"] = rho
        a[f"cn_{k}"] = a[f"c_{k}"] - rem * n[k].reindex(a.index - H).to_numpy()
        a[f"sn_{k}"] = sig - rem
    return a, n


def mexico_stats(v: np.ndarray, meta: dict, s08) -> dict:
    a, n = mexico_tables(v, meta)
    return collect("Mexico", s08.decompose(a, n, s08.PRE[0], s08.PRE[1], "2009-2019"))


# ------------------------------------------------------------------ driver

_S = {}


def _stats(args):
    country, v, meta = args
    if country == "Chile":
        if "s04" not in _S:
            _S["s04"] = script("04_insouts_chile.py")
        return chile_stats(v, meta, _S["s04"])
    if "s08" not in _S:
        _S["s08"] = script("08_insouts_mexico.py")
    return mexico_stats(v, meta, _S["s08"])


def check(chile, mexico) -> None:
    cells, mt, G, meta = chile
    df = chile_table(cells.draw(mt, np.ones(G)), meta)
    ref = pd.read_csv(TABLES / "insouts_chile_monthly.csv", index_col=0).drop(columns="date")
    cols = [c for c in ref.columns if c != "n_matched"]
    gap = (df[cols].astype(float) - ref[cols]).abs().max().max()
    print(f"Chile: max |monthly table - insouts_chile_monthly.csv| = {gap:.2e}")
    for name, (cells, mt, G, meta), f, per in (
            ("Chile", chile, "insouts_chile_betas.csv", "2012-2019"),
            ("Mexico", mexico, "mexico_betas.csv", "2009-2019")):
        st = _stats((name, cells.draw(mt, np.ones(G)), meta))
        b = pd.read_csv(TABLES / f)
        b = b[(b["period"] == per) & b["series"].isin(list(SERIES))]
        gap = max(abs(st[f"{name}|{r['source']}|{SERIES[r['series']][0]}: {m}"] - r[m])
                  for _, r in b.iterrows() for m in SERIES[r["series"]][1])
        print(f"{name}: max |beta - {f}| over {len(b)} series = {gap:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    chile = chile_cells()
    print(f"Chile: {chile[2]} households, {chile[1].nnz} nonzero sums, {time.time() - t0:.0f}s", flush=True)
    mexico = mexico_cells()
    print(f"Mexico: {mexico[2]} households, {mexico[1].nnz} nonzero sums, {time.time() - t0:.0f}s", flush=True)
    check(chile, mexico)
    if args.check:
        return
    streams = dict(zip(("Chile", "Mexico"), np.random.SeedSequence(20261204).spawn(2)))
    tasks = []
    for name, (cells, mt, G, meta) in (("Chile", chile), ("Mexico", mexico)):
        rng = np.random.default_rng(streams[name])  # one independent stream per country
        tasks.append((name, cells.draw(mt, np.ones(G)), meta))  # draw 0: the sample itself
        for _ in range(args.draws):
            counts = rng.multinomial(G, np.full(G, 1.0 / G)).astype(float)
            tasks.append((name, cells.draw(mt, counts), meta))
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(_stats, tasks, chunksize=8))
    rows = []
    for (name, _, _), st in zip(tasks, res):
        rows.append(dict(country=name, **st))
    out = []
    for name in ("Chile", "Mexico"):
        x = pd.DataFrame([{k.split("|", 1)[1]: val for k, val in r.items() if k != "country"}
                          for r in rows if r["country"] == name])
        sums = {}
        for short, margins in SERIES.values():  # all outflow margins, all inflow margins
            for src in ("cross-section", "net of renewals", "panel"):
                for side in ("outflow", "inflow"):
                    sums[f"{src}|{short}: {side}s"] = sum(x[f"{src}|{short}: {m}"] for m in margins
                                                         if m.startswith(side))
        x = pd.concat([x, pd.DataFrame(sums)], axis=1)
        gaps = {}
        for short, margins in SERIES.values():
            margins = margins + ["outflows", "inflows"]
            for m in margins:
                for src in ("cross-section", "net of renewals"):  # minus the panel
                    gaps[f"{src}|{short}: gap {m}"] = x[f"{src}|{short}: {m}"] - x[f"panel|{short}: {m}"]
        x = pd.concat([x, pd.DataFrame(gaps)], axis=1)
        x.insert(0, "draw", np.arange(len(x)))
        x.insert(0, "country", name)
        out.append(x)
    draws = pd.concat(out, ignore_index=True)
    draws.to_csv(TABLES / "bootstrap_draws.csv", index=False)
    summ = []
    for name, x in draws.groupby("country"):
        point, b = x.iloc[0], x.iloc[1:]
        for col in x.columns[2:]:
            if b[col].notna().sum() == 0:
                continue
            src, stat = col.split("|")
            summ.append(dict(country=name, source=src, stat=stat, point=point[col], se=b[col].std(),
                             lo=b[col].quantile(0.025), hi=b[col].quantile(0.975),
                             share_positive=(b[col] > 0).mean()))
    summ = pd.DataFrame(summ)
    summ.to_csv(TABLES / "bootstrap_summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(summ.round(3).to_string(index=False))
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
