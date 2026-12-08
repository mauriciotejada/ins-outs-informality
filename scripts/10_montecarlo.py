# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 10: stylized Monte Carlo (Appendix C, Tables C.1 and C.2).

Three dated states, a stable job F, a marginal job I and non-employment U, with state-exit
hazards q = (0.02, 0.08, 0.25) and renewals rho = (0.01, 0.04, 0) at the mean of a business
cycle that moves the flows (sim.cycle). 30,000 people per monthly cross-section are interviewed
twice, h months apart. Designs vary h, the marginal share of wage jobs and within-job changes;
variants misreport states or start dates. Each window gives sigma_k and c_k from spell dates and
q_k and inflows from Q = logm(P)/h, compared with the truth, and the decomposition of I/(F+I).
Writes output/tables/mc_stylized{,_summary,_designs}.csv.
Usage: uv run python scripts/10_montecarlo.py --reps 200 --workers 6
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import logm, null_space
from scipy.optimize import brentq

from insouts import decomp
from insouts import estimators as est
from insouts.paths import TABLES
from insouts.sim import DGP, cycle, misreport_dates, misreport_states, moments, simulate, window_truth

STATES = ["F", "I", "U"]
F, I, U = range(3)
K = 3
Q0 = np.array([0.02, 0.08, 0.25])
RHO0 = np.array([0.01, 0.04, 0.0])
B = np.array([[0.0, -0.30, -0.30], [-0.10, 0.0, -0.10], [0.35, 0.10, 0.0]])  # cyclical loadings
FIRST, LAST = 30, 197  # interview months; windows start in FIRST .. LAST - h
T = LAST + 2
N_MONTH = 30_000


def variant(name, eps=0.0, kind=None, p=0.0):
    return dict(name=name, eps=eps, kind=kind, p=p)


NONE, E05 = variant("no error"), variant("states 5%", eps=0.05)
DESIGNS = {
    "h=3": dict(h=3, share=0.2, mu=0.0, variants=[
        NONE, variant("states 2%", eps=0.02), E05, variant("states 10%", eps=0.10),
        variant("dates: noise", kind="noise", p=0.3), variant("dates: heaping", kind="heap", p=0.3),
        variant("dates: telescoping", kind="telescope", p=0.2),
        variant("states 5% + telescoping", eps=0.05, kind="telescope", p=0.2)]),
    "h=1": dict(h=1, share=0.2, mu=0.0, variants=[NONE, E05]),
    "h=12": dict(h=12, share=0.2, mu=0.0, variants=[
        NONE, E05, variant("dates: heaping", kind="heap", p=0.3),
        variant("dates: telescoping", kind="telescope", p=0.2)]),
    "h=3, share 0.5": dict(h=3, share=0.5, mu=0.0, variants=[NONE, E05]),
    "h=3, within-job changes": dict(h=3, share=0.2, mu=0.01, variants=[NONE, E05]),
}


# ------------------------------------------------------------------ economy

def shares(s: float) -> np.ndarray:
    """Destination shares of state exits; s is the share of U exits that go to F."""
    return np.array([[0.0, 0.25, 0.75], [0.125, 0.0, 0.875], [s, 1.0 - s, 0.0]])


def steady(s: float, mu: float) -> np.ndarray:
    G = shares(s) * Q0[:, None]
    G[I, F] += mu
    G -= np.diag(G.sum(1))
    pi = null_space(G.T)[:, 0]
    return pi / pi.sum()


def make_dgp(share: float, mu: float) -> tuple[DGP, float]:
    s = brentq(lambda z: steady(z, mu)[I] / steady(z, mu)[:2].sum() - share, 1e-6, 1 - 1e-6)
    x, _ = cycle(T, FIRST)
    lam = (shares(s) * Q0[:, None])[None] * np.exp(x[:, None, None] * B[None])
    m = np.zeros((T, K, K))
    m[:, I, F] = mu
    return DGP(STATES, lam, np.tile(RHO0, (T, 1)), m), s


def truth(dgp: DGP) -> dict[str, np.ndarray]:
    """Monthly true rates and flows (length T) and stocks at the start of each month."""
    n = dgp.stocks()
    nbar = (n[:-1] + n[1:]) / 2
    move = dgp.lam + dgp.mu
    return dict(n=n, sig=dgp.sigma(), q=move.sum(2),
                inn=np.einsum("tj,tjk->tk", nbar, move),
                c=np.einsum("tj,tjk->tk", nbar, dgp.lam) + dgp.rho * nbar)


def true_betas(tr: dict, flow: str, rate: str) -> dict[str, float]:
    sl, st = slice(FIRST, LAST), slice(FIRST, LAST + 1)
    return decomp.informality(tr["n"][st, F], tr["n"][st, I], tr[flow][sl, F], tr[rate][sl, F],
                              tr[flow][sl, I], tr[rate][sl, I], 1, exact=False)


# ------------------------------------------------------------------ one replication

def measure(rec: dict, h: int) -> dict[str, np.ndarray]:
    m = moments(rec, K, LAST + 1, reported=True, h_panel=h, hs=(h,), d_key="d_rep")
    cnt = m["cnt"][FIRST:LAST + 1].astype(float)
    tot = cnt.sum(1, keepdims=True)
    n, s = cnt / tot, m["short"][h][FIRST:LAST + 1] / tot
    W = LAST - h - FIRST + 1
    n0, n1, s1 = n[:W], n[h:h + W], s[h:h + W]
    sig = est.shimer(n0, n1, s1, h, calendar=True)
    c = est.inflow_volume(s1, sig, h)
    q, inn = np.empty((W, K)), np.empty((W, K))
    for w in range(W):
        P = m["P"][FIRST + w].astype(float)
        off = np.clip(np.real(logm(P / P.sum(1, keepdims=True))) / h, 0.0, None)
        np.fill_diagonal(off, 0.0)
        q[w], inn[w] = off.sum(1), n0[w] @ off
    return dict(n=n, sig=sig, c=c, q=q, inn=inn)


def one_task(task):
    rep, dname = task
    D = DESIGNS[dname]
    h = D["h"]
    dgp, _ = make_dgp(D["share"], D["mu"])
    tr = truth(dgp)
    seed = 1000 * (list(DESIGNS).index(dname) + 1) + rep
    rec = simulate(dgp, N_MONTH, FIRST, LAST, burn=h + 2, seed=seed, rotation=h, n_visits=2)
    W = LAST - h - FIRST + 1
    wins = np.arange(FIRST, FIRST + W)
    tw = {k: np.array([window_truth(tr[k], t, h) for t in wins]) for k in ("sig", "c", "q", "inn")}
    # true contributions of each estimator's margins: spell flows (c, sigma), state flows (inn, q)
    bt = {"spell": true_betas(tr, "c", "sig"), "panel": true_betas(tr, "inn", "q")}
    rows = []
    for vi, v in enumerate(D["variants"]):
        rng = np.random.default_rng(900_000 + 1000 * vi + seed)
        E = np.eye(K)
        E[F, F] = E[I, I] = 1 - v["eps"]
        E[F, I] = E[I, F] = v["eps"]
        rec["rep"] = misreport_states(rec["state"], E, rng) if v["eps"] else rec["state"]
        rec["d_rep"] = misreport_dates(rec["d"], v["kind"], v["p"], rng) if v["kind"] else rec["d"]
        m = measure(rec, h)
        base = dict(rep=rep, design=dname, variant=v["name"])
        for key in ("sig", "c", "q", "inn"):
            err = m[key] - tw[key]
            for k in range(K):
                rows.append(dict(base, measure=key, param=STATES[k], est=m[key][:, k].mean(),
                                 true=tw[key][:, k].mean(), rmse=np.sqrt((err[:, k] ** 2).mean())))
        n = m["n"]
        for src, cin, cout, exact in (("spell", "c", "sig", True), ("panel", "inn", "q", False)):
            b = decomp.informality(n[:, F], n[:, I], m[cin][:, F], m[cout][:, F], m[cin][:, I],
                                   m[cout][:, I], h, exact)
            for name, val in b.items():
                rows.append(dict(base, measure=f"beta {src}", param=name, est=val,
                                 true=bt[src].get(name, np.nan) if name != "fit" else 1.0,
                                 rmse=np.nan))
    return rows


# ------------------------------------------------------------------ driver

def design_table() -> pd.DataFrame:
    """Steady-state stocks, true betas and the misreporting terms of Proposition 2."""
    rows = []
    for dname, D in DESIGNS.items():
        dgp, s = make_dgp(D["share"], D["mu"])
        tr = truth(dgp)
        n = steady(s, D["mu"])
        r = dict(design=dname, h=D["h"], share=D["share"], mu=D["mu"], s_UF=s,
                 n_F=n[F], n_I=n[I], n_U=n[U])
        for tag, (flow, rate) in {"state": ("inn", "q"), "spell": ("c", "sig")}.items():
            for name, val in true_betas(tr, flow, rate).items():
                r[f"beta {tag}: {name}"] = val
        for v in D["variants"]:
            if v["eps"]:
                e = v["eps"]
                nu_F = n[I] * e / (n[F] * (1 - e) + n[I] * e)
                nu_I = n[F] * e / (n[I] * (1 - e) + n[F] * e)
                r[f"spurious F, {v['name']}"] = (e + nu_F) / D["h"]
                r[f"spurious I, {v['name']}"] = (e + nu_I) / D["h"]
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["design", "variant", "measure", "param"], sort=False)
    out = g.agg(true=("true", "mean"), mean=("est", "mean"), sd=("est", "std"),
                p05=("est", lambda x: x.quantile(0.05)), p95=("est", lambda x: x.quantile(0.95)),
                rmse_window=("rmse", "mean")).reset_index()
    out["rel_bias"] = out["mean"] / out["true"] - 1
    out["rel_rmse"] = out["rmse_window"] / out["true"].abs()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_rows", 600, "display.max_columns", 40)
    dt = design_table()
    dt.to_csv(TABLES / "mc_stylized_designs.csv", index=False)
    print(dt.round(4).T.to_string())
    order = sorted(DESIGNS, key=lambda d: -DESIGNS[d]["h"])  # long simulations first
    tasks = [(rep, d) for rep in range(args.reps) for d in order]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one_task, tasks, chunksize=1)):
            rows += r
            if i % 50 == 0:
                print(f"task {i}/{len(tasks)}: {time.time() - t0:.0f}s elapsed", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "mc_stylized.csv", index=False)
    s = summarize(df)
    s.to_csv(TABLES / "mc_stylized_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
