# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Ins-and-outs decomposition on consecutive monthly windows (Appendix B).

A window of length h maps n(t) into n(t + h) = n(t) exp(-h out) + c (1 - exp(-h o)) / o, with
inflow c and exit hazard o. For hazards from spell dates (exact=True), out = o - ln(sinh o / o)/h
undoes the calendar-dating correction, so the map reproduces the observed stock. The h
interleaved chains give a monthly path; a counterfactual holds one margin at its mean, and the
contribution of margin x is beta_x = cov(D12 ybar, D12 ybar^x) / var(D12 ybar) on 12-month
changes of 12-month averages (Fujita and Ramey, 2009). Used by the Monte Carlo (script 10) and
the three-month Mexican panel (script 08).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MARGINS = ["inflow F", "outflow F", "inflow I", "outflow I"]


def step(n, c, o, h: int, exact: bool):
    out = o - np.log(np.sinh(o) / o) / h if exact else o
    return n * np.exp(-h * out) + c * -np.expm1(-h * o) / o


def propagate(n_obs: np.ndarray, c: np.ndarray, o: np.ndarray, h: int, exact: bool) -> np.ndarray:
    """Predicted stock at t + h for windows t = 0..W-1; chains start at the observed stock.

    n_obs has at least W entries; the result has W + h entries, the first h of them NaN.
    """
    W = len(c)
    out = np.full(W + h, np.nan)
    for r in range(min(h, W)):
        n = n_obs[r]
        for t in range(r, W, h):
            n = step(n, c[t], o[t], h, exact)
            out[t + h] = n
    return out


def _smooth(x: np.ndarray, w: int = 12) -> pd.Series:
    return pd.Series(x).rolling(w, center=True).mean().diff(w)


def beta(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _smooth(a), _smooth(b)
    ok = a.notna() & b.notna()
    return float(np.cov(a[ok], b[ok])[0, 1] / a[ok].var())


def informality(n_F, n_I, c_F, o_F, c_I, o_I, h: int, exact: bool) -> dict[str, float]:
    """Contributions of the four margins to I / (F + I), and the fit of the path.

    Each argument is an array over consecutive months: stocks at the window start, inflows and
    exit hazards of the window. Returns the four betas, their sum, and the correlation between
    the 12-month changes of the predicted and the observed ratio.
    """
    hold = lambda x: np.full_like(x, np.nanmean(x))
    sims = {}
    for k, n, c, o in (("F", n_F, c_F, o_F), ("I", n_I, c_I, o_I)):
        sims[k] = {"both": propagate(n, c, o, h, exact),
                   "in": propagate(n, c, hold(o), h, exact),
                   "out": propagate(n, hold(c), o, h, exact)}
    F, I = sims["F"], sims["I"]
    ratio = I["both"] / (F["both"] + I["both"])
    Fbar, Ibar = np.nanmean(F["both"]), np.nanmean(I["both"])
    cf = {"inflow F": Ibar / (F["in"] + Ibar), "outflow F": Ibar / (F["out"] + Ibar),
          "inflow I": I["in"] / (Fbar + I["in"]), "outflow I": I["out"] / (Fbar + I["out"])}
    out = {m: beta(ratio, cf[m]) for m in MARGINS}
    out["sum"] = sum(out[m] for m in MARGINS)
    W = len(c_F)
    obs = np.full(W + h, np.nan)
    m = min(len(n_F), W + h)
    obs[:m] = (n_I / (n_F + n_I))[:m]
    a, b = _smooth(obs), _smooth(ratio)
    ok = a.notna() & b.notna()
    out["fit"] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan
    return out


def composition(n: dict, c: dict, o: dict, h: int, exact: bool) -> dict[str, dict[str, float]]:
    """Contributions of the inflow and exit hazard of each sector to its share of employment.

    n, c, o map each sector (e.g. F, I, S) to arrays as in `informality`. For the share of sector
    j, the counterfactual for a margin of sector k moves that margin of k and holds every other
    sector at the mean of its path. Returns, for each j, the betas of all margins, the sums of
    the outflow and of the inflow margins, and the fit.
    """
    hold = lambda x: np.full_like(x, np.nanmean(x))
    K = list(n)
    sims = {k: {"both": propagate(n[k], c[k], o[k], h, exact),
                "in": propagate(n[k], c[k], hold(o[k]), h, exact),
                "out": propagate(n[k], hold(c[k]), o[k], h, exact)} for k in K}
    bars = {k: np.nanmean(sims[k]["both"]) for k in K}
    tot = sum(sims[k]["both"] for k in K)
    W = len(c[K[0]])
    res = {}
    for j in K:
        y = sims[j]["both"] / tot
        out = {}
        for k in K:
            for x, name in (("in", "inflow"), ("out", "outflow")):
                part = {m: sims[m][x] if m == k else bars[m] for m in K}
                out[f"{name} {k}"] = beta(y, part[j] / sum(part.values()))
        for side in ("outflow", "inflow"):
            out[f"{side}s"] = sum(out[f"{side} {k}"] for k in K)
        obs = np.full(W + h, np.nan)
        m = min(len(n[j]), W + h)
        obs[:m] = (n[j] / sum(n[k] for k in K))[:m]
        a, b = _smooth(obs), _smooth(y)
        ok = a.notna() & b.notna()
        out["fit"] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan
        res[j] = out
    return res
