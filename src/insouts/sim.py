# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Micro-simulation of the spell model under a rotating survey design (Appendix C).

Workers move in continuous time with rates constant within calendar months: new-spell moves
``lam[m, j, k]``, renewals ``rho[m, k]`` and clock-preserving moves ``mu[m, j, k]``. Each person
is interviewed ``n_visits`` times, ``rotation`` months apart, on a uniform day of the month;
spell starts are recorded in calendar months. Reporting errors are added to the records with
``misreport_states`` and ``misreport_dates``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, null_space

N_VISITS = 6
ROTATION = 3


@dataclass
class DGP:
    states: list[str]
    lam: np.ndarray  # (T, K, K), zero diagonal
    rho: np.ndarray  # (T, K)
    mu: np.ndarray  # (T, K, K), zero diagonal

    @property
    def T(self) -> int:
        return self.lam.shape[0]

    @property
    def K(self) -> int:
        return len(self.states)

    def sigma(self) -> np.ndarray:
        """Spell-exit hazards, (T, K)."""
        return self.lam.sum(2) + self.rho + self.mu.sum(2)

    def generator(self, m: int) -> np.ndarray:
        G = self.lam[m] + self.mu[m]
        return G - np.diag(G.sum(1))

    def stocks(self) -> np.ndarray:
        """Population distribution at the start of each month, (T + 1, K); stationary at 0."""
        Q0 = self.generator(0)
        pi = null_space(Q0.T)[:, 0]
        n = np.empty((self.T + 1, self.K))
        n[0] = pi / pi.sum()
        for m in range(self.T):
            n[m + 1] = n[m] @ expm(self.generator(m))
        return n


def cycle(T: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Business-cycle index x (about +/-1, with a sharp recession) and a seasonal s(t)."""
    t = np.arange(T) - start
    x = 0.6 * np.sin(2 * np.pi * t / 90) + 0.4 * np.sin(2 * np.pi * t / 37 + 1.3)
    x = x - 1.5 * np.exp(-(((t - 110) / 4.0) ** 2))
    s = np.sin(2 * np.pi * t / 12)
    return x, s


# ---------------------------------------------------------------- simulation

def _advance(W, tot, cal, state, start, t, t_stop, rng, K):
    """Move everyone from t to t_stop (within one calendar month), applying all events."""
    act = np.nonzero(t < t_stop)[0]
    while act.size:
        rate = tot[cal[act], state[act]]
        tau = rng.exponential(1.0, act.size) / np.maximum(rate, 1e-300)
        tn = t[act] + tau
        hit = tn < t_stop[act]
        a, tn = act[hit], tn[hit]
        if a.size == 0:
            break
        cw = W[cal[a], state[a]]
        u = rng.random(a.size) * cw[:, -1]
        ev = (cw < u[:, None]).sum(1)
        new, ren, cp = ev < K, ev == K, ev > K
        i = a[new]
        state[i], start[i] = ev[new], tn[new]
        start[a[ren]] = tn[ren]
        i = a[cp]
        state[i] = ev[cp] - K - 1
        t[a] = tn
        act = a
    t[:] = t_stop


def simulate(dgp: DGP, n_month: int, first: int, last: int, burn: int = 6,
             seed: int = 0, rotation: int = ROTATION,
             n_visits: int = N_VISITS) -> dict[str, np.ndarray]:
    """Interview records for calendar months first..last.

    burn must be at least the longest window used for short spells. Returns pid, tm (month),
    visit, state and d (months between the interview month and the spell's start month; 999 if
    the spell began before the simulation).
    """
    rng = np.random.default_rng(seed)
    K = dgp.K
    span = rotation * (n_visits - 1)
    assert first - span - burn >= 0 and last < dgp.T
    n_pop = dgp.stocks()
    per_group = n_month // n_visits
    entries = np.array([e for g in range(rotation)
                        for e in range(first + g - span, last + 1, rotation)])
    t0 = np.repeat(entries, per_group) - burn
    N = t0.size
    cum = n_pop[t0].cumsum(1)
    state = (cum < rng.random(N)[:, None]).sum(1).clip(0, K - 1)
    start = np.full(N, -np.inf)
    t = np.zeros(N)
    W = np.concatenate([dgp.lam, dgp.rho[:, :, None], dgp.mu], axis=2).cumsum(2)
    tot = W[:, :, -1]
    recs = []
    for r in range(burn + span + 1):
        cal = np.minimum(t0 + r, dgp.T - 1)  # months after `last` are never recorded
        if r >= burn and (r - burn) % rotation == 0:
            _advance(W, tot, cal, state, start, t, r + rng.random(N), rng, K)
            keep = np.nonzero((t0 + r >= first) & (t0 + r <= last))[0]
            d = np.where(np.isfinite(start[keep]), r - np.floor(start[keep]), 999).astype(int)
            recs.append(dict(pid=keep, tm=cal[keep], visit=np.full(keep.size, (r - burn) // rotation),
                             state=state[keep].copy(), d=d))
        if r < burn + span:
            _advance(W, tot, cal, state, start, t, np.full(N, r + 1.0), rng, K)
    return {k: np.concatenate([x[k] for x in recs]) for k in recs[0]}


# ---------------------------------------------------------------- reporting error

def misreport_states(state: np.ndarray, E: np.ndarray, rng) -> np.ndarray:
    """Reported states drawn from row `state` of E, independently at each interview."""
    K = len(E)
    return (E.cumsum(1)[state] < rng.random(state.size)[:, None]).sum(1).clip(0, K - 1)


def misreport_dates(d: np.ndarray, kind: str, p: float, rng) -> np.ndarray:
    """Reported months since the spell began; a share p misreports, independently each time.

    "noise" moves the start by -2, -1, +1 or +2 months; "heap" rounds the duration to the nearest
    of 3, 6, 12, 24, ... months (0 and 1 kept, ties up); "telescope" reports the start one month
    late. Spells that began before the simulation (d = 999) are unchanged.
    """
    out = d.copy()
    hit = (rng.random(d.size) < p) & (d < 999)
    if kind == "noise":
        e = rng.choice(np.array([-2, -1, 1, 2]), d.size)
        out[hit] = np.maximum(d[hit] + e[hit], 0)
    elif kind == "heap":
        grid = np.concatenate([[3, 6], np.arange(12, 1000, 12)])
        x = d[hit]
        j = np.searchsorted(grid, x).clip(1, len(grid) - 1)
        lo, hi = grid[j - 1], grid[j]
        r = np.where(x - lo < hi - x, lo, hi)
        out[hit] = np.where(x <= 1, x, r)
    elif kind == "telescope":
        out[hit] = np.maximum(d[hit] - 1, 0)
    else:
        raise ValueError(kind)
    return out


# ---------------------------------------------------------------- moments

def short_weight(d: np.ndarray, h: int) -> np.ndarray:
    """Weight of 'the spell began after the interview h months earlier' (half rule)."""
    return np.where(d <= h - 1, 1.0, np.where(d == h, 0.5, 0.0))


def moments(rec: dict, K: int, T: int, reported: bool = False, h_panel: int = 3, hs=(1, 3),
            d_key: str = "d"):
    """Monthly moments from interview records: counts cnt[t, k], short spells short[h][t, k]
    for h in hs, and matched pairs P[t, j, k] from t to t + h_panel. reported=True uses
    rec["rep"]; d_key names the field with the months since the spell began."""
    st = rec["rep"] if reported else rec["state"]
    tm, d = rec["tm"], rec[d_key]
    idx = tm * K + st
    cnt = np.bincount(idx, minlength=T * K).reshape(T, K)
    short = {h: np.bincount(idx, weights=short_weight(d, h), minlength=T * K).reshape(T, K)
             for h in hs}
    o = np.lexsort((rec["visit"], rec["pid"]))
    pair = (rec["pid"][o][1:] == rec["pid"][o][:-1])
    i0, i1 = o[:-1][pair], o[1:][pair]
    assert np.all(tm[i1] - tm[i0] == h_panel)
    pidx = (tm[i0] * K + st[i0]) * K + st[i1]
    P = np.bincount(pidx, minlength=T * K * K).reshape(T, K, K)
    return dict(cnt=cnt, short=short, P=P)


def window_truth(x: np.ndarray, t: int, h: int) -> np.ndarray:
    """Average of a monthly rate over the window from an interview in month t to one in t+h
    (interview days uniform: end months get weight 1/2)."""
    w = np.ones(h + 1)
    w[0] = w[-1] = 0.5
    return np.tensordot(w / h, x[t:t + h + 1], axes=(0, 0))
