# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Estimators. Rates are monthly, stocks are population shares, h is the window in months.

    shimer           spell-exit hazard from stocks and spell dates, equation (1)
    inflow_volume    inflow into new spells, equation (2)
    panel_estimator  rates from panel transition matrices (Proposition A.2)
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import logm


def shimer(n0, n1, s1, h, calendar=False):
    """sigma_k = -(1/h) ln[(n_k(t+h) - s_k(t+h)) / n_k(t)].

    calendar=True removes the bias from start dates recorded in calendar months
    (Proposition D.1): plim = sigma - ln(sinh(sigma)/sigma)/h, solved by fixed-point iteration.
    """
    raw = -np.log((n1 - s1) / n0) / h
    if not calendar:
        return raw
    sig = np.array(raw, dtype=float)
    ok = np.isfinite(sig) & (sig > 1e-6)
    for _ in range(50):
        sig = np.where(ok, raw + np.log(np.sinh(np.where(ok, sig, 1.0)) / np.where(ok, sig, 1.0)) / h, raw)
    return sig


def inflow_volume(s1, sigma, h):
    """c_k from s_k(t+h) = c_k (1 - exp(-sigma_k h)) / sigma_k."""
    x = np.asarray(sigma) * h
    return s1 * np.where(x > 1e-8, sigma / -np.expm1(-x), 1.0 / h)


def panel_estimator(Pc, Poc, h, undated=(), edge_correction=True):
    """lambda, rho, mu and Q from counts of transitions P and same-spell transitions P^o.

    Q = logm(P)/h and M = logm(P^o)/h (principal logarithms); moves into undated states are
    new-spell moves. Spells that begin after the interview in the month of the first interview
    count as old (rates.panel_old), about 1/(2h) of renewals; edge_correction scales rho by
    2h/(2h-1).
    """
    n = Pc.sum(1, keepdims=True)
    P, Po = Pc / n, Poc / n
    Q = np.real(logm(P)) / h
    M = np.real(logm(Po)) / h
    K = len(P)
    off = ~np.eye(K, dtype=bool)
    lam = np.where(off, Q - M, 0.0)
    mu = np.where(off, M, 0.0)
    for u in undated:
        lam[:, u] += mu[:, u]
        mu[:, u] = 0.0
    rho = -np.diag(M) - lam.sum(1) - mu.sum(1)
    if edge_correction:
        rho = rho * 2 * h / (2 * h - 1)
    for u in undated:
        rho[u] = 0.0
    return lam, rho, mu, Q
