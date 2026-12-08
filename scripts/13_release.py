# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 13: series for public release, from the outputs of scripts 04 and 07.

Writes output/release/chile_monthly.csv, mexico_windows.csv and codebook.md; one row per window,
all rates monthly.
"""

import pandas as pd

from insouts.paths import PROJECT, TABLES

RELEASE = PROJECT / "output" / "release"
K4 = ["F", "I", "S", "U"]
RENAME = {"sig": "sigma", "c": "inflow", "q": "panel_q", "in": "panel_inflow", "rho": "panel_rho"}

CODEBOOK = """# Ins and outs of informality: released series

Monthly inflows and exit hazards of four labor market states, measured from the dates at which
workers report that their current job or job search began (stocks and spell dates, no panel) and
from panel transitions. States: `F` formal wage employment, `I` informal wage employment, `S`
self-employment (own-account workers and employers), `U` unemployment, `N` inactivity. Population:
people aged 15 and over. All rates are per month.

## Files

- `chile_monthly.csv`: Chile, Encuesta Nacional de Empleo (INE). One row per three-month window,
  one window starting every month from January 2010. Panel measures start in January 2012 and are
  missing for windows starting October to December 2019.
- `mexico_windows.csv`: Mexico, Encuesta Nacional de Ocupación y Empleo (INEGI). One row per
  window of 3 or 12 months. Measures from job start dates exist for windows that end in a
  quarter with the extended questionnaire (the first quarter of every year from 2009; some
  quarters in 2005-2008). Unemployment measures from search dates and three-month panel measures
  exist every quarter.

## Columns

| Column | Meaning |
|---|---|
| `window_start`, `window_end` | first and last month of the window (YYYY-MM) |
| `window_months` | length of the window, h |
| `n_k` | stock of state k as a share of the population; at the start of the window in the Chilean file, at its end in the Mexican file |
| `sigma_k` | spell-exit hazard from stocks and spell dates: minus the log of the share of the initial stock still in the same spell at the end of the window, divided by h, corrected for start dates recorded in calendar months and net of population growth |
| `inflow_k` | inflow into new spells in k per month, as a share of the population: sigma_k * s_k / (1 - exp(-h * sigma_k)), with s_k the share of the population in k at the end of the window in a spell that began within it |
| `short_k` | s_k (Mexican file) |
| `panel_q_k` | exit hazard of state k from panel transitions: row sum of the off-diagonal entries of log(P)/h, P the matrix of transitions between reported states |
| `panel_inflow_k` | inflow into state k from panel transitions: sum over j of n_j * [log(P)/h]_jk |
| `panel_rho_k` | renewal rate: new spells within state k (job-to-job moves within the state), from people reported in k at both interviews |
| `panel_pairs` | number of matched people |
| `pop_growth` | monthly growth rate of the population aged 15 and over used in sigma_k |

The letter's flows net of renewals are `sigma_k - r_k` and `inflow_k - r_k * n_k`, with `n_k`
at the start of the window and `r_k` the smaller of 0.9 * `sigma_k` and `panel_rho_k` averaged
over three windows that end in consecutive months, one per monthly subsample (in Chile, the
window and its neighbours; in Mexico, the windows that end in January, February and March of the
same year). In Mexico, search start dates often reset between interviews, so `sigma_U` and
`panel_rho_U` are not comparable with the Chilean ones.

## Source and method

Computed from the public microdata of the ENE (INE, Chile) and the ENOE (INEGI, Mexico). The
method, the variable mapping and the code are described in the letter, its online appendix and
the replication code.
"""


def ym(tm: pd.Series) -> pd.Series:
    tm = tm.astype(int)
    return (tm // 12).astype(str) + "-" + (tm % 12 + 1).astype(str).str.zfill(2)


def rename(cols) -> dict:
    out = {}
    for c in cols:
        stem, _, k = c.rpartition("_")
        if k in K4 and stem in RENAME:
            out[c] = f"{RENAME[stem]}_{k}"
        elif k in K4 and stem == "s":
            out[c] = f"short_{k}"
    return out


def chile() -> pd.DataFrame:
    d = pd.read_csv(TABLES / "insouts_chile_monthly.csv", index_col=0)
    d = d[d["sig_F"].notna()].copy()
    out = pd.DataFrame({"window_start": ym(d.index.to_series()),
                        "window_end": ym(d.index.to_series() + 3), "window_months": 3})
    stocks = [f"n_{k}" for k in K4 + ["N"]]
    rest = [c for c in d.columns if c.rpartition("_")[2] in K4 and c not in stocks]
    out = pd.concat([out, d[stocks], d[rest].rename(columns=rename(rest)),
                     d[["n_matched", "g"]].rename(columns={"n_matched": "panel_pairs", "g": "pop_growth"})],
                    axis=1)
    order = ["sigma", "inflow", "panel_q", "panel_inflow", "panel_rho"]
    cols = list(out.columns[:3]) + stocks + [f"{s}_{k}" for s in order for k in K4] \
        + ["panel_pairs", "pop_growth"]
    return out[cols].reset_index(drop=True)


def mexico() -> pd.DataFrame:
    d = pd.read_csv(TABLES / "mexico_windows.csv")
    d = d[d["h"].isin([3, 12])].copy()
    stocks = [f"n_{k}" for k in K4 + ["N"]]
    keep = [c for c in d.columns if c.rpartition("_")[2] in K4 and c not in stocks
            and c.rpartition("_")[0] in list(RENAME) + ["s"]]
    out = pd.DataFrame({"window_start": ym(d["T"] - d["h"]), "window_end": ym(d["T"]),
                        "window_months": d["h"].astype(int)})
    out = pd.concat([out, d[stocks], d[keep].rename(columns=rename(keep)),
                     d[["n_pairs", "g0"]].rename(columns={"n_pairs": "panel_pairs", "g0": "pop_growth"})],
                    axis=1)
    order = ["sigma", "inflow", "short", "panel_q", "panel_inflow", "panel_rho"]
    cols = list(out.columns[:3]) + stocks + [f"{s}_{k}" for s in order for k in K4] \
        + ["panel_pairs", "pop_growth"]
    return out[cols].sort_values(["window_months", "window_end"]).reset_index(drop=True)


def main() -> None:
    RELEASE.mkdir(parents=True, exist_ok=True)
    for name, df in (("chile_monthly", chile()), ("mexico_windows", mexico())):
        df.to_csv(RELEASE / f"{name}.csv", index=False, float_format="%.6g")
        print(name, df.shape, list(df.columns[:8]))
    (RELEASE / "codebook.md").write_text(CODEBOOK)


if __name__ == "__main__":
    main()
