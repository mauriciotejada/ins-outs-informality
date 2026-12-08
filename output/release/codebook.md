# Ins and outs of informality: released series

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
