# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 3: exit hazards in Chile from spell dates (h = 3 and h = 1, no calendar correction) and
from matched pairs (Table F.1; P_kk for the bound in Table 1).

Writes output/tables/exit_rates_monthly.csv and exit_rates_summary.csv.
"""

import pandas as pd

from insouts.data import load_monthly
from insouts.paths import DERIVED, TABLES
from insouts.rates import EXIT_STATES, cross_section_rates, panel_rates, tm_to_date

FIRST_YEAR = 2010


def main() -> None:
    df = load_monthly(first_year=FIRST_YEAR)
    cs3 = cross_section_rates(df, h=3)
    cs1 = cross_section_rates(df, h=1)
    pr = panel_rates(pd.read_parquet(DERIVED / "panel_t_t3.parquet"))
    res = cs3.join(cs1, how="outer").join(pr, how="outer")
    res.insert(0, "date", tm_to_date(res.index))
    res.to_csv(TABLES / "exit_rates_monthly.csv")

    # Summary over months where every measure exists (panel available from 2012).
    common = res.dropna(subset=[f"job_exit_{k}" for k in EXIT_STATES] + [f"cs3_{k}" for k in EXIT_STATES])
    rows = []
    for k in EXIT_STATES:
        c = common
        rows.append({
            "state": k,
            "cross-section, 3m window": c[f"cs3_{k}"].mean(),
            "cross-section, 1m window": c[f"cs1_{k}"].mean(),
            "panel job exit": c[f"job_exit_{k}"].mean(),
            "panel state exit (logm)": c.loc[c["embeddable"], f"state_exit_{k}"].mean(),
            "in-place inflow (share of n_k)": c[f"inplace_{k}"].mean(),
            "new spell within k (share of n_k)": c[f"newjob_same_{k}"].mean(),
            "sd cs3": c[f"cs3_{k}"].std(),
            "sd cs1": c[f"cs1_{k}"].std(),
            "sd panel job exit": c[f"job_exit_{k}"].std(),
        })
    summary = pd.DataFrame(rows).set_index("state")
    summary.to_csv(TABLES / "exit_rates_summary.csv")
    pd.set_option("display.width", 200)
    print(f"months with all measures: {len(common)}  ({common['date'].min():%Y-%m} to {common['date'].max():%Y-%m})")
    print(f"embeddable 5-state matrices: {common['embeddable'].mean():.0%}")
    print("\nMonthly exit hazards (averages):")
    print(summary.round(4).to_string())
    print("\nCorrelation over time, cross-section (3m) vs panel job exit, 12-month moving averages:")
    for k in EXIT_STATES:
        a = common[f"cs3_{k}"].rolling(12, center=True).mean()
        b = common[f"job_exit_{k}"].rolling(12, center=True).mean()
        print(f"  {k}: {a.corr(b):.2f}")


if __name__ == "__main__":
    main()
