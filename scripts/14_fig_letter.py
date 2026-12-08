# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 5, 2026

"""Step 14: exit hazards of Table 1 window by window (Figure 1 of the letter).

For formal and informal wage jobs in Chile and Mexico, the hazard from spell dates (sigma_k),
the panel's exit hazard (q_k) and the bound of Proposition 1(c), -(1/h) ln P_kk, on the windows
of Table 1: Chile, three-month windows starting January 2012 to September 2019; Mexico,
three-month windows from the fourth to the first quarter, ending in 2010-2020 (jobs are dated
only in the first quarter), averaged over the three windows of each year. Also writes, for the
four states, the share of windows in which the hazard from spell dates is below the panel's
hazard and below the bound (quoted in the letter).

Reads output/tables/{insouts_chile_monthly,exit_rates_monthly,mexico_windows}.csv (scripts 03,
04 and 07). Writes output/figures/letter_hazards.{pdf,png} and
output/tables/letter_window_shares.csv.
Usage: uv run python scripts/14_fig_letter.py
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from insouts.paths import FIGURES, TABLES

H = 3
STATES = ["F", "I", "S", "U"]
SHOWN = {"F": "Formal wage jobs", "I": "Informal wage jobs"}
COLORS = {"dates": "#257de0", "panel": "#f47230", "bound": "#4d4d4d"}  # as in figures E.1, E.2
LABELS = {"dates": r"Dates, $\sigma_k$", "panel": r"Panel, $q_k$",
          "bound": r"Bound, $-\frac{1}{h}\ln P_{kk}$"}
INK2 = "#666666"
plt.rcParams["pdf.fonttype"] = 42  # TrueType fonts in the PDF, as publishers require


def chile() -> pd.DataFrame:
    """Chilean windows of Table 1, dated by the month in which they end."""
    c = pd.read_csv(TABLES / "insouts_chile_monthly.csv", parse_dates=["date"])
    e = pd.read_csv(TABLES / "exit_rates_monthly.csv", parse_dates=["date"])
    keep = lambda d: d[(d["date"] >= "2012-01-01") & (d["date"] < "2019-10-01")]
    d = keep(c).merge(keep(e)[["date"] + [f"P_stay_{k}" for k in STATES]], on="date")
    out = pd.DataFrame({"date": d["date"] + pd.DateOffset(months=H)})
    for k in STATES:
        out[f"dates_{k}"] = d[f"sig_{k}"].to_numpy()
        out[f"panel_{k}"] = d[f"q_{k}"].to_numpy()
        out[f"bound_{k}"] = (-np.log(d[f"P_stay_{k}"]) / H).to_numpy()
    return out


def mexico() -> pd.DataFrame:
    """Mexican windows of Table 1 (three months, ending in the first quarter of 2010-2020)."""
    w = pd.read_csv(TABLES / "mexico_windows.csv", parse_dates=["date"])
    yr = w["T"] // 12
    w = w[(w["h"] == H) & w["sig_F"].notna() & (yr >= 2010) & (yr <= 2020)]
    out = pd.DataFrame({"date": w["date"].to_numpy()})
    for k in STATES:
        out[f"dates_{k}"] = w[f"sig_{k}"].to_numpy()
        out[f"panel_{k}"] = w[f"q_{k}"].to_numpy()
        out[f"bound_{k}"] = (-np.log(w[f"Pstay_{k}"]) / H).to_numpy()
    return out


def shares(df: pd.DataFrame, country: str) -> pd.DataFrame:
    rows = []
    for k in STATES:
        rows.append(dict(country=country, state=k, windows=len(df),
                         mean_dates=df[f"dates_{k}"].mean(), mean_panel=df[f"panel_{k}"].mean(),
                         mean_bound=df[f"bound_{k}"].mean(),
                         below_panel=(df[f"dates_{k}"] < df[f"panel_{k}"]).mean(),
                         below_bound=(df[f"dates_{k}"] < df[f"bound_{k}"]).mean()))
    return pd.DataFrame(rows)


def style(ax) -> None:
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(bottom=0)


def figure(ch: pd.DataFrame, mx: pd.DataFrame) -> None:
    mx_year = mx.assign(year=mx["date"].dt.year).groupby("year").mean(numeric_only=True)
    mx_year.index = pd.to_datetime({"year": mx_year.index, "month": 2, "day": 15})
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6))
    for i, (country, d) in enumerate([("Chile", ch.set_index("date")), ("Mexico", mx_year)]):
        for j, k in enumerate(SHOWN):
            ax = axes[i, j]
            for src in ("dates", "panel", "bound"):
                ax.plot(d.index, d[f"{src}_{k}"], color=COLORS[src], lw=1.3 if src != "bound" else 1.1,
                        ls="--" if src == "bound" else "-",
                        marker="o" if country == "Mexico" else None, ms=3.2,
                        label=LABELS[src])
            style(ax)
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.set_title(f"{country}: {SHOWN[k].lower()}", fontsize=9, loc="left")
            if j == 0:
                ax.set_ylabel("monthly exit hazard", fontsize=8, color=INK2)
    # direct labels where the three lines are apart: Chile, informal wage jobs
    ax = axes[0, 1]
    x = ch["date"].iloc[-1] + pd.DateOffset(months=1)
    last = ch.iloc[-6:].mean(numeric_only=True)
    ax.annotate("dates", (x, last["dates_I"]), fontsize=7, color="#333333", va="center")
    ax.annotate("panel", (x, last["panel_I"] + 0.012), fontsize=7, color="#333333", va="center")
    ax.annotate("bound", (x, last["bound_I"] - 0.012), fontsize=7, color="#333333", va="center")
    ax.set_xlim(right=x + pd.DateOffset(months=14))
    axes[0, 0].set_xlim(ax.get_xlim())  # same time axis for the two Chilean panels
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"letter_hazards.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ch, mx = chile(), mexico()
    s = pd.concat([shares(ch, "Chile"), shares(mx, "Mexico")])
    s.to_csv(TABLES / "letter_window_shares.csv", index=False, float_format="%.4f")
    print(s.round(3).to_string(index=False))
    figure(ch, mx)
    print("wrote", FIGURES / "letter_hazards.pdf")


if __name__ == "__main__":
    main()
