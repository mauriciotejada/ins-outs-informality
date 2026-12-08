# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 12: LaTeX table bodies of the letter and its online appendix, from scripts 03-11.

Writes output/tables/tab_*.tex. Tables 1 and 2 of the letter (tab_letter_levels, tab_letter_betas)
are also written to ../letter/tables when that folder exists. Captions are in the LaTeX sources.
"""

import numpy as np
import pandas as pd

from insouts.paths import TABLES

STATES = ["F", "I", "S", "U"]
NAMES = {"F": "$F$ formal wage", "I": "$I$ informal wage", "S": "$S$ self-employed",
         "U": "$U$ unemployed"}


def pct(x: float) -> str:
    if pd.isna(x):
        return "--"
    out = f"{100 * x:.1f}"
    return "0.0" if float(out) == 0 else out  # no "-0.0"


def num(x: float, d: int = 3) -> str:
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def write(name: str, lines: list[str]) -> None:
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", TABLES / f"{name}.tex")


def chile_hazards() -> None:
    """Table F.1."""
    s = pd.read_csv(TABLES / "exit_rates_summary.csv", index_col=0)
    lines = []
    for k in STATES:
        r = s.loc[k]
        same, pi = r["panel job exit"], r["in-place inflow (share of n_k)"]
        implied = -np.log(np.exp(-3 * same) + pi) / 3
        lines.append(f"{NAMES[k]} & {num(r['cross-section, 3m window'])} & "
                     f"{num(r['cross-section, 1m window'])} & {num(same)} & "
                     f"{num(r['panel state exit (logm)'])} & {num(pi)} & {num(implied)} \\\\")
    write("tab_chile_hazards", lines)


SRC = ["cross-section", "net of renewals", "panel"]


def signed(x: float, d: int = 2) -> str:
    if pd.isna(x):
        return "--"
    out = f"{x:.{d}f}"
    return f"${0:.{d}f}$" if float(out) == 0 else f"${out}$"  # no "-0.0"


def insouts() -> None:
    """Chile: Table E.1."""
    lev = pd.read_csv(TABLES / "insouts_chile_levels.csv", index_col=0)
    lines = []
    for k in STATES:
        v = lev[k]
        lines.append(f"{NAMES[k]} & {num(v['n'])} & {num(v['c'], 4)} & {num(v['sig'])} & "
                     f"{num(v['rho'])} & {num(v['cn'], 4)} & {num(v['sn'])} & "
                     f"{num(v['in'], 4)} & {num(v['q'])} \\\\")
    write("tab_insouts_levels", lines)


# ------------------------------------------------------------------ Mexico

def mexico_levels() -> None:
    """Table E.2 (Mexico, annual windows)."""
    m = pd.read_csv(TABLES / "mexico_levels.csv").set_index(["h", "state"])
    lines = []
    for k in STATES:
        r = m.loc[(12, k)]
        lines.append(f"{NAMES[k]} & {num(r['n'])} & {num(r['c'], 4)} & {num(r['sig'])} & "
                     f"{num(r['rho'])} & {num(r['cn'], 4)} & {num(r['sn'])} & "
                     f"{num(r['in'], 4)} & {num(r['q'])} \\\\")
    write("tab_mexico_levels", lines)


def roundtrips() -> None:
    """Table F.2."""
    r = pd.read_csv(TABLES / "roundtrips.csv").set_index(["country", "path"])
    paths = [("F-I-F", "I-F-I"), ("S-I-S", "I-S-I"), ("S-N-S", "N-S-N"), ("U-N-U", "N-U-N")]
    tex = lambda p: "$" + r"\to ".join(p.split("-")) + "$"
    lines = []
    for left, right in paths:
        cells = []
        for p in (left, right):
            cells.append(tex(p))
            for ctry in ("Chile", "Mexico"):
                x = r.loc[(ctry, p)]
                cells += [num(x["ret"], 2), num(x["baseline"], 3)]
        lines.append(" & ".join(cells) + r" \\")
    write("tab_roundtrip", lines)


# ------------------------------------------------------------------ the letter

LETTER = TABLES.parents[2] / "letter" / "tables"
MARGIN_ROWS6 = [("outflow F", "Formal wage, outflow"), ("inflow F", "Formal wage, inflow"),
                ("outflow I", "Informal wage, outflow"), ("inflow I", "Informal wage, inflow"),
                ("outflow S", "Self-employment, outflow"), ("inflow S", "Self-employment, inflow")]
SUM_ROWS = [("outflows", "All outflows"), ("inflows", "All inflows")]
SHORT6 = {"outflow F": "Outflow, $F$", "inflow F": "Inflow, $F$", "outflow I": "Outflow, $I$",
          "inflow I": "Inflow, $I$", "outflow S": "Outflow, $S$", "inflow S": "Inflow, $S$"}


def write_letter(name: str, lines: list[str]) -> None:
    """A table of the letter: in output/tables, and in ../letter/tables if that folder exists."""
    write(name, lines)
    if LETTER.is_dir():
        (LETTER / f"{name}.tex").write_text("\n".join(lines) + "\n")
        print("wrote", LETTER / f"{name}.tex")


def staying_bound() -> tuple[pd.Series, pd.Series]:
    """Bound of Proposition 1(c), -(1/h) ln P_kk, averaged over the windows of Table 1.

    Chile: windows starting January 2012 - September 2019 (script 03, P_stay_k). Mexico:
    three-month windows from the fourth to the first quarter ending in 2010-2020, as in script
    08's levels (script 07, Pstay_k).
    """
    e = pd.read_csv(TABLES / "exit_rates_monthly.csv")
    e = e[(e["date"] >= "2012-01") & (e["date"] < "2019-10")]
    chile = pd.Series({k: (-np.log(e[f"P_stay_{k}"]) / 3).mean() for k in STATES})
    w = pd.read_csv(TABLES / "mexico_windows.csv")
    yr = w["T"] // 12
    w = w[(w["h"] == 3) & w["sig_F"].notna() & (yr >= 2010) & (yr <= 2020)]
    mexico = pd.Series({k: (-np.log(w[f"Pstay_{k}"]) / 3).mean() for k in STATES})
    return chile, mexico


def letter() -> None:
    """Tables 1 and 2 of the letter and the bootstrap Table E.3 of the appendix.

    Table 1: hazards from spell dates and from the panel, and the bound of Proposition 1(c).
    Table 2: contributions to the formal wage share of employment, with bootstrap standard
    errors (script 11).
    """
    c = pd.read_csv(TABLES / "insouts_chile_levels.csv", index_col=0)
    m = pd.read_csv(TABLES / "mexico_levels.csv").set_index(["h", "state"])
    bc, bm = staying_bound()
    lines = []
    for k in STATES:
        r = m.loc[(3, k)]
        lines.append(f"{NAMES[k]} & {num(c.loc['sig', k])} & {num(c.loc['q', k])} & "
                     f"{num(bc[k])} & {num(r['sig'])} & {num(r['q'])} & {num(bm[k])} \\\\")
    write_letter("tab_letter_levels", lines)

    b = pd.read_csv(TABLES / "bootstrap_summary.csv").set_index(["country", "source", "stat"])
    stderr = lambda r: f"{{\\scriptsize({num(r['se'], 2)})}}"
    lines = []
    for mm, lab in MARGIN_ROWS6 + SUM_ROWS:
        if mm == SUM_ROWS[0][0]:
            lines.append(r"\addlinespace")
        top, bot = [], []
        for ctry in ("Chile", "Mexico"):
            for src, stat in (("cross-section", f"F/E: {mm}"), ("panel", f"F/E: {mm}"),
                              ("cross-section", f"F/E: gap {mm}")):
                r = b.loc[(ctry, src, stat)]
                top.append(signed(r["point"]))
                bot.append(stderr(r))
        lines.append(f"{SHORT6.get(mm, lab)} & " + " & ".join(top) + r" \\")
        lines.append(" & " + " & ".join(bot) + r" \\[2pt]")
    lines.append(r"\addlinespace")
    lines.append("Fit & " + " & ".join(
        x for ctry in ("Chile", "Mexico")
        for x in (num(b.loc[(ctry, "cross-section", "F/E: fit"), "point"], 2),
                  num(b.loc[(ctry, "panel", "F/E: fit"), "point"], 2), "")) + r" \\")
    write_letter("tab_letter_betas", lines)

    se = lambda r: f"{signed(r['point'])} {{\\scriptsize({num(r['se'], 2)})}}"
    cols = [(ctry, s) for ctry in ("Chile", "Mexico") for s in SRC]
    lines = []
    for short, lab in (("F/E", "(a) Formal wage share of employment, $n_F/(n_F+n_I+n_S)$"),
                       ("I/E", "(b) Informal wage share of employment, $n_I/(n_F+n_I+n_S)$"),
                       ("S/E", "(c) Self-employment share of employment, $n_S/(n_F+n_I+n_S)$")):
        if lines:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        for mm, lab2 in MARGIN_ROWS6 + SUM_ROWS:
            lines.append(f"\\quad {lab2} & " + " & ".join(se(b.loc[(ctry, s, f'{short}: {mm}')])
                                                       for ctry, s in cols) + r" \\")
        lines.append(r"\quad Fit & " + " & ".join(num(b.loc[(ctry, s, f"{short}: fit"), "point"], 2)
                                                 for ctry, s in cols) + r" \\")
    write("tab_letter_composition", lines)


MC_DESIGNS = [("h=3", r"$h=3$, marginal share of wage jobs 0.2 (baseline)"),
              ("h=3, share 0.5", r"$h=3$, marginal share of wage jobs 0.5"),
              ("h=3, within-job changes", r"$h=3$, genuine changes of state within the job, $\mu_{IF}=0.01$"),
              ("h=1", r"$h=1$"), ("h=12", r"$h=12$")]
MC_VARIANTS = {"no error": "No error", "states 2%": r"States misreported, 2\%",
               "states 5%": r"States misreported, 5\%", "states 10%": r"States misreported, 10\%",
               "dates: noise": r"Dates: $\pm1$--2 months, 30\% of reports",
               "dates: heaping": r"Dates: heaped at round durations, 30\%",
               "dates: telescoping": r"Dates: start one month late, 20\%",
               "states 5% + telescoping": r"States 5\% and late starts 20\%"}


def mc_stylized() -> None:
    """Tables C.1 and C.2 (script 10)."""
    s = pd.read_csv(TABLES / "mc_stylized_summary.csv")
    order = {dn: [v for v in MC_VARIANTS if v in set(g["variant"])] for dn, g in s.groupby("design")}
    s = s.set_index(["design", "variant", "measure", "param"]).sort_index()
    d = pd.read_csv(TABLES / "mc_stylized_designs.csv").set_index("design")
    lines = []
    for dn, lab in MC_DESIGNS:
        if lines:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        for v in order[dn]:
            g = s.loc[(dn, v)]
            cells = [pct(g.loc[(m, k), "rel_bias"]) for m in ("sig", "c", "q") for k in ("F", "I")]
            for k in ("F", "I"):
                key = f"spurious {k}, {v}"
                x = d.loc[dn, key] if key in d.columns else np.nan
                cells.append(pct(x / g.loc[("q", k), "true"]))
            cells += [num(g.loc[("sig", k), "mean"] / g.loc[("q", k), "mean"], 2) for k in ("F", "I")]
            lines.append(f"\\quad {MC_VARIANTS[v]} & " + " & ".join(cells) + r" \\")
    write("tab_mc_stylized_levels", lines)

    cols = ["outflow F", "inflow F", "outflow I", "inflow I"]
    lines = []
    for dn, lab in MC_DESIGNS:
        if lines:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        lines.append(r"\quad True contributions & "
                     + " & ".join(signed(d.loc[dn, f"beta spell: {c}"]) for c in cols) + " & "
                     + " & ".join(signed(d.loc[dn, f"beta state: {c}"]) for c in cols) + r" & \\")
        for v in order[dn]:
            g = s.loc[(dn, v)]
            lines.append(f"\\quad {MC_VARIANTS[v]} & "
                         + " & ".join(signed(g.loc[("beta spell", c), "mean"]) for c in cols) + " & "
                         + " & ".join(signed(g.loc[("beta panel", c), "mean"]) for c in cols) + " & "
                         + num(g.loc[("beta panel", "fit"), "mean"], 2) + r" \\")
    write("tab_mc_stylized_betas", lines)


def main() -> None:
    chile_hazards()
    insouts()
    mexico_levels()
    roundtrips()
    letter()
    mc_stylized()


if __name__ == "__main__":
    main()
