# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 12: LaTeX table bodies of the letter and its online appendix, from scripts 03-11.

Writes output/tables/tab_*.tex. Tables 1 and 2 of the letter (tab_letter_levels, tab_letter_betas)
are also written to ../letter/tables when that folder exists. Captions are in the LaTeX sources.
"""

import importlib.util
from pathlib import Path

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


def with_range(r: pd.Series, name: str) -> str:
    return (f"{signed(r[name])} {{\\scriptsize[{signed(r[name + ' min'])}, "
            f"{signed(r[name + ' max'])}]}}")


def insouts() -> None:
    """Chile: Tables E.1 and E.5, and the 2020 collapse (not in the letter)."""
    lev = pd.read_csv(TABLES / "insouts_chile_levels.csv", index_col=0)
    lines = []
    for k in STATES:
        v = lev[k]
        lines.append(f"{NAMES[k]} & {num(v['n'])} & {num(v['c'], 4)} & {num(v['sig'])} & "
                     f"{num(v['rho'])} & {num(v['cn'], 4)} & {num(v['sn'])} & "
                     f"{num(v['in'], 4)} & {num(v['q'])} \\\\")
    write("tab_insouts_levels", lines)

    b = pd.read_csv(TABLES / "insouts_chile_betas.csv")
    b = b[b["period"] == "2012-2019"].set_index(["source", "series"])
    margins = [("inflow F", "Formal inflow"), ("outflow F", "Formal outflow"),
               ("inflow I", "Informal inflow"), ("outflow I", "Informal outflow")]
    lines = []
    for m, lab in margins:
        lines.append(f"{lab} & " + " & ".join(with_range(b.loc[(s, "informality I/(F+I)")], m)
                                              for s in SRC) + r" \\")
    lines.append(r"\addlinespace")
    lines.append("Fit (corr.\\ of 12-month changes) & "
                 + " & ".join(num(b.loc[(s, "informality I/(F+I)"), "fit_corr"], 2) for s in SRC)
                 + r" \\")
    write("tab_insouts_informality", lines)

    c = pd.read_csv(TABLES / "insouts_chile_covid_summary.csv").set_index(
        ["horizon", "source", "series"])
    pp = lambda x: signed(100 * x, 1)
    trough, late = "trough (Jun-Aug 2020)", "late 2021 (Oct-Dec)"
    lines = []
    for hz, lab in [(trough, "June--August 2020"), (late, "October--December 2021")]:
        if lines:
            lines.append(r"\addlinespace")
        obs = c.loc[(hz, SRC[0], "informality I/(F+I)"), "observed"]
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{lab}}} (observed: {pp(obs)})}} \\")
        for s in SRC:
            r = c.loc[(hz, s, "informality I/(F+I)")]
            lines.append(f"\\quad {s} & {pp(r['model'])} & "
                         + " & ".join(pp(r[m]) for m in
                                      ["inflow F", "outflow F", "inflow I", "outflow I"]) + r" \\")
    write("tab_insouts_covid", lines)
    lines = []
    for k, lab in [("F", "Formal wage"), ("I", "Informal wage")]:
        obs = c.loc[(trough, SRC[0], f"share {k}"), "observed"]
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{lab}}} (observed: {pp(obs)})}} \\")
        for s in SRC:
            r = c.loc[(trough, s, f"share {k}")]
            lines.append(f"\\quad {s} & {pp(r['model'])} & {pp(r['inflows'])} & "
                         f"{pp(r['outflows'])} \\\\")
    write("tab_insouts_covid_shares", lines)


# ------------------------------------------------------------------ Mexico and the comparison

def levels_compare() -> None:
    """Tables E.3 (three-month windows ending in January-March) and E.2 (Mexico, annual)."""
    path = Path(__file__).with_name("04_insouts_chile.py")
    spec = importlib.util.spec_from_file_location("s04", path)
    s04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s04)
    c = pd.read_csv(TABLES / "insouts_chile_monthly.csv", index_col=0).drop(columns="date")
    c = s04.add_net(c)  # net of renewals as in Table E.1 and the decomposition
    end = c.index + 3
    c = c[(end % 12 < 3) & (end // 12 >= 2013) & (end // 12 <= 2019)]
    m = pd.read_csv(TABLES / "mexico_levels.csv").set_index(["h", "state"])
    lines = []
    for k in STATES:
        sc, snc, qc = c[f"sig_{k}"].mean(), c[f"sn_{k}"].mean(), c[f"q_{k}"].mean()
        r = m.loc[(3, k)]
        lines.append(f"{NAMES[k]} & {num(sc)} & {num(snc)} & {num(qc)} & {num(qc / snc, 1)} & "
                     f"{num(r['sig'])} & {num(r['sn'])} & {num(r['q'])} & {num(r['q'] / r['sn'], 1)} \\\\")
    write("tab_levels_compare", lines)
    lines = []
    for k in STATES:
        r = m.loc[(12, k)]
        lines.append(f"{NAMES[k]} & {num(r['n'])} & {num(r['c'], 4)} & {num(r['sig'])} & "
                     f"{num(r['rho'])} & {num(r['cn'], 4)} & {num(r['sn'])} & "
                     f"{num(r['in'], 4)} & {num(r['q'])} \\\\")
    write("tab_mexico_levels", lines)


def mexico() -> None:
    """Mexico: Table E.5, and the 2020 collapse (not in the letter)."""
    b = pd.read_csv(TABLES / "mexico_betas.csv")
    b = b[b["period"] == "2009-2019"].set_index(["source", "series"])
    margins = [("inflow F", "Formal inflow"), ("outflow F", "Formal outflow"),
               ("inflow I", "Informal inflow"), ("outflow I", "Informal outflow")]
    lines = []
    for mm, lab in margins:
        lines.append(f"{lab} & " + " & ".join(with_range(b.loc[(s, "informality I/(F+I)")], mm)
                                              for s in SRC) + r" \\")
    lines.append(r"\addlinespace")
    lines.append("Fit (corr.\\ of annual changes) & "
                 + " & ".join(num(b.loc[(s, "informality I/(F+I)"), "fit_corr"], 2) for s in SRC)
                 + r" \\")
    write("tab_mexico_informality", lines)

    c = pd.read_csv(TABLES / "mexico_covid.csv").set_index(["horizon", "source", "series"])
    t = pd.read_csv(TABLES / "mexico_trough.csv").set_index("series")
    pp = lambda x: signed(100 * x, 1)
    cols = ["inflow F", "outflow F", "inflow I", "outflow I"]
    lines = []
    tr = t.loc["informality I/(F+I)"]
    lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{First to third quarter of 2020, panel only}} "
                 rf"(observed: {pp(tr['observed'])})}} \\")
    lines.append(r"\quad panel, six months & " + pp(tr["model"]) + " & "
                 + " & ".join(pp(tr[x]) for x in cols) + r" \\")
    for y1 in (2021, 2022):
        hz = f"Q1 2020 - Q1 {y1}"
        obs = c.loc[(hz, SRC[0], "informality I/(F+I)"), "observed"]
        lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{First quarter of 2020 to first quarter of "
                     rf"{y1}}} (observed: {pp(obs)})}} \\")
        for s in SRC:
            r = c.loc[(hz, s, "informality I/(F+I)")]
            lab = "panel, 12 months" if s == "panel" else s
            lines.append(f"\\quad {lab} & {pp(r['model'])} & " + " & ".join(pp(r[x]) for x in cols)
                         + r" \\")
    write("tab_mexico_covid", lines)
    lines = []
    for k, lab in [("F", "Formal wage"), ("I", "Informal wage")]:
        hz = "Q1 2020 - Q1 2021"
        obs = c.loc[(hz, SRC[0], f"share {k}"), "observed"]
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{lab}}} (observed: {pp(obs)})}} \\")
        for s in SRC:
            r = c.loc[(hz, s, f"share {k}")]
            lab2 = "panel, 12 months" if s == "panel" else s
            lines.append(f"\\quad {lab2} & {pp(r['model'])} & {pp(r['inflows'])} & "
                         f"{pp(r['outflows'])} \\\\")
        r = t.loc[f"share {k}"]
        lines.append(f"\\quad panel, Q1--Q3 2020 & {pp(r['model'])} & {pp(r['inflows'])} & "
                     f"{pp(r['outflows'])} \\\\")
    write("tab_mexico_covid_shares", lines)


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
MARGIN_ROWS = [("outflow F", "Formal outflow"), ("inflow F", "Formal inflow"),
               ("outflow I", "Informal outflow"), ("inflow I", "Informal inflow")]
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
    """Tables 1 and 2 of the letter and the bootstrap Tables E.4 and E.6 of the appendix.

    Table 1: hazards from spell dates and from the panel, and the bound of Proposition 1(c).
    Table 2: contributions to the formal wage share of employment, with 95% bootstrap intervals
    (script 11).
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
    interval = lambda r: f"{{\\scriptsize[{signed(r['lo'])}, {signed(r['hi'])}]}}"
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
                bot.append(interval(r))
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

    lines = [f"{lab} & " + " & ".join(se(b.loc[(ctry, s, f'I/(F+I): {mm}')]) for ctry, s in cols) + r" \\"
             for mm, lab in MARGIN_ROWS + SUM_ROWS]
    lines.insert(len(MARGIN_ROWS), r"\addlinespace")
    lines.append(r"\addlinespace")
    ci = lambda r: f"{signed(r['point'])} {{\\scriptsize[{signed(r['lo'])}, {signed(r['hi'])}]}}"
    gap = lambda ctry, s, mm: "--" if s == "panel" else ci(b.loc[(ctry, s, f"I/(F+I): gap {mm}")])
    for mm, lab in (("outflow F", "Formal outflow"), ("outflows", "All outflows")):
        lines.append(f"{lab}, difference & " + " & ".join(gap(ctry, s, mm) for ctry, s in cols) + r" \\")
    lines.append(r"\addlinespace")
    lines.append("Fit & " + " & ".join(num(b.loc[(ctry, s, "I/(F+I): fit"), "point"], 2)
                                       for ctry, s in cols) + r" \\")
    write("tab_letter_boot", lines)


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
    levels_compare()
    mexico()
    roundtrips()
    letter()
    mc_stylized()


if __name__ == "__main__":
    main()
