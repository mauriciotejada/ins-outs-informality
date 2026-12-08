# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Read and harmonize the Mexican Encuesta Nacional de Ocupación y Empleo (ENOE), 2005 onward.

Each quarter merges the SDEM (persons), HOG (interview date) and COE1 (questionnaire) files.
Job start dates (question 3r, with returns in 3s/3t) exist only in the extended questionnaire:
all of 2005, 2006Q1-Q2, 2007Q2, 2008Q2 and the first quarter of every year from 2009. Search
start dates (question 2a) exist every quarter. The 2020Q2 telephone survey (ETOE) is not used.

States: F wage earner (pos_ocu 1) with health services through the job (seg_soc 1); I other wage
earners and unpaid workers; S employers and own-account workers; U and N from clase2.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from .paths import ENOE_RAW

HH = ["cd_a", "ent", "con", "v_sel", "n_hog", "h_mud"]
PERSON = HH + ["n_ren"]

SDEM_VARS = PERSON + ["r_def", "c_res", "eda", "sex", "clase1", "clase2", "pos_ocu", "seg_soc",
                      "emp_ppal", "n_ent", "d_sem", "ur", "fac", "fac_tri", "tipo", "mes_cal"]
HOG_VARS = HH + ["d_dia", "d_mes", "d_anio"]
COE_VARS = PERSON + ["p3r", "p3r_anio", "p3r_mes", "p3s", "p3t_anio", "p3t_mes", "p2a_anio",
                     "p2a_mes"]
ALIASES = {"ent": "cve_ent"}


def quarter_dir(year: int, q: int) -> Path:
    return ENOE_RAW / str(year) / f"{year}_trim{q}"


def part_file(year: int, q: int, part: str) -> Path | None:
    """The file of one questionnaire part (SDEM, HOG, COE1, ...) in a quarter's folder."""
    d = quarter_dir(year, q)
    if not d.exists():
        return None
    for f in sorted(d.glob("*.dta")):
        if re.search(rf"{part}T\d", f.name.upper()):
            return f
    return None


def _read(path: Path, cols: list[str]) -> pd.DataFrame:
    """Read the requested columns (case-insensitive) and lower-case the names."""
    try:
        _, meta = pyreadstat.read_dta(str(path), metadataonly=True)
        enc = None
    except Exception:
        _, meta = pyreadstat.read_dta(str(path), metadataonly=True, encoding="latin1")
        enc = "latin1"
    low = {c.lower(): c for c in meta.column_names}
    for new, old in ALIASES.items():  # renamed identifiers (cve_ent from 2025Q3)
        if new not in low and old in low:
            low[new] = low[old]
    use = [low[c] for c in cols if c in low]
    back = {low[c]: c for c in cols if c in low}
    kw = {"encoding": enc} if enc else {}
    df, _ = pyreadstat.read_dta(str(path), usecols=use, **kw)
    df.columns = [back[c] for c in df.columns]
    for c in df.columns:  # some vintages store codes as strings
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _months_since(year0, month0, year1, month1) -> pd.Series:
    d = (year1 - year0) * 12 + (month1 - month0)
    return d.where(d >= 0)


def build_quarter(year: int, q: int) -> pd.DataFrame | None:
    """Harmonized person records (15+, complete interviews, residents) of one quarter."""
    fs, fh, fc = (part_file(year, q, p) for p in ("SDEM", "HOG", "COE1"))
    if fs is None or fh is None or fc is None:
        return None
    s = _read(fs, SDEM_VARS)
    s = s[(s["r_def"] == 0) & s["c_res"].isin([1, 3]) & s["eda"].between(15, 98)]
    h = _read(fh, HOG_VARS).drop_duplicates(subset=HH)
    c = _read(fc, COE_VARS).drop_duplicates(subset=PERSON)
    d = s.merge(h, on=HH, how="left").merge(c, on=PERSON, how="left")

    # Interview date (date of the final result of the household interview).
    iy = d["d_anio"].where(d["d_anio"] >= 100, d["d_anio"] + 2000)
    im = d["d_mes"].where(d["d_mes"].between(1, 12))
    if "mes_cal" in d:
        im = im.fillna(d["mes_cal"].where(d["mes_cal"].between(1, 12)))
    first = 3 * (q - 1) + 1
    iy, im = iy.fillna(year), im.fillna(first + 1)
    # Survey month: the interview month, kept inside the quarter (interviews dated in the month
    # before or after it are assigned to its first or last month). The record's date and its
    # spell lengths refer to the survey month, as its stocks do: a spell that began after the
    # survey month, in the month of a late interview, has length 0.
    tm_raw = iy * 12 + im - 1
    tm = tm_raw.clip(year * 12 + first - 1, year * 12 + first + 1)
    shift = tm_raw - tm  # months from the survey month to the interview

    ext = "p3r_anio" in d.columns
    out = pd.DataFrame({
        "year": (tm // 12).astype("Int32"), "month": (tm % 12 + 1).astype("Int32"),
        "tm": tm.astype("Int32"),
        "svy_year": year, "svy_q": q,
        **{k: d[k].astype("Int64") for k in PERSON},
        "n_ent": d["n_ent"].astype("Int32"),
        "sex": d["sex"].astype("Int32"), "age": d["eda"].astype("Int32"),
        "clase2": d["clase2"].astype("Int32"), "cat": d["pos_ocu"].astype("Int32"),
        "seg_soc": d["seg_soc"].astype("Int32"), "emp_ppal": d["emp_ppal"].astype("Int32"),
        "ur": d.get("ur", pd.Series(np.nan, index=d.index)).astype("Int32"),
        "tipo": d.get("tipo", pd.Series(np.nan, index=d.index)).astype("Int32"),
        "ext": ext,
    })
    lf = pd.Series(pd.NA, index=d.index, dtype="string")
    lf[d["clase2"] == 1] = "E"
    lf[d["clase2"] == 2] = "U"
    lf[d["clase2"].isin([3, 4])] = "N"
    out["lf"] = lf

    # Job start date (extended questionnaire only).
    if ext:
        y0 = d["p3r_anio"].where(d["p3r_anio"].between(1900, 2100) & (d["p3r_anio"] <= iy))
        m0 = d["p3r_mes"].where(d["p3r_mes"].between(1, 12))
        # 3s/3t: workers who did not work for the same employer or business every year since
        # the first start report the year (and month, if recent) they came back; the current
        # spell starts then.
        if "p3t_anio" in d.columns:
            yt = d["p3t_anio"].where(d["p3t_anio"].between(1900, 2100) & (d["p3t_anio"] <= iy))
            back = (d["p3s"] == 2) & yt.notna() & ((yt >= y0) | y0.isna())
            mt = d.get("p3t_mes", pd.Series(np.nan, index=d.index))
            y0 = y0.where(~back, yt)
            m0 = m0.where(~back, mt.where(mt.between(1, 12)))
            out["returned"] = back
        out["start_year"] = y0.astype("Int32")
        out["tenure_m"] = (_months_since(y0, m0, iy, im) - shift).clip(lower=0).astype("Int32")
    else:
        out["start_year"] = pd.Series(pd.NA, index=d.index, dtype="Int32")
        out["tenure_m"] = pd.Series(pd.NA, index=d.index, dtype="Int32")

    # Search start date of the unemployed.
    sy = d["p2a_anio"].where(d["p2a_anio"].between(1900, 2100) & (d["p2a_anio"] <= iy))
    sm = d["p2a_mes"].where(d["p2a_mes"].between(1, 12))
    out["search_start_year"] = sy.astype("Int32")
    out["search_m"] = (_months_since(sy, sm, iy, im) - shift).clip(lower=0).astype("Int32")

    w = d["fac"] if "fac" in d.columns and d["fac"].notna().any() else d["fac_tri"]
    out["weight"] = w.astype(float)
    out["state"] = assign_state(out)
    return out.reset_index(drop=True)


def assign_state(df: pd.DataFrame) -> pd.Series:
    st = pd.Series("X", index=df.index, dtype="string")
    emp = df["lf"] == "E"
    st[emp & df["cat"].isin([2, 3])] = "S"
    st[emp & (df["cat"] == 1) & (df["seg_soc"] == 1)] = "F"
    st[emp & (df["cat"] == 1) & (df["seg_soc"] != 1)] = "I"
    st[emp & (df["cat"] == 4)] = "I"
    st[df["lf"] == "U"] = "U"
    st[df["lf"] == "N"] = "N"
    st[df["lf"].isna()] = pd.NA
    return st
