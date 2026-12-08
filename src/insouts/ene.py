# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Read and harmonize the Chilean Encuesta Nacional de Empleo (ENE), January 2010 onward.

INE releases one Stata file per rolling quarter, with three interview months each. The monthly
data take each month's interviews from the file whose central month it is. The files must come
from INE's current release (re-published from February 2020, from January-March 2010 onward),
whose expansion factor fact_cal is calibrated to the same population projections in every year.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from .paths import ENE_RAW

# Rolling-quarter file prefix by central month (def = Dec-Jan-Feb, central month Jan).
PREFIX = {1: "def", 2: "efm", 3: "fma", 4: "mam", 5: "amj", 6: "mjj",
          7: "jja", 8: "jas", 9: "aso", 10: "son", 11: "ond", 12: "nde"}

# Variables requested from each file (those absent in a given year are skipped).
WANTED = [
    # time
    "ano_encuesta", "mes_encuesta",
    # identifiers
    "idrph", "id_identificacion", "hogar", "nro_linea", "conglomerado",
    # demographics
    "sexo", "edad", "cine", "nivel", "region",
    # activity status
    "cae_general", "condicion_actividad_economica_ge", "activ", "categoria_ocupacion",
    # formality
    "b7_3", "b7_4", "b7a_1", "b7a_2", "b11", "ocup_honorarios", "ocup_form", "sector",
    # job / business tenure
    "b17_mes", "b17_ano",
    # unemployment (search) duration
    "e6_mes", "e6_ano",
    # previous job of the non-employed
    "e13", "e14_mes", "e14_ano", "e17", "e19", "e21_mes", "e21_ano", "e22",
    # weights
    "fact_cal",
]


def quarter_file(year: int, central_month: int) -> Path:
    return ENE_RAW / f"{year}N" / f"{PREFIX[central_month]}{year}.dta"


def candidate_files(year: int, month: int) -> list[Path]:
    """Files that contain interviews from (year, month); the central-month file first."""
    nxt = (year + 1, 1) if month == 12 else (year, month + 1)  # month is its first month
    prv = (year - 1, 12) if month == 1 else (year, month - 1)  # month is its last month
    return [quarter_file(year, month), quarter_file(*nxt), quarter_file(*prv)]


def _read(path: Path, **kw):
    try:
        return pyreadstat.read_dta(str(path), **kw)
    except Exception:  # some files are latin-1 encoded
        return pyreadstat.read_dta(str(path), encoding="latin1", **kw)


def read_file(path: Path) -> pd.DataFrame:
    _, meta = _read(path, metadataonly=True)
    cols = [c for c in WANTED if c in meta.column_names]
    df, _ = _read(path, usecols=cols)
    df.attrs["source"] = path.name
    return df


def _valid_month(m: pd.Series) -> pd.Series:
    return m.where(m.between(1, 12))


def _valid_year(y: pd.Series, ref_year: pd.Series) -> pd.Series:
    return y.where(y.between(1900, 2100) & (y <= ref_year))


def _months_since(year0, month0, year1, month1) -> pd.Series:
    """Calendar-month difference (start -> interview); NaN if invalid or negative."""
    d = (year1 - year0) * 12 + (month1 - month0)
    return d.where(d >= 0)


def _yesno(x: pd.Series) -> pd.Series:
    """1 = yes, 0 = no, NaN otherwise (don't know, no answer, not applicable)."""
    return x.map({1: 1.0, 2: 0.0})


def _col(df: pd.DataFrame, *names: str) -> pd.Series:
    for n in names:
        if n in df.columns:  # some vintages store codes as strings (with blanks)
            return pd.to_numeric(df[n], errors="coerce").astype(float)
    return pd.Series(np.nan, index=df.index)


def harmonize(raw: pd.DataFrame) -> pd.DataFrame:
    """Map one file's records to a common set of columns across survey vintages."""
    yr = _col(raw, "ano_encuesta")
    mo = _col(raw, "mes_encuesta")
    out = pd.DataFrame({
        "year": yr.astype("Int32"),
        "month": mo.astype("Int32"),
        "idrph": _col(raw, "idrph"),
        "hid": _col(raw, "id_identificacion"),
        "hogar": _col(raw, "hogar"),
        "nro_linea": _col(raw, "nro_linea"),
        "sex": _col(raw, "sexo").astype("Int32"),
        "age": _col(raw, "edad").astype("Int32"),
        "cine": _col(raw, "cine").astype("Int32"),
        "region": _col(raw, "region").astype("Int32"),
        "cae": _col(raw, "cae_general", "condicion_actividad_economica_ge").astype("Int32"),
        "cat": _col(raw, "categoria_ocupacion").astype("Int32"),
        "ocup_form": _col(raw, "ocup_form").astype("Int32"),
    })

    # Labor-force status following INE's current rule: employed = cae 1-3,
    # unemployed = cae 4-5 (cesantes and first-time seekers), out of the labor
    # force = cae 6-9 (iniciadores are out of the labor force), cae 0 = under 15.
    cae = out["cae"]
    out["lf"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[cae.isin([1, 2, 3]), "lf"] = "E"
    out.loc[cae.isin([4, 5]), "lf"] = "U"
    out.loc[cae.isin([6, 7, 8, 9]), "lf"] = "N"

    # Pension / health contributions by the employer (wage earners).
    # To JJA 2017: b7_3 / b7_4 ("le otorgan cotización ...");
    # from JAS 2017: b7a_1 / b7a_2 ("su empleador cotiza por usted ...").
    if "b7a_1" in raw.columns:
        out["pension"] = _yesno(_col(raw, "b7a_1"))
        out["health"] = _yesno(_col(raw, "b7a_2"))
        out["pension_q"] = "b7a"
    else:
        out["pension"] = _yesno(_col(raw, "b7_3"))
        out["health"] = _yesno(_col(raw, "b7_4"))
        out["pension_q"] = "b7"
    # Fee-paid workers (boleta de honorarios): no employer pays their contributions, and INE's
    # ocup_form counts them as informal in every year. To December 2019 they are b11 = 1, and about
    # a fifth of them answer yes to the contribution item; from January 2020 the questionnaire
    # routes them past it (b7a_1 = 77, "no aplica"; ocup_honorarios = 1 from EFM 2020).
    out["fee_paid"] = ((_col(raw, "b11") == 1) | (_col(raw, "b7a_1") == 77)
                       | (_col(raw, "ocup_honorarios") == 1))

    # Job / business tenure: start month and year with the current employer or business.
    b17m, b17y = _valid_month(_col(raw, "b17_mes")), _valid_year(_col(raw, "b17_ano"), yr)
    out["start_year"] = b17y.astype("Int32")
    out["tenure_m"] = _months_since(b17y, b17m, yr, mo).astype("Int32")

    # Unemployment duration: "desde cuándo ha estado buscando trabajo".
    e6m, e6y = _valid_month(_col(raw, "e6_mes")), _valid_year(_col(raw, "e6_ano"), yr)
    out["search_start_year"] = e6y.astype("Int32")
    out["search_m"] = _months_since(e6y, e6m, yr, mo).astype("Int32")

    # Previous job of the non-employed: had one (e13), when it ended (e14 to 2019,
    # e21 from 2020), and its employment category (e17, 2010-2019 only).
    out["had_job"] = _yesno(_col(raw, "e13"))
    endm = _valid_month(_col(raw, "e14_mes", "e21_mes"))
    endy = _valid_year(_col(raw, "e14_ano", "e21_ano"), yr)
    out["since_lastjob_m"] = _months_since(endy, endm, yr, mo).astype("Int32")
    out["prev_cat"] = _col(raw, "e17").astype("Int32")

    # Weights: quarterly expansion factor of the source file, calibrated to the population
    # projections based on the 2017 Census (fact_cal), which INE's current release carries in
    # every year. The former factor (fact) targets other projections and shifts the population
    # shares, not only their scale, so files of earlier releases are rejected, not mixed in.
    if "fact_cal" not in raw.columns:
        raise ValueError(f"{raw.attrs.get('source', 'ENE file')} has no fact_cal: use the file "
                         "of INE's current release (see README)")
    out["weight"], out["weight_src"] = _col(raw, "fact_cal"), "fact_cal"
    out["source"] = raw.attrs.get("source", "")
    return out


def assign_state(df: pd.DataFrame, unpaid_family: str = "I") -> pd.Series:
    """F formal wage (employer pays pension contributions), I informal wage (no contributions,
    fee-paid or unknown status), S own-account workers and employers, U unemployed, N inactive.

    Unpaid family workers go to ``unpaid_family`` (default I); an unknown category gives "X".
    """
    st = pd.Series("X", index=df.index, dtype="string")
    emp = df["lf"] == "E"
    wage = df["cat"].isin([3, 4, 5, 6])
    st[emp & df["cat"].isin([1, 2])] = "S"
    formal = (df["pension"] == 1) & ~df["fee_paid"]
    st[emp & wage & formal] = "F"
    st[emp & wage & ~formal] = "I"
    st[emp & (df["cat"] == 7)] = unpaid_family
    st[df["lf"] == "U"] = "U"
    st[df["lf"] == "N"] = "N"
    st[df["lf"].isna()] = pd.NA
    return st


def build_month(year: int, month: int) -> pd.DataFrame | None:
    """Harmonized records interviewed in (year, month), from the best available file."""
    for path in candidate_files(year, month):
        if not path.exists():
            continue
        raw = read_file(path)
        sel = (_col(raw, "ano_encuesta") == year) & (_col(raw, "mes_encuesta") == month)
        if sel.any():
            sub = raw.loc[sel].reset_index(drop=True)
            sub.attrs["source"] = path.name
            out = harmonize(sub)
            # Population aged 15+ of the source file's rolling quarter, for population growth.
            out["pop_file"] = _col(raw, "fact_cal")[_col(raw, "edad") >= 15].sum()
            return out
    return None
