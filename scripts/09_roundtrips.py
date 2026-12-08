# Paper:       Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data
# Author:      Mauricio M. Tejada
# Institution: Universidad Diego Portales
# Date:        December 4, 2026

"""Step 9: round trips within the same spell over t -> t+3 -> t+6, Chile and Mexico (Table F.2).

Path a -> b -> a. If b is dated, movers are in a at t and in b at t+3 in a spell that began
before t; the return is the share in a at t+6, against a baseline of workers in b at t and t+3
in the same spell. If b = N, movers are in a at t and N at t+3; the return is the share in a at
t+6 in a spell that began before t, against workers in N at t and t+3. In the ENOE, paths that
need job dates use the first quarter.
Writes output/tables/roundtrips.csv.
"""

import numpy as np
import pandas as pd

from insouts.enoe import PERSON
from insouts.paths import DERIVED, TABLES
from insouts.rates import panel_old, short_spell, spell

PATHS = [("F", "I"), ("I", "F"), ("S", "I"), ("I", "S"), ("S", "N"), ("N", "S"), ("U", "N"), ("N", "U")]
STATES = ["F", "I", "S", "U", "N"]
SPELL_COLS = ["state", "tenure_m", "start_year", "search_m", "search_start_year", "year", "month"]


def prep(p: pd.DataFrame) -> pd.DataFrame:
    p = p[p["state_0"].isin(STATES) & p["state_3"].isin(STATES)].copy()
    p["old"] = panel_old(p, 3)
    return p


def old_since(b: pd.DataFrame, h: int) -> pd.Series:
    """Weight of 'the spell held at the second interview of b began before t' (h months back)."""
    d, lower = spell(b, b["state_3"], "_3")
    return 1.0 - short_spell(d, lower, h)


def triples_mexico() -> pd.DataFrame:
    p = prep(pd.read_parquet(DERIVED / "enoe_panel_q.parquet"))
    a = p.rename(columns={"state_0": "s0", "state_3": "s3", "old": "old03", "weight_0": "w",
                          "svy_year_3": "my", "svy_q_3": "mq", "ext_3": "ext3"})
    a = a[PERSON + ["s0", "s3", "old03", "w", "my", "mq", "ext3"]]
    b = p.copy()
    b["old06"] = old_since(b, 6)
    b = b.rename(columns={"state_3": "s6", "svy_year_0": "my", "svy_q_0": "mq", "ext_3": "ext6"})
    b = b[PERSON + ["s6", "old06", "my", "mq", "ext6"]]
    return a.merge(b, on=PERSON + ["my", "mq"])


def triples_chile() -> pd.DataFrame:
    p = prep(pd.read_parquet(DERIVED / "panel_t_t3.parquet"))
    p["old06"] = old_since(p, 6)
    # Script 02 links each month on one key, which can differ between t -> t+3 and t+3 -> t+6.
    # The second pair keeps every id of its first record (the linking key as <id>_0, the others
    # unsuffixed), so the first pair's key finds the record at t+3 whichever key linked the second.
    for c in ("idrph", "hid", "hogar", "nro_linea"):
        p[f"{c}_t"] = p[f"{c}_0"].fillna(p[c])
    keys = {"idrph": (["idrph_t"], ["idrph_3"]),
            "hh": (["hid_t", "hogar_t", "nro_linea_t"], ["hid_3", "hogar_3", "nro_linea_3"])}
    out = []
    for name, (k0, k3) in keys.items():
        a = p.dropna(subset=k3)[k3 + ["tm_3", "state_0", "state_3", "old", "weight_0"]]
        a = a.rename(columns={**dict(zip(k3, [f"k{i}" for i in range(len(k3))])), "tm_3": "tm",
                              "state_0": "s0", "state_3": "s3", "old": "old03", "weight_0": "w"})
        b = p.dropna(subset=k0)[k0 + ["tm_0", "state_3", "old06"]]
        b = b.rename(columns={**dict(zip(k0, [f"k{i}" for i in range(len(k0))])), "tm_0": "tm",
                              "state_3": "s6"})
        kk = [f"k{i}" for i in range(len(k0))] + ["tm"]
        a = a.drop_duplicates(subset=kk, keep=False)
        b = b.drop_duplicates(subset=kk, keep=False)
        m = a.merge(b, on=kk)
        m["key"] = name
        out.append(m)
    t = pd.concat(out, ignore_index=True)  # each first pair is linked on one key: no overlap
    t["ext3"] = t["ext6"] = True
    return t


def table(t: pd.DataFrame, country: str) -> list[dict]:
    t = t.copy()
    for c in ("s0", "s3", "s6"):
        t[c] = t[c].astype(object)
    for c in ("w", "old03", "old06"):
        t[c] = t[c].astype("float64")
    t["ext3"], t["ext6"] = t["ext3"].astype(bool), t["ext6"].astype(bool)
    rows = []
    for a, b in PATHS:
        if b == "N":
            sel = t if a == "U" else t[t["ext6"]]
            mv = sel[(sel["s0"] == a) & (sel["s3"] == "N")]
            bl = sel[(sel["s0"] == "N") & (sel["s3"] == "N")]
            ret = lambda x: (x["w"] * (x["s6"] == a).astype(float) * x["old06"].fillna(0)).sum() / x["w"].sum()
            r_mv, r_bl, w_mv, w_bl = ret(mv), ret(bl), mv["w"], bl["w"]
        else:
            sel = t if b == "U" else t[t["ext3"]]
            mv = sel[(sel["s0"] == a) & (sel["s3"] == b)]
            bl = sel[(sel["s0"] == b) & (sel["s3"] == b)]
            wm, wb = mv["w"] * mv["old03"].fillna(0), bl["w"] * bl["old03"].fillna(0)
            r_mv = (wm * (mv["s6"] == a).astype(float)).sum() / wm.sum()
            stay = (wm * (mv["s6"] == b).astype(float)).sum() / wm.sum()
            r_bl = (wb * (bl["s6"] == a).astype(float)).sum() / wb.sum()
            w_mv, w_bl = wm[wm > 0], wb[wb > 0]
        rows.append(dict(country=country, path=f"{a}-{b}-{a}", ret=r_mv, baseline=r_bl,
                         stay=stay if b != "N" else np.nan,
                         n_movers=len(w_mv), n_baseline=len(w_bl)))
    return rows


def main() -> None:
    tc, tm = triples_chile(), triples_mexico()
    rows = table(tc, "Chile") + table(tm, "Mexico")
    r = pd.DataFrame(rows)
    r.to_csv(TABLES / "roundtrips.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
