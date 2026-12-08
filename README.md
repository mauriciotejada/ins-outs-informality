# Replication package for "Ins and Outs in Economies with Informality: Measuring Labor Market Flows without Panel Data"

**Author:** Mauricio M. Tejada  
**Institution:** Universidad Diego Portales  
**Date:** December 4, 2026

This package reproduces every table and figure of the letter and its online appendix. It
measures the inflows and exit hazards of formal wage employment (F), informal wage employment
(I), self-employment (S) and unemployment (U) from stocks and the dates at which spells began,
and compares them with panel transitions, in Chile (ENE) and Mexico (ENOE). It also runs the
stylized Monte Carlo of Appendix C, which uses no data.

## Data

Both surveys are public. The microdata are not included in this package.

- **Chile, Encuesta Nacional de Empleo (ENE)**, Instituto Nacional de Estadísticas
  (www.ine.gob.cl). One Stata file per rolling quarter, from January-March 2010 to
  November 2025-January 2026, from INE's current release: since February 2020 INE publishes
  every quarter from 2010 with the expansion factor `fact_cal`, calibrated to the population
  projections based on the 2017 Census. Files of earlier releases carry only the former factor
  `fact`, which shifts the population shares, and are rejected. INE serves the quarter with
  central month `<mm>` at
  `https://www.ine.gob.cl/docs/default-source/ocupacion-y-desocupacion/bbdd/<year>/stata/ene-<year>-<mm>-<prefix>.dta`.
  Place each file as `data/raw/ene/<year>N/<prefix><year>.dta`, where the prefix names the three
  months of the quarter (`def`, `efm`, `fma`, ..., `nde`): for example, `ene-2015-01-def.dta`
  goes to `data/raw/ene/2015N/def2015.dta`.
- **Mexico, Encuesta Nacional de Ocupación y Empleo (ENOE)**, INEGI (www.inegi.org.mx). One
  folder per quarter, 2005Q1 to 2025Q4, with the SDEM, HOG and COE1 Stata files, placed as
  `data/raw/enoe/<year>/<year>_trim<q>/`, for example `data/raw/enoe/2015/2015_trim1/`.

The sample ends in December 2025 in both countries (`LAST_YEAR` in `src/insouts/__init__.py`):
files of later periods are neither built nor read. To read the raw files from other folders, set
the environment variables `ENE_RAW` and `ENOE_RAW`.

## Software

Python 3.12 and [uv](https://docs.astral.sh/uv/). The packages are pinned in `uv.lock`
(numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, matplotlib 3.11.2, pyarrow 26.0.1, pyreadstat 1.3.8).
From this folder:

```sh
uv sync
```

If this folder is synced by a cloud drive, keep the environment outside it by running
`export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/insouts"` before `uv sync`.

## How to run

Run the scripts in order from this folder. Each one reads what the earlier ones wrote.

| Script | Command | Writes |
|---|---|---|
| 01 | `uv run python scripts/01_build_ene.py` | `data/derived/ene_monthly/`: ENE person records by month |
| 02 | `uv run python scripts/02_link_ene.py` | `data/derived/panel_t_t3.parquet`: ENE persons linked 3 months apart |
| 03 | `uv run python scripts/03_hazards_chile.py` | `exit_rates_{monthly,summary}.csv`: hazards for Table F.1 and the bound in Table 1 |
| 04 | `uv run python scripts/04_insouts_chile.py` | `insouts_chile_*.csv`, figure E.1: Chile, measurement and decomposition |
| 05 | `uv run python scripts/05_build_enoe.py` | `data/derived/enoe_quarterly/`: ENOE person records by quarter |
| 06 | `uv run python scripts/06_link_enoe.py` | `data/derived/enoe_panel_{q,y,h6}.parquet`: ENOE persons linked 3, 12 and 6 months apart |
| 07 | `uv run python scripts/07_measure_mexico.py` | `mexico_{windows,stocks}.csv`: Mexico, measurement by window |
| 08 | `uv run python scripts/08_insouts_mexico.py` | `mexico_*.csv`, figure E.2: Mexico, decomposition |
| 09 | `uv run python scripts/09_roundtrips.py` | `roundtrips.csv`: round trips within a spell |
| 10 | `uv run python scripts/10_montecarlo.py --reps 200 --workers 6` | `mc_stylized*.csv`: stylized Monte Carlo |
| 11 | `uv run python scripts/11_bootstrap.py --draws 2000 --workers 6` | `bootstrap_{draws,summary}.csv`: bootstrap over households |
| 12 | `uv run python scripts/12_tables.py` | `tab_*.tex`: table bodies of the letter and the appendix |
| 13 | `uv run python scripts/13_release.py` | `output/release/`: released series and codebook |
| 14 | `uv run python scripts/14_fig_letter.py` | `letter_hazards.pdf`, `letter_window_shares.csv`: hazards of Table 1 by window |
| 15 | `uv run python scripts/15_dls_compare.py` | `dls_{flows,paths,wsw,spell_age}.csv`: panel flows of Donovan, Lu and Schoellman (2023), split by spell dates |

Tables (`.csv`, `.tex`) go to `output/tables/` and figures to `output/figures/`. On a laptop,
scripts 03, 04, 07, 08, 09, 12, 13 and 14 take under a minute each and script 15 about two minutes; script 05 takes about 3 minutes,
the Monte Carlo (10) about 12 minutes and the bootstrap (11) about 8 minutes. Scripts 01 and 05
skip years and quarters already built, except an ENE year with fewer than 12 months (`--force`
rebuilds them all). Script 04 accepts `--reuse` to skip the measurement and rerun only the
decomposition. Script 11 accepts `--check`, which only verifies that the unresampled data
reproduce the outputs of scripts 04 and 08. The Monte Carlo and the bootstrap use fixed seeds (the
bootstrap, one independent stream per country), so every run gives the same numbers.

## Where each result comes from

Table bodies are written by script 12 from the outputs of the scripts listed.

| Result | File | Scripts |
|---|---|---|
| Table 1 | `tab_letter_levels.tex` | 03, 04, 07, 08 |
| Table 2 | `tab_letter_betas.tex` | 11 |
| Tables C.1, C.2 | `tab_mc_stylized_{levels,betas}.tex` | 10 |
| Table E.1 | `tab_insouts_levels.tex` | 04 |
| Table E.2 | `tab_mexico_levels.tex` | 07, 08 |
| Table E.3 | `tab_levels_compare.tex` | 04, 08 |
| Table E.4 | `tab_letter_composition.tex` | 11 |
| Table E.5 | `tab_insouts_informality.tex`, `tab_mexico_informality.tex` | 04, 08 |
| Table E.6 | `tab_letter_boot.tex` | 11 |
| Table F.1 | `tab_chile_hazards.tex` | 03 |
| Table F.2 | `tab_roundtrip.tex` | 09 |
| Figure E.1 | `insouts_chile_rates.pdf` | 04 |
| Figure E.2 | `insouts_mexico_rates.pdf` | 08 |
| Figure 1 | `letter_hazards.pdf` | 03, 04, 07, 14 |
| Shares of windows quoted with Table 1 | `letter_window_shares.csv` | 03, 04, 07, 14 |
| Match rates (Appendix B) | `panel_match_rates.csv`, `enoe_match_rates.csv` | 02, 06 |
| Three-month Mexican panel (Appendix E) | `mexico_betas_panel3.csv` | 08 |
| Self-employment entries and relative wage work-finding rate quoted in Section 4 (ages 15+) | `dls_flows.csv` | 02, 06, 15 |

Tables B.1 and B.2 list survey variables and involve no computation. Scripts 04, 08 and 12 also
write a decomposition of the 2020 collapse (`*covid*` and `mexico_trough.csv`), which the letter
no longer reports. Tables 1 and 2 are also
written to `../letter/tables/` when the manuscript sits next to this folder.

## Project structure

```
.
├── README.md
├── pyproject.toml, uv.lock   Python environment
├── src/insouts/              functions shared by the scripts
│   ├── paths.py              locations of the raw data, derived data and outputs
│   ├── ene.py, enoe.py       read and harmonize the ENE and the ENOE
│   ├── data.py               load the monthly ENE records
│   ├── rates.py              dating of spells and exit hazards
│   ├── estimators.py         equations (1) and (2), the panel estimator (Proposition A.2)
│   ├── decomp.py             ins-and-outs decomposition
│   └── sim.py                micro-simulation of the survey (Appendix C)
├── scripts/                  steps 01 to 15, run in order
├── data/raw/                 raw microdata (not included)
├── data/derived/             harmonized data, written by scripts 01, 02, 05, 06
└── output/                   tables, figures and released series, written by scripts 03-15
```

## Notes on the data

- **States.** Wage earners are formal (F) if the employer pays pension contributions in Chile
  (`b7_3` to July 2017, `b7a_1` from August 2017) or if the job gives access to health services
  in Mexico (`seg_soc`); unknown status and unpaid family workers count as informal (I). Chilean
  wage earners paid against a fee invoice (boleta de honorarios: `b11` to 2019, `ocup_honorarios`
  or `b7a_1` = 77 from 2020, when the questionnaire stops asking them about contributions) are
  informal in every year, as in INE's `ocup_form`. Own-account
  workers and employers are S. Unemployment (U) and inactivity (N) follow INE's `cae` and
  INEGI's `clase2`. The population is people aged 15 and over.
- **Spell dates.** Jobs are dated by the start with the current employer or business (ENE `b17`,
  ENOE `p3r` with returns in `p3s`/`p3t`) and unemployment by the start of the search (ENE `e6`,
  ENOE `p2a`). The ENOE dates jobs only in the extended questionnaire: all of 2005, 2006Q1-Q2,
  2007Q2, 2008Q2 and the first quarter of every year from 2009.
- **Panels.** ENE respondents are linked each month on `idrph` or on household and line numbers,
  whichever links more of them. The panel starts in 2012, and identifiers are recoded around
  December 2019, so October-December 2019 do not link.
  ENOE respondents are linked on dwelling, household and line identifiers. The 2020Q2 ENOE was
  replaced by a telephone survey, so 2020Q1 links to 2020Q3.
