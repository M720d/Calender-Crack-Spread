# Refinery Margin Hedging with Calendar and Crack Spreads

FRE-GY 6921 term project: a term-structure-aware hedge for a U.S. independent refiner. The refiner locks in its 3:2:1 crack for Jan–Jun 2027 production with NYMEX CL, RB and HO futures; the valuation date is late Nov 2026. See the proposal: [reports/Revised_Term_Group_Project_Proposal_v2.pdf](reports/Revised_Term_Group_Project_Proposal_v2.pdf).

## Final group submission

[Group report (PDF)](reports/final/Refinery-Margin-Hedging.pdf) · [LaTeX source](reports/final/Refinery-Margin-Hedging.tex) · [18-slide PowerPoint with speaker and reader notes](reports/final/Refinery-Margin-Hedging.pptx) · [Illustrated reader notes (PDF)](reports/final/Presentation-Reader-Notes.pdf) · [Fair-value workbook](reports/final/Refinery-Fair-Value.xlsx) · [Recorded dashboard walkthrough](reports/final/Dashboard-Walkthrough.mp4)

The fixed 3:2:1 portfolio reduced physical-margin variance by 40.6% over 810 test sessions. Static OLS achieved 39.9%. The November 23, 2026 production strip averaged $41.30/bbl across 18.1 million scheduled barrels. These are historical hedge results and dated futures marks.

### Run the offline demo

From the repository root, install the dependencies and start the dashboard. All five pages use committed data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

Use **Hedging lab** to change the refinery yields, throughput, production horizon, estimation period or sizing method. **Term structure and carry** compares dated contracts with a stack-and-roll scenario. **Forecasting** reproduces the 3:2:1 holdout comparison and refits an illustrative forecast for the selected date and yield ratio.

### Reproduce the report

```bash
python -m src.reports.hedge_carry
python -m src.reports.forecast_exhibit
python -m unittest discover -s tests
```

The first command writes signed tickets, train/test risk, roll observations, strip scenarios and January–June margin stresses to [results/hedge_carry](results/hedge_carry/). Positive tickets buy contracts. The second checks the saved forecast errors and draws the report figure. To compile the paper, run `tectonic Refinery-Margin-Hedging.tex` in `reports/final/` with its `figures/` directory alongside it. The Q3 section below documents model refitting. Keep the committed inputs for the published report; an upstream refresh can change the inputs.

## Build the data
```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.build_all                 # download everything + rebuild all files
.venv/bin/python -m src.build_all --skip-ingest   # rebuild from data already on disk
```
No API keys are needed. The upstream rebuild requires network access. The offline demo reads the archived panels directly.
EIA futures stop at 2024-04-05, so the out-of-sample test window is 2021 → 2024-04.

## Data files
| File | What |
|---|---|
| `data/raw/<source>/` | Untouched downloads, date-stamped |
| `data/interim/*.parquet` | Tidy long format, $/bbl |
| `data/reference/contract_calendar.csv` | CL/RB/HO expiries + roll dates, 2006-01 → 2029-12 |
| `data/reference/holidays.csv` | NYMEX holidays used for business-day math |
| `data/processed/futures_daily.parquet` | CL/RB/HO C1–C4 + 3M rate, 2007 → 2024-04 (ffill flagged) |
| `data/processed/held_contracts.parquet` | Held month each day, roll flags, which EIA column each leg is in |
| `data/processed/legs_daily.parquet` | Held-contract prices + same-contract daily Δ per leg (for hedge regressions and roll analysis) |
| `data/processed/spreads_daily.parquet` | **Crack 3:2:1 + CL calendar**: held level, Δ, stitched, naive (audit), C1−C2, C1−C4, convenience yield, regime |
| `data/processed/fundamentals_daily.parquet` | Weekly EIA stocks, release-lagged (+5 days), on business days |
| `data/processed/spot_daily.parquet` | Spot prices (context) |
| `data/processed/curve_snapshot.parquet` · `curve_history.parquet` · `live_state.parquet` | Today's yfinance curve, contract histories, today's held crack/calendar/CY |
| `data/processed/data_health.json` · `reports/data_health.md` | QA results |

## Docs
1. [docs/01_data_sources.md](docs/01_data_sources.md): data sources, verified series IDs, coverage
2. [docs/02_data_scaffolding.md](docs/02_data_scaffolding.md): pipeline, processed files, roll rules, QA
3. [docs/03_course_plan.md](docs/03_course_plan.md): Q1 hedge, Q2 carry/roll, Q3 neural-net forecast, milestones
4. [docs/04_dashboard_plan.md](docs/04_dashboard_plan.md): interactive live demo
5. [config/data_sources.yaml](config/data_sources.yaml): series catalogue, splits, course settings

## Q3 · Forecasting the crack (Millicent)
Does the CL calendar spread improve out-of-sample forecasts of the next-month 3:2:1 crack change vs a random walk?
```bash
.venv/bin/python -m src.models.run_q3     # monthly dataset -> baselines -> neural net -> RBF net -> robustness -> figures (~1.5 min)
```
| Step | Code | Output |
|---|---|---|
| Monthly features + target | `src/features/monthly.py` | `data/processed/monthly_forecast.parquet`, `monthly_live.parquet` |
| Random walk, mean, linear | `src/models/forecast.py` | `results/q3/q3_baseline_*` |
| Neural network (tuned 2018-2020) | `src/models/nn_forecast.py` | `results/q3_nn_*`, `q3_live_forecast.csv` |
| RBF network | `src/models/rbf_forecast.py` | `results/q3_rbf_*` |
| Robustness (alt target, extra features) | `src/models/robustness.py` | `results/q3_robustness.csv` |
| Live-demo forecast function | `src/models/q3_live.py` | used by the dashboard |
| Report figures and tables | `src/reports/q3_figures.py` | `reports/figures/q3_fig*.png`, `reports/tables/q3_*` |

Result: no model significantly beats the random walk out of sample (39 test months, Jan 2021 - Mar 2024); adding the calendar spread does not improve accuracy.

