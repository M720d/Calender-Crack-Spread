# Refinery Margin Hedging with Calendar and Crack Spreads

FRE-GY 6921 term project: a term-structure-aware hedge for a U.S. independent refiner. The refiner locks in its 3:2:1 crack for Jan–Jun 2027 production with NYMEX CL, RB and HO futures; the valuation date is late Nov 2026. See the proposal: [reports/Revised_Term_Group_Project_Proposal_v2.pdf](reports/Revised_Term_Group_Project_Proposal_v2.pdf).

**Phase: data layer done** (ingest → contract calendar → processed + stitched panels → live curve → QA). Models (Q1–Q3) → dashboard come next.

## Build the data
```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.build_all                 # download everything + rebuild all files
.venv/bin/python -m src.build_all --skip-ingest   # rebuild from data already on disk
```
No API keys are needed. Run it daily after 2:30 pm ET to keep the live curve history growing.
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

## Next steps
- [x] Ingest scripts (EIA, FRED, Yahoo Finance); all series IDs verified
- [x] Contract calendar (2006–2029), checked against EIA label switches
- [x] Processed panels: prices, same-contract legs, stitched crack + calendar, live curve, QA
- [x] Proposal v2: data sources, neural network, Section 7 as data-integration status
- [ ] `src/models/hedge.py` (Q1), `carry.py` (Q2), `forecast.py` (Q3)
- [ ] Dashboard (Streamlit live demo)
- [ ] Rerun `build_all` daily until the demo to keep the live curve history growing

## Q3 · Forecasting the crack (Millicent)
Does the CL calendar spread improve out-of-sample forecasts of the next-month 3:2:1 crack change vs a random walk?
```bash
.venv/bin/python -m src.models.run_q3     # monthly dataset -> baselines -> neural net -> RBF net -> robustness -> figures (~1.5 min)
```
| Step | Code | Output |
|---|---|---|
| Monthly features + target | `src/features/monthly.py` | `data/processed/monthly_forecast.parquet`, `monthly_live.parquet` |
| Random walk, mean, linear | `src/models/forecast.py` | `data/processed/results/q3_baseline_*` |
| Neural network (tuned 2018-2020) | `src/models/nn_forecast.py` | `results/q3_nn_*`, `q3_live_forecast.csv` |
| RBF network | `src/models/rbf_forecast.py` | `results/q3_rbf_*` |
| Robustness (alt target, extra features) | `src/models/robustness.py` | `results/q3_robustness.csv` |
| Live-demo forecast function | `src/models/q3_live.py` | used by the dashboard |
| Report figures and tables | `src/reports/q3_figures.py` | `reports/figures/q3_fig*.png`, `reports/tables/q3_*` |

Result: no model significantly beats the random walk out of sample (39 test months, Jan 2021 - Mar 2024); adding the calendar spread does not improve accuracy.

