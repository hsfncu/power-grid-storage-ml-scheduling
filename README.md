# Scenario-based scheduling of grid batteries under reversing inter-regional power flows

Code, redistributable raw data and derived results for the study
*When the usual battery schedule worsens corridor loading: scenario-based scheduling of grid storage
under reversing inter-regional power flows, with evidence from Taiwan*
(Wu-Der Jeng and Shyh-Fang Huang, Minghsin University of Science and Technology).

Taiwan's two north–south transmission corridors (Central–North, CN; South–Central, SC) now carry
their heaviest flows at night and in the reverse direction. A battery operated on the usual
midday-charge, evening-discharge routine can therefore increase corridor loading. The method in this
repository schedules a battery day-ahead in five steps, using public data only:

1. **Diagnose** when and in which direction each corridor is stressed.
2. **Forecast** next-day hourly corridor flows (XGBoost quantile regression, a temporal convolutional
   network and CatBoost; 184 tabular features).
3. **Represent tomorrow by whole-day scenarios**: resample complete daily forecast-error profiles of
   both corridors from past days, rescaled to the operating day's uncertainty (S = 100).
4. **Commit one schedule** by sample average approximation: a linear program (HiGHS) that minimises
   mean corridor exceedance across the scenarios, with a battery-to-corridor model derived from
   regional power balance and the location of compensating generation.
5. **Safeguard**: compare with a re-tuned fixed daily schedule and fall back to it if the advantage
   disappears.

## Repository layout

| Path | Content |
|---|---|
| `src/` | Download, dataset, forecasting, scheduling, evaluation and figure scripts (see below) |
| `data_raw/` | Raw input files as downloaded, limited to sources whose licences allow redistribution; checksums in `data_raw/SHA256SUMS` |
| `results_summary/` | Summary outputs (JSON) behind every number, table and figure of the study |
| `DATA_SOURCES.md` | Source, coverage and licence of every input |

## Scripts

| Step | Script | Output |
|---|---|---|
| Data download | `06_download_more.py`, `08_more_public_data.py`, `10_download_gaps.py`, `13c_download_forecast_full.py` | `data_raw/` |
| Recover earlier flow windows from Internet Archive captures and merge | `12_salvage_wayback.py` | `results/flows_10min_all.csv` |
| Hourly feature table | `33_build_dataset.py`, then `34_build_dataset_v2.py` | `results/dataset_v2/` |
| Compensation shares (battery-to-corridor model) | `23_compensation_empirical.py` | `results/compensation_shares.json` |
| Forecast-model search on the development data | `36_forecast_model_search.py` | `results/forecast_model_search_*.json` |
| Forecast cache (out-of-sample forecasts for every fold) | `42_forecast_cache.py small [test]` | `results/cache/` |
| Scheduling experiments and evaluation | `43_decision_experiments.py small <core\|scen\|sens> [dev\|test]` | `results/exp43_*` |
| Battery-size curve (125–2,000 MW) | `44_capacity_curve.py [dev\|test]` | `results/exp44_*` |
| Conventional routine (charge 10–14 h, discharge 17–21 h) | `46_conventional_rule.py`, `46b_decompose.py` | `results/exp46_*`, `results/exp46b_*` |
| Figures 1, 3 and 4 | `make_fig1_problem.py`, `make_fig3_evaluation.py`, `make_fig4_capacity.py` | `manuscript/figs/` |

Earlier stages kept for reference: `15_flow_forecast_v2.py` (first forecasting baseline) and
`24_final_test.py` (an earlier evaluation design, superseded by `42`–`44`).

Scripts are run from the repository root and read `data_raw/` and write `results/`. To redraw the
figures without rerunning the experiments, copy `results_summary/*` into `results/` first
(Figure 1 also needs `results/dataset_v2/hourly.csv.gz` from `34_build_dataset_v2.py`).
The development period is 1 May 2024–29 January 2026 (456 days with data); the evaluation period
1 February–30 June 2026 (150 days) was evaluated once after the method was frozen.

### Checksums at freeze

The method was frozen before the single evaluation run, and SHA-256 checksums of the two core
scripts were recorded:

```
043d98a2c9ed8a639d65403d63421c288d8469709a5dd48b93e0a3f4cbb048fa  src/42_forecast_cache.py
552e2c5301e1d7bc311126a88c45e6459d262be1c79d85156b21af83bcf01b15  src/43_decision_experiments.py
```

The copies published here differ from the frozen files only in their first line (a shortened
header comment); the code is identical.

## Running

The experiments were run on Ubuntu with an NVIDIA GPU (Python 3.12, CUDA 12.8).

```bash
uv venv && uv pip install -r requirements.txt
gunzip -k data_raw/taipower_unit_10min_001.json.gz data_raw/wayback/d006010_20241113022434_full.json.gz
```

Two large files are gzip-compressed to stay under GitHub's file-size limit; decompress them before
running. The ancillary-service market files of the Taipower Electricity Trading Platform are not
redistributed here; `06_download_more.py` downloads them from the platform's public download page.

## Licence

Code: MIT (see `LICENSE`). Data in `data_raw/` keep their original licences, listed in
`DATA_SOURCES.md`; Taiwan Power Company and government open data are used under the Open Government
Data License, Taiwan, version 1.0, Open-Meteo forecasts under CC BY 4.0.

## Contact

Shyh-Fang Huang, Department of Computer Science and Information Engineering, Minghsin University of
Science and Technology, Hsinchu County, Taiwan (hsf@must.edu.tw).
