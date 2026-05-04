# FRED-MD Forecasting Experiment

This repository contains a Python pipeline for comparing forecasting models and multi-step forecasting strategies on selected FRED-MD macroeconomic series.

## Files

- `forecasting_pipeline.py` - main script for loading data, running forecasts, evaluating metrics, and saving result tables.
- `2026-02-MD.csv` - FRED-MD input data.
- `results_full.csv` - full long-form results for every compatible run.
- `results_summary.csv` - average results by horizon, model, and strategy.
- `results_best_by_horizon*.csv` - best model-strategy combinations by horizon.
- `results_best_strategy_per_model.csv` - best strategy within each model.
- `results_best_model_per_strategy.csv` - best model within each strategy.
- `results_compat_report.csv` - model-strategy combinations that were run or skipped.

## Requirements

Use Python 3.9 or newer. Install the required packages:

```bash
pip install numpy pandas scikit-learn statsmodels torch
```

`statsmodels` is needed for ETS. `torch` is needed for LSTM. If either package is missing, that model will be skipped and the regenerated results will differ from the included CSV files.

## How to Run

From the repository folder, run:

```bash
python forecasting_pipeline.py
```

The script will:

1. Load `2026-02-MD.csv`.
2. Apply FRED-MD transformation codes.
3. Forecast 10 selected macroeconomic series at 1, 3, 6, and 12-month horizons.
4. Evaluate MAE, RMSE, and SMAPE.
5. Save updated CSV result tables in the same folder.

## Notes

RMSE is treated as the primary metric. MAE and SMAPE are also reported, but SMAPE can be unstable for transformed series that take values near zero.

The experiment uses a chronological 80/20 train-test split and a univariate 12-lag forecasting setup for each series.
