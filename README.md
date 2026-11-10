# Forecasting Volatility Across Asset Classes

Do machine learning models beat HAR and GARCH? Machine Learning course project (UGent, 2026–2027).

We forecast **how much** markets move (volatility), not **where** they move. The target is the log of the average daily variance over the next 1, 5 and 22 trading days, for equities (SPY, QQQ, IWM), bonds (TLT), gold (GLD) and crypto (BTC, ETH, BNB, XRP).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

```bash
python -m src.download          # 1. raw data -> data/raw/ (once; crypto takes a while)
python -m src.features          # 2. targets + features -> data/processed/
python -m src.run_experiment    # 3. walk-forward for all models -> results/
python -m src.analyze           # 4. every model vs HAR per asset, asset class, test year and volatility regime
python -m src.analyze --compare parkinson_base parkinson   # run B vs run A, model by model (ablation)
python -m pytest tests/         # smoke test on synthetic data (no download needed)
```

Run a subset: `python -m src.run_experiment --models har lgbm --horizons 1`.
Ablation: `python -m src.run_experiment --drop longmem --tag base` runs the ML models without a feature group (groups in `src/features.py`) and writes `predictions_<target>_base.parquet`; HAR always keeps its three features.

## Structure

| Path                 | Contents                                                                                 |
| -------------------- | ---------------------------------------------------------------------------------------- |
| `src/config.py`      | Assets, periods, horizons, paths, seed                                                   |
| `src/download.py`    | yfinance (daily OHLCV) and Binance Vision (1-min klines → daily)                         |
| `src/targets.py`     | Parkinson, Garman-Klass, realized variance                                               |
| `src/features.py`    | HAR, long memory, asymmetry, volume, overnight, order flow, VIX, calendar; targets `y_h` |
| `src/models.py`      | Naive, GARCH(1,1), HAR, Lasso, Ridge, Random forest, LightGBM (one interface)            |
| `src/walkforward.py` | Expanding-window yearly folds with an h-day gap                                          |
| `src/metrics.py`     | MSE, QLIKE, Diebold-Mariano (Newey-West)                                                 |
| `src/analyze.py`     | Every model vs HAR per asset, asset class, test year and regime: QLIKE ratio, DM test    |
| `notebooks/`         | Exploration and report figures                                                           |
| `results/`           | Out-of-sample predictions and summaries                                                  |

## Data sources

- Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance): daily OHLCV, 2005–2025. The download date is stored in `data/raw/traditional/DOWNLOADED_ON.txt`.
- [Binance public data](https://github.com/binance/binance-public-data): 1-minute spot klines, 2018–2025.

## Methodology notes

- No shuffling: training data always precedes test data; a gap of h rows avoids target overlap.
- Scalers and hyperparameters are fit on training data only. Lasso, Ridge, Random forest and LightGBM are tuned inside every training window with time-ordered cross-validation: the last 4 blocks of 10% of the window are validation blocks, each predicted by a model fitted on all earlier data (minus the h-day gap), and the setting with the lowest mean QLIKE is refitted on the whole window. LightGBM picks its number of boosting rounds by early stopping on QLIKE. The chosen settings are stored per fold in the `params` column of the predictions.
- Long memory: HAR stops at a 22-day average. The ML models also get the gap between this month's log-variance and its 66- and 252-day averages and its exponentially weighted averages over all past days (half-life 63 and 250 days): a stationary measure of how far volatility is above or below its long-run level. A first version used the long-run levels themselves; they act as a label for the period and made the tree models overfit (clearly worse at h = 22). HAR itself keeps its classic three components.
- Regimes (RQ3): every test day is labelled calm, normal or turbulent by the tercile of HAR's own forecast for that asset, so the split uses only information known at forecast time.
- GARCH forecasts close-to-close variance; it is mapped to the range-based target with a linear calibration fitted on training data.