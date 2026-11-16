# Forecasting Volatility Across Asset Classes

Do machine learning models beat HAR and GARCH? Machine Learning course project (UGent, 2026–2027).

We forecast **how much** markets move (volatility), not **where** they move. The target is the log of the average daily variance over the next 1, 5 and 22 trading days, for 85 assets in seven classes: equity (15 ETFs: broad US, international, the nine sector SPDRs), stock (the 30 Dow Jones stocks, as in Christensen et al., 2023), intl (10 stock indices on their own exchange: Japan, Hong Kong, Korea, Australia, India, Germany, France, UK, euro area, Brazil), bond (7 ETFs), commodity (6), fx (5) and crypto (12 coins). The full list is in `src/config.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

```bash
python -m src.download          # 1. raw data -> data/raw/ (crypto takes a while; reruns only fetch what is missing)
python -m src.features          # 2. targets + features -> data/processed/
python -m src.run_experiment    # 3. walk-forward for all models -> results/
python -m src.analyze           # 4. every model vs HAR per asset, asset class, test year and volatility regime
python -m src.analyze --compare parkinson_base parkinson   # run B vs run A, model by model (ablation)
python -m pytest tests/         # smoke test on synthetic data (no download needed)
```

Run a subset: `python -m src.run_experiment --models har lgbm --horizons 1`, or only some assets: `--classes bond fx`, `--assets SPY TLT`. On the HPC: `qsub -v TARGET=parkinson,CLASSES=equity:bond run_target.pbs`.
The predictions are saved after every asset; `--resume` continues a stopped run (the HPC job script `run_target.pbs` always uses it).
Ablation: `python -m src.run_experiment --drop longmem --tag base` runs the ML models without a feature group (groups in `src/features.py`) and writes `predictions_<target>_base.parquet`; HAR always keeps its three features.

## Structure

| Path                 | Contents                                                                               |
| -------------------- | -------------------------------------------------------------------------------------- |
| `src/config.py`      | Assets, periods, horizons, paths, seed                                                 |
| `src/download.py`    | yfinance (daily OHLCV) and Binance Vision (1-min klines → daily)                       |
| `src/targets.py`     | Parkinson, Garman-Klass, realized variance                                             |
| `src/features.py`    | HAR, long memory, asymmetry, volume, overnight, order flow, VIX, implied vol, calendar |
| `src/models.py`      | Naive, GARCH(1,1) calibrated and raw, HAR, Lasso, Ridge, Random forest, LightGBM       |
| `src/walkforward.py` | Expanding-window yearly folds with an h-day gap                                        |
| `src/metrics.py`     | MSE, QLIKE, Diebold-Mariano (Newey-West)                                               |
| `src/analyze.py`     | Every model vs HAR per asset, asset class, test year and regime: QLIKE ratio, DM test  |
| `notebooks/`         | Exploration and report figures                                                         |
| `results/`           | Out-of-sample predictions and summaries                                                |

## Data sources

- Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance): daily OHLCV from 1993 (each asset from its launch or listing) to 2025, plus the VIX and the implied-volatility indices that Yahoo provides (VXN, VXD, GVZ, OVX, MOVE). For indices whose early history only has closing levels (high = low), those years are dropped (`features._drop_flat_start`). The download date, and any ticker that returned no data, is stored in `data/raw/traditional/DOWNLOADED_ON.txt`.
- [Binance public data](https://github.com/binance/binance-public-data): 1-minute spot klines from August 2017 (the start of the archive; each coin from its listing) to 2025.

## Methodology notes

- No shuffling: training data always precedes test data; a gap of h rows avoids target overlap.
- Scalers and hyperparameters are fit on training data only. Lasso, Ridge, Random forest and LightGBM are tuned inside every training window with time-ordered cross-validation: the last 4 blocks of 10% of the window are validation blocks, each predicted by a model fitted on all earlier data (minus the h-day gap), and the setting with the lowest mean QLIKE is refitted on the whole window. LightGBM picks its number of boosting rounds by early stopping on QLIKE. The chosen settings are stored per fold in the `params` column of the predictions.
- Long memory: HAR stops at a 22-day average. The ML models also get the gap between this month's log-variance and its 66- and 252-day averages and its exponentially weighted averages over all past days (half-life 63 and 250 days): a stationary measure of how far volatility is above or below its long-run level. A first version used the long-run levels themselves; they act as a label for the period and made the tree models overfit (clearly worse at h = 22). HAR itself keeps its classic three components.
- Data cleaning (`features.py`): high/low are widened to include open and close (rounding in adjusted prices); the first 5 days after a listing are dropped; a day with an impossible variance (zero, a high/low ratio above 20, i.e. a bad print, or, for the range-based Parkinson, Garman-Klass and Yang-Zhang estimators, more than ~150x below the asset's median of the past year) is replaced by the day before. Rogers-Satchell and close-to-close are legitimately near zero on many days, so they only get the first two checks. `python -m src.features` prints how many days that affects per asset.
- Walk-forward test years: 2008–2025 for traditional assets (so the financial crisis is in the test period) and 2021–2025 for crypto. An asset is tested from the first year with at least 500 training days, so ETFs that launched later join later.
- Implied volatility (`log_ivol`): the asset's own option-implied volatility index where one exists (e.g. VXN for QQQ, GVZ for gold, OVX for oil), otherwise its class's (VIX for equity ETFs, MOVE for bonds); other assets get none (every traditional asset still gets the VIX itself as a feature). Days before an index existed are filled with the training median, like any missing feature.
- Long memory is used for traditional assets only. For crypto, with a few years of history per training window, it made the forecasts significantly worse (ablation: 7–23% higher QLIKE at h = 22), while it helped equities at h = 1.
- Regimes (RQ3): every test day is labelled calm, normal or turbulent by the tercile of HAR's own forecast for that asset, so the split uses only information known at forecast time.
- GARCH forecasts close-to-close variance, i.e. the full 24 hours from close to close. `garch` maps it to the target with a linear calibration fitted on training data (needed for the range-based targets of traditional assets, which only cover trading hours). `garch_raw` is the same forecast without calibration; it is a fair comparison for the 24-hour targets (close-to-close, Yang-Zhang) and for crypto, which trades around the clock.
- `--resume` only runs the asset/model/horizon combinations that are not in the predictions file yet, so a model added later can be run on its own: the job script simply fills in what is missing.