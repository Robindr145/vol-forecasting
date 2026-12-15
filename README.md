# Forecasting Volatility Across Asset Classes

Do machine learning models beat HAR and GARCH? Machine Learning course project (UGent, 2026–2027).

We forecast **how much** markets move (volatility), not **where** they move. The target is the log of the average daily variance over the next 1, 5 and 22 trading days, for 85 assets in seven classes: equity (15 ETFs: broad US, international, the nine sector SPDRs), stock (the 30 Dow Jones stocks, as in Christensen et al., 2023), intl (10 stock indices on their own exchange: Japan, Hong Kong, Korea, Australia, India, Germany, France, UK, euro area, Brazil), bond (7 ETFs), commodity (6), fx (5) and crypto (12 coins). The full list is in `src/config.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-nn.txt   # only for the neural networks (torch, optuna)
```

## Pipeline

```bash
python -m src.download          # 1. raw data -> data/raw/ (crypto takes a while; reruns only fetch what is missing)
python -m src.features          # 2. targets + features -> data/processed/
python -m src.run_experiment    # 3. walk-forward for all models -> results/
python -m src.analyze           # 4. every model vs HAR per asset, asset class, test year and volatility regime
python -m src.analyze --compare parkinson_base parkinson   # run B vs run A, model by model (ablation)
python -m src.analyze --bias-correct                       # the same after a fair scale correction (see below)
python -m src.economic         # 5. economic value of the h=1 forecasts: volatility targeting and 1% VaR
python -m pytest tests/         # smoke test on synthetic data (no download needed)
cd report && python make_assets.py   # 6. figures and tables of the report from results/ (then: latexmk -pdf main.tex)
```

Run a subset: `python -m src.run_experiment --models har lgbm --horizons 1`, or only some assets: `--classes bond fx`, `--assets SPY TLT`. On the HPC: `qsub -v TARGET=parkinson,CLASSES=equity:bond run_target.pbs`.
The predictions are saved after every asset; `--resume` continues a stopped run (the HPC job script `run_target.pbs` always uses it).
Pooled models (one model for all assets): `python -m src.run_experiment --models ridge_pool lgbm_pool mlp lstm --horizons 1` (not in the default list). They write `results/pooled/predictions_<target>_<model>_h<h>.parquet` and their chosen hyperparameters to `results/pooled/tuning_...json`; `analyze` picks them up automatically. It also adds two forecast combinations (equal-weight means of log forecasts, nothing estimated): `combo` = HAR, pooled Ridge and the LSTM (members picked after the main results: a summary), and `combo_all` = every model except the naive forecast and the uncalibrated GARCH (a rule fixed in advance). `analyze` labels the regimes in two ways (see Methodology notes).
Redo part of a run after the features changed: `python -m src.run_experiment --forget --classes intl crypto` (or `--models lasso ridge`), then run again with `--resume`.
HPC: `hpc/submit.sh <part> <target>` submits all jobs of one part (redo, pooled, mlp, lstm, ablation, ablation_pooled, wide, harpool, robust_pooled) as chains of 12-hour jobs; `hpc/submit.sh` without arguments lists them.
Ablation: `python -m src.run_experiment --drop longmem --tag base` runs the ML models without a feature group (groups in `src/features.py`) and writes `predictions_<target>_base.parquet`; HAR always keeps its three features. `python -m src.features --crypto-longmem` writes `features_<target>_cryptolm.parquet` (long memory also for crypto) for the crypto ablation.

## Structure

| Path                 | Contents                                                                               |
| -------------------- | -------------------------------------------------------------------------------------- |
| `src/config.py`      | Assets, periods, horizons, paths, seed                                                 |
| `src/download.py`    | yfinance (daily OHLCV) and Binance Vision (1-min klines → daily)                       |
| `src/targets.py`     | Parkinson, Garman-Klass, realized variance                                             |
| `src/features.py`    | HAR, long memory, asymmetry, volume, overnight, order flow, VIX, implied vol, realized variance, spillovers, calendar |
| `src/models.py`      | Naive, GARCH(1,1) calibrated and raw, HAR, Lasso, Ridge, Random forest, LightGBM       |
| `src/pooled.py`      | Pooled models (one for all assets): inputs, walk-forward, Ridge and LightGBM           |
| `src/nn.py`          | The pooled neural networks (MLP, LSTM), tuned with Optuna                              |
| `hpc/`               | `submit.sh` (one command per part of the HPC work) and the generic job script          |
| `src/walkforward.py` | Expanding-window yearly folds with an h-day gap                                        |
| `src/metrics.py`     | MSE, QLIKE, Diebold-Mariano (HAC, Bartlett weights)                                    |
| `src/run_experiment.py` | Entry point of the walk-forward: runs the models over all assets and horizons, `--resume`, `--drop`, `--tag` |
| `src/analyze.py`     | Every model vs HAR per asset, asset class, test year and regime: QLIKE ratio, DM test, MCS, combinations |
| `src/economic.py`    | Economic value of the h=1 forecasts: volatility targeting and 1% VaR (hit rate, Kupiec, tick loss) |
| `src/check_data.py`  | Sanity checks on the raw data and the feature table, first exploratory figures         |
| `tests/`             | Pipeline smoke test and leakage test of the pooled models (`test_nn.py`, needs torch)  |
| `report/`            | LaTeX source of the report, `make_assets.py` (all figures and tables from `results/`), PDF |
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
- Regimes (RQ3): every test day is labelled calm, normal or turbulent by the tercile, per asset over the test period, of (a) HAR's own forecast (`analysis_regime_*.csv`) or (b) the past realised volatility, the mean variance of the last 22 days (`har_m`, `analysis_regime_past_*.csv`). Both use only information known at forecast time. Label (b) belongs to no model and is the main split in the report: label (a) picks, as "turbulent", the days on which HAR's forecast is high, and so also those on which it is too high, which flatters every other model there.
- GARCH forecasts close-to-close variance, i.e. the full 24 hours from close to close. `garch` maps it to the target with a linear calibration fitted on training data (needed for the range-based targets of traditional assets, which only cover trading hours). `garch_raw` is the same forecast without calibration; it is a fair comparison for the 24-hour targets (close-to-close, Yang-Zhang) and for crypto, which trades around the clock.
- Pooled models (`src/pooled.py`, `src/nn.py`; the module docstrings explain every choice): one model for all assets together, so a network has enough data; the pooled Ridge and LightGBM are its fair counterparts (did a network win because it is a network, or because it saw all assets?). Log-variance inputs and the target are taken relative to each asset's mean in the training window, then standardised with training statistics; missing inputs get a 0/1 indicator; the asset class is an input. The MLP sees today's inputs, the LSTM the last 22, 66 or 132 days (tuned). Each network is a linear model plus a nonlinear part, with optionally (tuned) a small asset-specific embedding and equal sampling of the asset classes. Hyperparameters (Optuna for the networks, the same grid and early stopping as the per-asset models for LightGBM, an alpha grid for Ridge) are chosen on the last 10% of the training dates after an h-day gap, every 3 years; the forecast of a network is the mean of 5 networks. A test shows that replacing all data after a date by noise leaves earlier forecasts unchanged, for all four pooled models (`tests/test_nn.py`).
- Features from other markets, and when they are known: international indices close hours before New York, so they get the VIX and the S&P 500 volatility (`us_d`, `us_w`) of the PREVIOUS US session (an earlier version used the same date, which the models could not have known). All coins share the UTC day, so Bitcoin's volatility of the same day (`btc_d`, `btc_w`) is known at every coin's close. Crypto also gets its realized variance from 5-minute returns (`rv_d`, `rv_w`), a far more precise measurement of today's variance. The linear models get the day of the week as 0/1 columns.
- Diagnostics (`analyze`, `diagnostics_<target>.csv`): per model the bias, the Mincer-Zarnowitz slope (1 = well calibrated, below 1 = forecasts move too much, above 1 = too little), R², the QLIKE that is lost through scale alone, and for the pooled models training vs validation QLIKE (overfitting). The Model Confidence Set (Hansen, Lunde & Nason 2011; `mcs_<target>.csv`) gives per class and horizon the models that cannot be told apart from the best, one test instead of many pairwise ones.
- Noise floor: even a perfect forecast has a QLIKE above 0, because the target is itself a noisy measurement. Simulated (driftless random walk) at h = 1 / 22: Garman-Klass 0.13 / 0.006, Parkinson 0.17 / 0.009, Rogers-Satchell 0.19 / 0.008, close-to-close 1.28 / 0.05. At h = 1 a large part of every model's error is this noise; at h = 22 almost none.
- Bias correction (`analyze --bias-correct`): models fitted on log variance forecast E[log v], which is below log E[v]; QLIKE punishes forecasts that are too low, so they lose on scale alone, while a network trained on QLIKE learns the scale itself. On synthetic data this scale effect was the entire advantage of the networks. The correction shifts every model's log forecast by log(mean(exp(error))) from its own errors in earlier test years (the QLIKE-optimal constant, no look-ahead); the first test year of each asset is left out because it has no earlier errors. Report both versions; compare the networks with the other models on the corrected one.
- `--resume` only runs the asset/model/horizon combinations that are not in the predictions file yet, so a model added later can be run on its own: the job script simply fills in what is missing.