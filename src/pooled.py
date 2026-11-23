"""Pooled models: ONE model for all assets together, per walk-forward year.

Four kinds, all on exactly the same inputs, validation period and rules:
    ridge_pool   linear model with an L2 penalty
    lgbm_pool    gradient boosting (LightGBM)
    mlp, lstm    neural networks (src/nn.py)

Why pooled. A single asset has 2,000-8,000 daily rows; all assets together
~500,000. Volatility behaves alike across markets (clustering, mean reversion,
leverage effect), so a model can learn that shared behaviour from all of them.
The pooled Ridge and LightGBM are the fair counterparts of the networks: if a
network beats the per-asset models, they show whether that comes from the
network or simply from training on all assets at once.

Comparable across assets (Preprocessor). Levels differ a lot (SHY ~ -15,
crypto ~ -6 in log variance). Every log-variance input and the target are
taken relative to the asset's own mean log-variance in the training window
(its "level"); returns are divided by the asset's typical daily volatility.
All inputs are then standardised with training statistics only. Missing inputs
(no volume for indices, no VIX for crypto, ...) become 0 plus a 0/1 "missing"
indicator. The asset class is an input (0/1 columns).

Walk-forward (run_pooled_walkforward): the same rules as walkforward.py. Train
on everything before 1 January of the test year minus an h-day gap per asset;
an asset is tested from its class's first test year once it has 500 training
days. Hyperparameters are chosen on the last NN_VAL_FRAC of the training dates
(after another h-day gap), never on the test year; they are searched again
every NN_RETUNE_EVERY years, the model is refitted every year.
"""
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_GROUPS
from .targets import ESTIMATORS

POOLED_KINDS = ["ridge_pool", "lgbm_pool", "mlp", "lstm"]
NN_KINDS = ["mlp", "lstm"]

# Inputs in log-variance units: taken relative to the asset's level.
LOGVAR = (["har_d", "har_w", "har_m", "overnight"] + [f"est_{n}" for n in ESTIMATORS]
          + ["rv_d", "rv_w", "us_d", "us_w", "btc_d", "btc_w"])
# Implied volatility indices (annualised %): converted to daily log variance first.
IMPLIED = ["log_vix", "log_ivol"]
# Inputs that are already relative or scale-free.
RELATIVE = ["rel_volume", "rel_trades", "taker_buy_share",
            "gap_q", "gap_y", "gap_ewm63", "gap_ewm250"]


def qlike_np(y, p):
    d = np.clip(np.asarray(y) - np.asarray(p), -20, 20)
    return float(np.mean(np.exp(d) - d - 1))


class Preprocessor:
    """Turns feature-table rows into model inputs, with training statistics only."""

    def __init__(self, dropped_groups=()):
        dropped = {c for g in dropped_groups for c in FEATURE_GROUPS[g]}
        self.logvar = [c for c in LOGVAR if c not in dropped]
        self.implied = [c for c in IMPLIED if c not in dropped]
        self.relative = [c for c in RELATIVE if c not in dropped]
        self.asym = "asym" not in dropped_groups
        self.calendar = "calendar" not in dropped_groups

    def _level(self, df):
        lv = df["asset"].map(self.levels).astype(float)
        return lv.fillna(self.global_level).to_numpy()

    def _raw(self, df):
        """Engineered inputs before scaling (NaN where the input does not exist)."""
        lv = self._level(df)
        cols = {}
        for c in self.logvar:
            if c in df:
                cols[c] = df[c].to_numpy() - lv
        for c in self.implied:
            if c in df:   # log(annualised %) -> daily log variance, relative to the level
                cols[c] = 2 * (df[c].to_numpy() - np.log(100)) - np.log(252) - lv
        for c in self.relative:
            if c in df:
                cols[c] = df[c].to_numpy()
        if self.asym:
            ret_z = np.clip(df["ret"].to_numpy() / np.exp(lv / 2), -10, 10)
            cols["ret_z"] = ret_z
            cols["neg_ret_z"] = np.minimum(ret_z, 0)
            cols["har_d_down"] = (df["har_d"].to_numpy() - lv) * (df["ret"].to_numpy() < 0)
        out = pd.DataFrame(cols, index=df.index)
        if self.calendar:
            for d in range(7):
                out[f"day_{d}"] = (df["dow"].to_numpy() == d).astype(float)
        for c in config.CLASSES:
            out[f"class_{c}"] = (df["asset_class"].to_numpy() == c).astype(float)
        return out

    def fit(self, train: pd.DataFrame):
        self.levels = train.groupby("asset")["har_d"].mean()
        self.global_level = float(self.levels.mean())
        raw = self._raw(train)
        raw = raw.loc[:, raw.notna().any()]            # inputs that exist in training
        self.columns = list(raw.columns)
        self.mu = raw.mean()
        self.sd = raw.std().replace(0, 1).fillna(1)
        self.missing = [c for c in self.columns if raw[c].isna().any()]
        return self

    def transform(self, df: pd.DataFrame):
        """Returns (X float32 [n, n_inputs], level [n])."""
        raw = self._raw(df).reindex(columns=self.columns)
        z = ((raw - self.mu) / self.sd).clip(-10, 10)
        ind = raw[self.missing].isna().astype(float).add_prefix("missing_")
        x = pd.concat([z.fillna(0.0), ind], axis=1)
        return x.to_numpy(np.float32), self._level(df)


@dataclass
class Year:
    """Everything a model needs for one walk-forward year (rows sorted by asset, date)."""
    x: np.ndarray            # inputs [rows, n_inputs]
    y: np.ndarray            # target relative to the asset's level (NaN where unknown)
    asset: np.ndarray        # asset code per row
    klass: np.ndarray        # asset-class code per row
    first_row: np.ndarray    # first row of the row's asset (for sequences)
    fit: np.ndarray          # bool masks: fitting rows (training minus validation and gap)
    val: np.ndarray          # validation rows (end of the training window)
    train: np.ndarray        # all training rows
    test: np.ndarray         # test rows of this year
    h: int
    year: int


# ------------------------------------------------------- Ridge and LightGBM
# ~450,000 rows of correlated inputs: the best penalty can be large; with an upper
# end of 1e5 the search chose that edge in most years, so the grid now goes to 1e8
ALPHAS = [float(a) for a in np.logspace(-2, 8, 21)]


def _fit_ridge(yr, params, previous, n_trials, n_seeds, log):
    from sklearn.linear_model import Ridge
    if params is None:   # search: lowest validation QLIKE
        scores = {a: qlike_np(yr.y[yr.val], Ridge(alpha=a).fit(yr.x[yr.fit], yr.y[yr.fit])
                              .predict(yr.x[yr.val])) for a in ALPHAS}
        params = {"alpha": min(scores, key=scores.get)}
    val = qlike_np(yr.y[yr.val], Ridge(**params).fit(yr.x[yr.fit], yr.y[yr.fit]).predict(yr.x[yr.val]))
    model = Ridge(**params).fit(yr.x[yr.train], yr.y[yr.train])
    return model.predict(yr.x[yr.test]), params, {"val_qlike": val}, model.predict


def _fit_lgbm(yr, params, previous, n_trials, n_seeds, log):
    """Same early stopping and learning rate as the per-asset LightGBM (models.py), with
    a grid for ~450,000 rows (LightGBM.grid_pooled: up to 256 leaves)."""
    from .models import LightGBM
    helper = LightGBM()
    xf, yf, xv, yv = yr.x[yr.fit], yr.y[yr.fit], yr.x[yr.val], yr.y[yr.val]
    if params is None:
        best = (np.inf, None, None)
        for p in helper.grid_pooled:
            score, rounds = helper._score(p, xf, yf, xv, yv)
            if score < best[0]:
                best = (score, p, rounds)
        val, params, rounds = best
    else:
        val, rounds = helper._score(params, xf, yf, xv, yv)
    rounds = max(1, int(rounds))
    model = helper.make(**params, n_estimators=rounds).fit(yr.x[yr.train], yr.y[yr.train])
    return model.predict(yr.x[yr.test]), params, {"val_qlike": float(val), "rounds": rounds}, model.predict


def _fitter(kind):
    if kind == "ridge_pool":
        return _fit_ridge
    if kind == "lgbm_pool":
        return _fit_lgbm
    from .nn import fit_year            # needs torch and optuna
    return lambda *a, **k: fit_year(kind, *a, **k)


# ------------------------------------------------------------ walk-forward
def _gap_mask(asset_codes, mask, h):
    """Within `mask`, drop the last h rows of every asset (their targets reach past the cut)."""
    rows = np.flatnonzero(mask)
    from_end = pd.Series(asset_codes[rows]).groupby(asset_codes[rows]).cumcount(ascending=False)
    keep = np.zeros_like(mask)
    keep[rows[from_end.to_numpy() >= h]] = True
    return keep


def run_pooled_walkforward(table, kind, h, dropped_groups=(), done_years=(), tuning_path=None,
                           on_year=None, n_trials=None, n_seeds=None, log=print):
    """Expanding-window walk-forward for one pooled model and horizon.

    on_year(frame) is called after every test year (for saving); done_years are
    skipped. The chosen hyperparameters are kept in tuning_path (JSON) and reused
    when a run is resumed.
    """
    n_trials = n_trials or config.NN_TRIALS
    n_seeds = n_seeds or config.NN_SEEDS
    target = f"y_{h}"
    fit_model = _fitter(kind)

    table = (table.rename_axis("date").reset_index()
                  .sort_values(["asset", "date"], kind="stable").set_index("date"))
    dates = table.index.to_numpy()
    years = table.index.year.to_numpy()
    asset_codes = pd.factorize(table["asset"])[0]
    class_codes = table["asset_class"].map({c: i for i, c in enumerate(config.CLASSES)}).to_numpy()
    first_row = pd.Series(np.arange(len(table))).groupby(asset_codes).transform("min").to_numpy()
    has_y = table[target].notna().to_numpy() & table["har_m"].notna().to_numpy()
    first_test = table["asset_class"].map(
        lambda c: config.FIRST_TEST_YEAR["crypto" if c == "crypto" else "traditional"]).to_numpy()

    tuning = {}
    if tuning_path is not None and os.path.exists(tuning_path):
        with open(tuning_path) as f:
            tuning = json.load(f)
    key = lambda y: f"{kind}|h={h}|{y}"
    first_year = int(first_test.min())

    out = []
    for year in range(first_year, config.LAST_TEST_YEAR + 1):
        if year in done_years:
            continue
        start = np.datetime64(f"{year}-01-01")
        train_mask = _gap_mask(asset_codes, dates < start, h) & has_y
        n_train = pd.Series(train_mask).groupby(asset_codes).transform("sum").to_numpy()
        test_mask = (years == year) & has_y & (first_test <= year) & (n_train >= 500)
        if not test_mask.any():
            continue
        t0 = time.time()

        # inputs with this year's training statistics
        prep = Preprocessor(dropped_groups).fit(table[train_mask])
        x, level = prep.transform(table)
        y = table[target].to_numpy() - level

        # validation period: the last NN_VAL_FRAC of the training dates, after an h-day gap
        train_dates = np.unique(dates[train_mask])
        cut = train_dates[int(len(train_dates) * (1 - config.NN_VAL_FRAC))]
        fit_mask = _gap_mask(asset_codes, train_mask & (dates < cut), h) & train_mask
        val_mask = train_mask & (dates >= cut)
        yr = Year(x, y, asset_codes, class_codes, first_row, fit_mask, val_mask, train_mask,
                  test_mask, h, year)

        # hyperparameters: searched every NN_RETUNE_EVERY years (or if none yet)
        tune_years = sorted(int(k.split("|")[-1]) for k in tuning if k.startswith(f"{kind}|h={h}|"))
        due = (year - first_year) % config.NN_RETUNE_EVERY == 0
        search = (due and key(year) not in tuning) or not tune_years
        if search:
            previous = tuning[key(max(tune_years))]["params"] if tune_years else None
            params, use = None, year
        else:
            earlier = [y_ for y_ in tune_years if y_ <= year]
            use = max(earlier) if earlier else min(tune_years)
            params, previous = tuning[key(use)]["params"], None

        pred, params, info, predict = fit_model(yr, params, previous, n_trials, n_seeds, log)
        if search:
            tuning[key(year)] = {"params": params, **info}
            if tuning_path is not None:
                with open(tuning_path, "w") as f:
                    json.dump(tuning, f, indent=1)
            log(f"    tuned {kind} h={h} {year}: {params} {info}")

        # fit on (a sample of) the training rows, for the train-vs-test diagnostic
        sample = np.flatnonzero(train_mask)
        if len(sample) > 20000:
            sample = np.sort(np.random.default_rng(year).choice(sample, 20000, replace=False))
        info["train_qlike"] = qlike_np(y[sample], predict(sample if kind in NN_KINDS else x[sample]))

        frame = pd.DataFrame({
            "asset": table["asset"].to_numpy()[test_mask],
            "year": year,
            "y_true": table[target].to_numpy()[test_mask],
            "y_pred": np.asarray(pred) + level[test_mask],
            "params": json.dumps({**params, **info, "tuned_in": use}),
        }, index=table.index[test_mask])
        out.append(frame)
        log(f"{kind:10s} h={h:2d} {year}: {test_mask.sum():6d} preds, QLIKE train "
            f"{info['train_qlike']:.4f} / val {info['val_qlike']:.4f}, {time.time() - t0:5.0f}s")
        if on_year is not None:
            on_year(frame)
    return pd.concat(out) if out else pd.DataFrame()
