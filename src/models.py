"""All forecasting models behind one interface.

Every model has:
    fit(train_df, h)                 -> self
    predict(test_df, context=None)   -> np.ndarray of predicted log-variance (target y_h)

`train_df` / `test_df` are slices of the feature table for ONE asset
(or several assets for pooled models), sorted by date.
`context` = ALL rows before the test year (no gap). Only GARCH uses it: it needs
the full history of past returns.
"""
import inspect

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso as SkLasso
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .metrics import qlike


class Naive:
    """Forecast = average variance of the last h days (random walk on vol)."""
    name = "naive"

    def fit(self, train, h):
        self.h = h
        return self

    def predict(self, test, context=None):
        return {1: test["har_d"], 5: test["har_w"], 22: test["har_m"]}.get(
            self.h, test["har_d"]).to_numpy()


class _Sklearn:
    """Wraps any sklearn regressor on a list of feature columns.

    A subclass with a non-empty `grid` is tuned inside every training window
    with time-ordered cross-validation: the last `config.CV_SPLITS` blocks of the
    window (each `config.VAL_BLOCK` of its days) are validation blocks, and each
    block is predicted by a model fitted on all earlier rows, minus an h-day gap.
    The grid point with the lowest mean QLIKE over the blocks is refitted on the
    whole window. The test year is never used for this choice.
    """
    features: list[str] = []
    grid: list[dict] = []

    def make(self, **params):
        raise NotImplementedError

    def fit(self, train, h):
        self.h = h
        self.target = f"y_{h}"
        cols = [c for c in self.features if c in train and train[c].notna().any()]
        self.cols = cols
        d = train.dropna(subset=["har_d", "har_w", "har_m", self.target])
        # Remaining gaps in secondary features are filled with the TRAINING median;
        # the same values are reused at prediction time (never test statistics).
        self.fill = d[cols].median()
        X, y = d[cols].fillna(self.fill), d[self.target].to_numpy()
        self.best_params = self._tune(d, X, y) if self.grid else {}
        self.model = self.make(**self.best_params).fit(X, y)
        return self

    def _splits(self, d):
        """Yield (fit rows, validation rows) as positions, oldest block first."""
        dates = d.index.unique().sort_values()
        n = len(dates)
        block = max(1, int(n * config.VAL_BLOCK))
        for k in range(config.CV_SPLITS, 0, -1):
            start = dates[n - k * block]
            stop = dates[n - (k - 1) * block] if k > 1 else None
            before = np.asarray(d.index < start)
            # Same gap as in walkforward.py: the last h rows per asset before the
            # block have targets that overlap it, so they are not fitted on.
            from_end = d[before].groupby("asset").cumcount(ascending=False).to_numpy()
            fit_pos = np.flatnonzero(before)[from_end >= self.h]
            in_block = ~before if stop is None else ~before & np.asarray(d.index < stop)
            yield fit_pos, np.flatnonzero(in_block)

    def _score(self, params, X_fit, y_fit, X_val, y_val):
        """QLIKE of one grid point on one validation block (and nothing extra)."""
        model = self.make(**params).fit(X_fit, y_fit)
        return qlike(y_val, model.predict(X_val)), None

    def _finish(self, params, extras):
        """The settings for the final fit; LightGBM adds its number of rounds."""
        return params

    def _tune(self, d, X, y):
        """Return the grid point with the lowest mean QLIKE over the validation blocks."""
        splits = list(self._splits(d))
        best_score, best_params, best_extras = np.inf, None, None
        for params in self.grid:
            results = [self._score(params, X.iloc[f], y[f], X.iloc[v], y[v]) for f, v in splits]
            score = float(np.mean([r[0] for r in results]))
            if score < best_score:
                best_score, best_params, best_extras = score, params, [r[1] for r in results]
        self.cv_qlike = best_score
        return self._finish(best_params, best_extras)

    def predict(self, test, context=None):
        X = test[self.cols].fillna(self.fill)
        return self.model.predict(X)


class HAR(_Sklearn):
    """Corsi (2009): linear regression on daily, weekly and monthly log-vol."""
    name = "har"
    features = ["har_d", "har_w", "har_m"]

    def make(self):
        return LinearRegression()


from .targets import ESTIMATORS

ALL_FEATURES = ["har_d", "har_w", "har_m", "neg_ret", "har_d_down", "rel_volume",
                "overnight", "rel_trades", "taker_buy_share", "log_vix", "dow"] + \
               [f"est_{name}" for name in ESTIMATORS] + \
               ["gap_q", "gap_y", "gap_ewm63", "gap_ewm250"] + \
               ["log_ivol"] + \
               ["rv_d", "rv_w", "us_d", "us_w", "btc_d", "btc_w"]   # see features.FEATURE_GROUPS
# The linear models get the day of the week as 0/1 columns instead of a number.
LINEAR_FEATURES = [c for c in ALL_FEATURES if c != "dow"] + [f"dow_{d}" for d in range(1, 7)]
# Columns that are entirely NaN for an asset (e.g. the target's own est_ column,
# or log_vix for crypto) are dropped automatically in _Sklearn.fit.


class Lasso(_Sklearn):
    """Linear regression on all features with an L1 penalty (sets weak weights to 0).
    The penalty strength alpha is tuned with the same validation blocks and QLIKE
    as the tree models, so every model is chosen by the same rule."""
    name = "lasso"
    features = LINEAR_FEATURES
    grid = [{"alpha": float(a)} for a in np.logspace(-4, 0, 13)]

    def make(self, alpha=1e-3):
        return make_pipeline(StandardScaler(), SkLasso(alpha=alpha, max_iter=100000))


class Ridge(_Sklearn):
    """Linear regression on all features with an L2 penalty (shrinks all weights)."""
    name = "ridge"
    features = LINEAR_FEATURES
    grid = [{"alpha": float(a)} for a in np.logspace(-3, 4, 15)]

    def make(self, alpha=1.0):
        return make_pipeline(StandardScaler(), SkRidge(alpha=alpha))


class RandomForest(_Sklearn):
    """Average of many decision trees, each grown on a bootstrap sample."""
    name = "rf"
    features = ALL_FEATURES
    # Leaf size controls how much each tree may overfit; max_features how
    # different the trees are.
    grid = [{"min_samples_leaf": leaf, "max_features": feat}
            for leaf in (5, 10, 20, 50, 100) for feat in (0.2, 0.33, 0.5, 0.75, 1.0)]
    # More trees only make the average more stable; they barely change which
    # leaf size or max_features is best. So tuning uses fewer, the final fit more.
    # Wider grid (run_experiment --wide-grid): with the grid above, the per-asset
    # forests often chose an edge (max_features 0.2 in 55% of the folds).
    grid_wide = [{"min_samples_leaf": leaf, "max_features": feat}
                 for leaf in (2, 5, 10, 20, 50, 100, 200, 300)
                 for feat in (0.1, 0.2, 0.33, 0.5, 1.0)]
    TUNE_TREES, FINAL_TREES = 200, 500

    def make(self, n_estimators=FINAL_TREES, min_samples_leaf=20, max_features=0.5):
        return RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                     max_features=max_features, n_jobs=-1,
                                     random_state=config.SEED)

    def _score(self, params, X_fit, y_fit, X_val, y_val):
        model = self.make(**params, n_estimators=self.TUNE_TREES).fit(X_fit, y_fit)
        return qlike(y_val, model.predict(X_val)), None


def _qlike_eval(y_true, y_pred):
    """QLIKE as a LightGBM evaluation metric (name, value, higher_is_better)."""
    return "qlike", qlike(y_true, y_pred), False


class LightGBM(_Sklearn):
    """Gradient boosting: trees built one after another, each correcting the last.

    The number of boosting rounds is not on the grid: on every validation block
    the model keeps adding trees until QLIKE stops improving for 100 rounds
    (early stopping). The final model uses the mean best number of rounds over
    the blocks.
    """
    name = "lgbm"
    features = ALL_FEATURES
    grid = [{"num_leaves": leaves, "min_child_samples": child, "reg_lambda": lam}
            for leaves in (4, 8, 16, 32) for child in (20, 50, 100) for lam in (0.0, 5.0)]
    # Wider grid (run_experiment --wide-grid): per asset, num_leaves 4 was chosen in
    # 54% of the folds and min_child_samples sat on an edge in 73%.
    grid_wide = [{"num_leaves": leaves, "min_child_samples": child, "reg_lambda": lam}
                 for leaves in (2, 4, 8, 16, 32, 64) for child in (10, 30, 100, 300)
                 for lam in (0.0, 5.0)]
    # Pooled LightGBM (pooled.py): ~450,000 rows support bigger trees; with the
    # per-asset grid it chose the largest num_leaves (32) in most searches.
    grid_pooled = [{"num_leaves": leaves, "min_child_samples": child, "reg_lambda": lam}
                   for leaves in (4, 8, 16, 32, 64, 128, 256) for child in (20, 100, 500)
                   for lam in (0.0, 5.0)]
    MAX_ROUNDS, PATIENCE = 3000, 100

    def make(self, n_estimators=400, num_leaves=15, min_child_samples=30, reg_lambda=0.0):
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.03,
                                 num_leaves=num_leaves, min_child_samples=min_child_samples,
                                 reg_lambda=reg_lambda, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, metric="None",
                                 random_state=config.SEED, verbose=-1)

    def _score(self, params, X_fit, y_fit, X_val, y_val):
        import lightgbm as lgb
        model = self.make(**params, n_estimators=self.MAX_ROUNDS)
        # LightGBM 4.7 renamed eval_set to eval_X / eval_y; support both
        if "eval_X" in inspect.signature(model.fit).parameters:
            val = dict(eval_X=(X_val,), eval_y=(y_val,))
        else:
            val = dict(eval_set=[(X_val, y_val)])
        model.fit(X_fit, y_fit, **val, eval_metric=_qlike_eval,
                  callbacks=[lgb.early_stopping(self.PATIENCE, verbose=False)])
        return model.best_score_["valid_0"]["qlike"], model.best_iteration_

    def _finish(self, params, extras):
        return {**params, "n_estimators": max(1, int(round(np.mean(extras))))}


class GARCH:
    """GARCH(1,1) with Student-t errors on daily close-to-close returns.

    Parameters are estimated on the training window only; the test period is
    then filtered with those fixed parameters (no re-estimation, no look-ahead).

    GARCH forecasts close-to-close variance while our target is a range-based
    estimator, so the scales differ. We therefore calibrate with a one-variable
    linear regression of the target on log(GARCH forecast), fitted on training
    data only (a Mincer-Zarnowitz style mapping). Mention this in the report.
    """
    name = "garch"

    def fit(self, train, h):
        self.h, self.target = h, f"y_{h}"
        self.train_end = train.index.max()
        self.train = train
        return self

    def _forecasts(self, full):
        from arch import arch_model
        r = full["ret"].dropna() * 100
        am = arch_model(r, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
        res = am.fit(last_obs=self.train_end + pd.Timedelta(days=1), disp="off")
        fc = res.forecast(horizon=self.h, start=r.index[0], reindex=False)
        # mean of the h-step-ahead variances, back to decimal returns
        return np.log(fc.variance.mean(axis=1) / 1e4 + 1e-12)

    def predict(self, test, context=None):
        history = context if context is not None else self.train
        full = pd.concat([history, test])
        g = self._forecasts(full)
        tr = self.train.assign(g=g.reindex(self.train.index)).dropna(subset=["g", self.target])
        calib = LinearRegression().fit(tr[["g"]], tr[self.target])
        gt = g.reindex(test.index).ffill().fillna(tr["g"].mean()).to_frame("g")
        return calib.predict(gt)


class GARCHRaw(GARCH):
    """The same GARCH(1,1) forecast, but WITHOUT the calibration.

    GARCH forecasts the variance of close-to-close returns, which covers the full
    24 hours from one close to the next. That is directly comparable to targets
    that also cover 24 hours: close-to-close and Yang-Zhang (which adds the
    overnight move), and every target for crypto, which trades around the clock.
    For the range-based targets of traditional assets (trading hours only) the
    raw forecast is too high by design; there only the calibrated `garch` is fair.
    Comparing `garch` and `garch_raw` shows how much of GARCH's gap to HAR is
    the scale difference and how much is the model.
    """
    name = "garch_raw"

    def predict(self, test, context=None):
        history = context if context is not None else self.train
        g = self._forecasts(pd.concat([history, test]))
        fallback = g.reindex(self.train.index).mean()
        return g.reindex(test.index).ffill().fillna(fallback).to_numpy()


MODELS = {m.name: m for m in [Naive, GARCH, GARCHRaw, HAR, Lasso, Ridge, RandomForest, LightGBM]}