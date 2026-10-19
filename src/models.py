"""All forecasting models behind one interface.

Every model has:
    fit(train_df, h)  -> self
    predict(test_df)  -> np.ndarray of predicted log-variance (target y_h)

`train_df` / `test_df` are slices of the feature table for ONE asset
(or several assets for pooled models), sorted by date.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config


class Naive:
    """Forecast = average variance of the last h days (random walk on vol)."""
    name = "naive"

    def fit(self, train, h):
        self.h = h
        return self

    def predict(self, test):
        return {1: test["har_d"], 5: test["har_w"], 22: test["har_m"]}.get(
            self.h, test["har_d"]).to_numpy()


class _Sklearn:
    """Wraps any sklearn regressor on a list of feature columns."""
    features: list[str] = []

    def make(self):
        raise NotImplementedError

    def fit(self, train, h):
        self.target = f"y_{h}"
        cols = [c for c in self.features if c in train and train[c].notna().any()]
        self.cols = cols
        d = train.dropna(subset=cols + [self.target])
        self.model = self.make().fit(d[cols], d[self.target])
        return self

    def predict(self, test):
        X = test[self.cols].fillna(test[self.cols].median())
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
               [f"est_{name}" for name in ESTIMATORS]
# Columns that are entirely NaN for an asset (e.g. the target's own est_ column,
# or log_vix for crypto) are dropped automatically in _Sklearn.fit.


class Lasso(_Sklearn):
    name = "lasso"
    features = ALL_FEATURES

    def make(self):
        # TimeSeriesSplit-style CV is done by walkforward via the inner split;
        # here a small internal CV picks alpha on the training data only.
        return make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=20000, random_state=config.SEED))


class Ridge(_Sklearn):
    name = "ridge"
    features = ALL_FEATURES

    def make(self):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


class RandomForest(_Sklearn):
    name = "rf"
    features = ALL_FEATURES

    def make(self):
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=20,
                                     max_features=0.5, n_jobs=-1,
                                     random_state=config.SEED)


class LightGBM(_Sklearn):
    name = "lgbm"
    features = ALL_FEATURES

    def make(self):
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03,
                                 num_leaves=15, min_child_samples=30,
                                 subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=config.SEED,
                                 verbose=-1)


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

    def predict(self, test):
        full = pd.concat([self.train, test])
        g = self._forecasts(full)
        tr = self.train.assign(g=g.reindex(self.train.index)).dropna(subset=["g", self.target])
        calib = LinearRegression().fit(tr[["g"]], tr[self.target])
        gt = g.reindex(test.index).ffill().bfill().to_frame("g")
        return calib.predict(gt)


MODELS = {m.name: m for m in [Naive, GARCH, HAR, Lasso, Ridge, RandomForest, LightGBM]}