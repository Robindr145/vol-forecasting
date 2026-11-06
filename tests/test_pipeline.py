"""Smoke test on synthetic GARCH data: runs the whole pipeline end to end.

    python -m pytest tests/        (or: python tests/test_pipeline.py)
"""
import numpy as np
import pandas as pd

from src import config
from src.features import build_asset_table
from src.metrics import diebold_mariano, qlike_losses, summarize
from src.models import MODELS
from src.walkforward import run_walkforward


def synthetic_ohlc(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    w, a, b = 2e-6, 0.08, 0.9
    var, rets = 1e-4, []
    for _ in range(n):
        r = np.sqrt(var) * rng.standard_t(6) / np.sqrt(1.5)
        rets.append(r)
        var = w + a * r**2 + b * var
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.002, n))
    spread = np.abs(np.array(rets)) + np.abs(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * np.exp(spread / 2)
    low = np.minimum(open_, close) * np.exp(-spread / 2)
    idx = pd.bdate_range("2008-01-01", periods=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.lognormal(15, 0.3, n)}, index=idx)


def test_pipeline():
    # Small grids keep this smoke test fast; it checks that the pipeline runs,
    # not which hyperparameters win.
    MODELS["rf"].grid = MODELS["rf"].grid[:2]
    MODELS["lgbm"].grid = MODELS["lgbm"].grid[:2]
    tab = build_asset_table(synthetic_ohlc(), "SYN", "equity")
    preds = []
    for name, cls in MODELS.items():
        p = run_walkforward(tab, cls, 1, first_test_year=2018)
        assert not p.empty and np.isfinite(p.y_pred).all(), name
        preds.append(p.assign(model=name, h=1))
    preds = pd.concat(preds)
    s = summarize(preds).set_index("model")
    print(s[["n", "mse", "qlike"]].round(4))
    har = preds[preds.model == "har"]; nai = preds[preds.model == "naive"]
    print("DM har vs naive:", diebold_mariano(qlike_losses(har.y_true, har.y_pred),
                                              qlike_losses(nai.y_true, nai.y_pred)))
    assert s.loc["har", "qlike"] < s.loc["naive", "qlike"]


if __name__ == "__main__":
    test_pipeline()