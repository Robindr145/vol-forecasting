"""Tests for the pooled models (src/pooled.py, src/nn.py) on small synthetic data.

    python -m pytest tests/test_nn.py      (skipped when torch/optuna are not installed)

The no-look-ahead test is the important one: if everything after a date is
replaced by noise, the forecasts made before that date must not change.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("optuna")

from src import config  # noqa: E402
from src.features import build_asset_table  # noqa: E402
from src.pooled import Preprocessor, run_pooled_walkforward  # noqa: E402
from tests.test_pipeline import synthetic_ohlc  # noqa: E402


def _table():
    tabs = []
    for i, (a, c, scale) in enumerate([("SPY", "equity", 1.0), ("TLT", "bond", 0.5), ("AAPL", "stock", 1.6)]):
        d = synthetic_ohlc(n=1800, seed=i)
        d.index = pd.bdate_range("2004-01-01", periods=len(d))
        for col in ["open", "high", "low", "close"]:
            d[col] = 100 * np.exp(np.log(d[col] / 100) * scale)
        tabs.append(build_asset_table(d, a, c))
    t = pd.concat(tabs)
    t.index.name = "date"
    return t


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(config, "NN_STEPS_PER_EPOCH", 10)
    monkeypatch.setattr(config, "NN_MAX_EPOCHS", 4)
    monkeypatch.setattr(config, "NN_PATIENCE", 2)
    monkeypatch.setattr(config, "LAST_TEST_YEAR", 2009)
    from src.models import LightGBM
    monkeypatch.setattr(LightGBM, "grid", LightGBM.grid[:2])
    return _table()


def test_inputs_use_training_statistics_only(small):
    train = small[small.index < "2008-01-01"]
    prep = Preprocessor().fit(train)
    x, level = prep.transform(small)
    assert np.isfinite(x).all() and np.isfinite(level).all()
    # levels come from the training rows only
    assert np.allclose(prep.levels["SPY"], train.loc[train.asset == "SPY", "har_d"].mean())


@pytest.mark.parametrize("kind", ["ridge_pool", "lgbm_pool", "mlp", "lstm"])
def test_no_look_ahead(small, kind, tmp_path):
    kw = dict(n_trials=2, n_seeds=1, tuning_path=tmp_path / "tuning.json", log=lambda *a: None)
    a = run_pooled_walkforward(small, kind, 1, **kw)
    noisy = small.copy()
    cut = pd.Timestamp("2009-07-01")
    num = [c for c in noisy.columns if noisy[c].dtype.kind == "f"]
    late = noisy.index >= cut
    noisy.loc[late, num] = np.random.default_rng(0).normal(0, 50, (late.sum(), len(num)))
    b = run_pooled_walkforward(noisy, kind, 1, **kw)    # reuses the tuned settings in tuning.json
    before = a.index < cut
    assert before.any() and np.isfinite(a.y_pred).all()
    assert np.allclose(a.y_pred[before].to_numpy(), b.y_pred[b.index < cut].to_numpy())