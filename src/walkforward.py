"""Expanding-window walk-forward validation.

For each test year Y:
    train = all rows with date < (1 Jan Y) minus a gap of h days
    test  = all rows in year Y
The gap removes training rows whose target window (t+1 ... t+h) would
overlap the test year, so no future information leaks into training.
"""
import numpy as np
import pandas as pd

from . import config


def yearly_folds(dates: pd.DatetimeIndex, first_test_year: int,
                 last_test_year: int = config.LAST_TEST_YEAR):
    years = sorted(set(dates.year))
    for y in years:
        if first_test_year <= y <= last_test_year:
            yield y


def run_walkforward(df: pd.DataFrame, model_cls, h: int, first_test_year: int) -> pd.DataFrame:
    """Run one model on one asset (or a pooled table) for one horizon.

    Returns a DataFrame with date, asset, test year, y_true and y_pred.
    """
    target = f"y_{h}"
    df = df.sort_index()
    out = []
    for year in yearly_folds(df.index, first_test_year):
        test_start = pd.Timestamp(f"{year}-01-01")
        context = df[df.index < test_start]
        train = context[context.groupby("asset").cumcount(ascending=False) >= h]
        test = df[(df.index >= test_start) & (df.index.year == year)]
        test = test.dropna(subset=[target])
        if len(train) < 500 or test.empty:
            continue
        model = model_cls().fit(train.dropna(subset=["har_m"]), h)
        pred = model.predict(test, context=context)
        out.append(pd.DataFrame({
            "asset": test["asset"].to_numpy(),
            "year": year,
            "y_true": test[target].to_numpy(),
            "y_pred": np.asarray(pred),
            # chosen hyperparameters of this fold (empty for untuned models)
            "params": str(getattr(model, "best_params", "")),
        }, index=test.index))
    return pd.concat(out) if out else pd.DataFrame()