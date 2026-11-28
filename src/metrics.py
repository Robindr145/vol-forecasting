"""Forecast evaluation: MSE, QLIKE and the Diebold-Mariano test."""
import numpy as np
import pandas as pd
from scipy import stats


def mse(y_true_log, y_pred_log) -> float:
    """MSE on log-variance."""
    return float(np.mean((np.asarray(y_true_log) - np.asarray(y_pred_log)) ** 2))


def qlike_losses(y_true_log, y_pred_log) -> np.ndarray:
    """QLIKE per observation on the variance scale (Patton 2011).

    Note: exp(E[log v]) underestimates E[v], and QLIKE punishes forecasts that
    are too low; see analyze.apply_bias_correction for the fair comparison.
    """
    ratio = np.exp(np.asarray(y_true_log) - np.asarray(y_pred_log))
    return ratio - np.log(ratio) - 1


def qlike(y_true_log, y_pred_log) -> float:
    return float(np.mean(qlike_losses(y_true_log, y_pred_log)))


def diebold_mariano(loss_a, loss_b, h: int = 1):
    """DM test on loss differential d = loss_a - loss_b.

    Uses a Newey-West variance with L = max(h - 1, floor(4 (n/100)^(2/9))) lags:
    at least h - 1 for the overlapping h-day targets, and at least the usual
    automatic bandwidth (Newey & West 1994), because daily loss differences are
    autocorrelated through volatility clustering even when h = 1 (with only
    h - 1 = 0 lags the variance would be too small and the test too often significant).
    Negative statistic -> model A has lower loss. Returns (stat, p-value).
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[~np.isnan(d)]
    n = len(d)
    dc = d - d.mean()
    var = np.mean(dc**2)
    lags = max(h - 1, int(4 * (n / 100) ** (2 / 9)))
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)          # Bartlett weights
        var += 2 * w * np.mean(dc[lag:] * dc[:-lag])
    stat = d.mean() / np.sqrt(var / n)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(p)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """MSE and QLIKE per model, asset and horizon from a predictions table."""
    g = preds.groupby(["model", "asset", "h"])
    return g.apply(lambda x: pd.Series({
        "n": len(x),
        "mse": mse(x.y_true, x.y_pred),
        "qlike": qlike(x.y_true, x.y_pred),
    }), include_groups=False).reset_index()