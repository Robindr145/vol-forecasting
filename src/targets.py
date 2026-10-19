"""Daily volatility estimators (all return a daily *variance*, sigma^2).

They all estimate the same unknown quantity (how much the price moved that
day), but use different parts of the OHLC bar and so carry different amounts
of noise. Efficiency = how many days of close-to-close data one day of this
estimator is worth (driftless random walk, no jumps; values from the papers).

| estimator        | uses               | efficiency | handles drift | handles overnight gap |
|------------------|--------------------|------------|---------------|-----------------------|
| close_to_close   | C                  | 1          | -             | yes                   |
| parkinson        | H, L               | ~5.2       | no            | no                    |
| garman_klass     | O, H, L, C         | ~7.4       | no            | no                    |
| rogers_satchell  | O, H, L, C         | ~6         | yes           | no                    |
| yang_zhang       | O, H, L, C, C(t-1) | ~8         | yes           | yes                   |

Plus realized variance from intraday returns (crypto only).
"""
import numpy as np
import pandas as pd


def close_to_close(df: pd.DataFrame) -> pd.Series:
    """sigma^2 = r^2 with r = ln(C_t / C_{t-1}). Noisy baseline."""
    return np.log(df["close"] / df["close"].shift(1)) ** 2


def parkinson(df: pd.DataFrame) -> pd.Series:
    """Parkinson (1980): sigma^2 = (ln H - ln L)^2 / (4 ln 2)"""
    hl = np.log(df["high"] / df["low"])
    return (hl**2) / (4 * np.log(2))


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """Garman & Klass (1980): sigma^2 = 0.5 (ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2"""
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def rogers_satchell(df: pd.DataFrame) -> pd.Series:
    """Rogers & Satchell (1991): unbiased even if the price trends during the day.

    sigma^2 = ln(H/C) ln(H/O) + ln(L/C) ln(L/O)
    Weakness: equals 0 on a pure trend day (open = low, close = high).
    """
    h, l = np.log(df["high"]), np.log(df["low"])
    o, c = np.log(df["open"]), np.log(df["close"])
    return (h - c) * (h - o) + (l - c) * (l - o)


def overnight_sq(df: pd.DataFrame) -> pd.Series:
    """Squared return from yesterday's close to today's open."""
    return np.log(df["open"] / df["close"].shift(1)) ** 2


def yang_zhang(df: pd.DataFrame, n: int = 22) -> pd.Series:
    """Yang & Zhang (2000), daily form: overnight + k * open-to-close + (1-k) * RS.

    The original is defined over a window of n days with sample variances.
    Because our targets are averages over 1-22 days, we use the daily
    building blocks (squared returns, mean ~ 0) with the paper's optimal
    weight k for n = 22. Averaging these daily values over a window gives
    (approximately) the windowed Yang-Zhang estimator.
    """
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    oc = np.log(df["close"] / df["open"]) ** 2
    return overnight_sq(df).fillna(0) + k * oc + (1 - k) * rogers_satchell(df)


def realized_variance(close_intraday: pd.Series, freq: str = "5min") -> pd.Series:
    """Sum of squared `freq` log returns per calendar day (UTC).

    `close_intraday` is a Series of 1-minute close prices with a DatetimeIndex.
    5-minute sampling limits microstructure noise.
    """
    px = close_intraday.resample(freq).last().dropna()
    r = np.log(px).diff().dropna()
    return (r**2).groupby(r.index.floor("D")).sum()


ESTIMATORS = {
    "parkinson": parkinson,
    "garman_klass": garman_klass,
    "rogers_satchell": rogers_satchell,
    "yang_zhang": yang_zhang,
    "close_to_close": close_to_close,
}