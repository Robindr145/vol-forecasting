"""Daily volatility estimators (all return a daily *variance*).

- Parkinson (1980): uses high and low.
- Garman-Klass (1980): uses open, high, low and close.
- Realized variance: sum of squared intraday returns (crypto only).
"""
import numpy as np
import pandas as pd


def parkinson(df: pd.DataFrame) -> pd.Series:
    """sigma^2 = (ln H - ln L)^2 / (4 ln 2)"""
    hl = np.log(df["high"] / df["low"])
    return (hl**2) / (4 * np.log(2))


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """sigma^2 = 0.5 (ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2"""
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def overnight_sq(df: pd.DataFrame) -> pd.Series:
    """Squared return from yesterday's close to today's open."""
    return np.log(df["open"] / df["close"].shift(1)) ** 2


def realized_variance(close_intraday: pd.Series, freq: str = "5min") -> pd.Series:
    """Sum of squared `freq` log returns per calendar day (UTC).

    `close_intraday` is a Series of 1-minute close prices with a DatetimeIndex.
    5-minute sampling limits microstructure noise.
    """
    px = close_intraday.resample(freq).last().dropna()
    r = np.log(px).diff().dropna()
    return (r**2).groupby(r.index.floor("D")).sum()


ESTIMATORS = {"parkinson": parkinson, "garman_klass": garman_klass}
