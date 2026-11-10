"""Build the modelling table: one row per (asset, day).

Every feature at day t only uses information available at the close of t.
Targets at day t are about days t+1 ... t+h.

Usage:
    python -m src.features
"""
import numpy as np
import pandas as pd

from . import config
from .targets import ESTIMATORS, overnight_sq

EPS = 1e-12

# Feature groups, so ablation experiments can switch them on one by one
FEATURE_GROUPS = {
    "har": ["har_d", "har_w", "har_m"],
    "asym": ["neg_ret", "har_d_down"],
    "volume": ["rel_volume", "rel_dollar_volume"],
    "overnight": ["overnight"],          # traditional only
    "orderflow": ["rel_trades", "taker_buy_share"],  # crypto only
    "vix": ["log_vix"],                  # traditional only
    "ivol": ["log_ivol"],                # implied volatility of the asset or its class
    "calendar": ["dow"],
    # memory beyond HAR's month: how far this month's volatility is above or
    # below its quarter/year average and its exponentially weighted past
    # (traditional only, see build_asset_table)
    "longmem": ["gap_q", "gap_y", "gap_ewm63", "gap_ewm250"],
    # today's variance measured by the OTHER estimators (each sees a different
    # part of the bar); the one used as target is skipped to avoid duplicates
    "estimators": [f"est_{name}" for name in ESTIMATORS],
}


def _log(x):
    return np.log(x + EPS)


def _clean(var: pd.Series) -> pd.Series:
    """Days with variance ~0 (high == low, or a pure trend day for Rogers-Satchell)
    give log-variance of about -28: a huge artificial outlier. Treat them as
    missing and carry yesterday's value forward. Report the count in the paper."""
    return var.where(var > 1e-10).ffill().clip(lower=EPS)


def build_asset_table(df: pd.DataFrame, asset: str, asset_class: str,
                      target: str = "parkinson",
                      vix: pd.Series | None = None,
                      ivol: pd.Series | None = None) -> pd.DataFrame:
    df = df.sort_index().copy()
    df = df[(df["high"] > 0) & (df["low"] > 0)]
    var = _clean(ESTIMATORS[target](df))
    ret = np.log(df["close"]).diff()

    out = pd.DataFrame(index=df.index)
    out["asset"] = asset
    out["asset_class"] = asset_class
    out["ret"] = ret
    out["var"] = var

    # HAR components (Corsi 2009), in logs
    out["har_d"] = _log(var)
    out["har_w"] = _log(var.rolling(5).mean())
    out["har_m"] = _log(var.rolling(22).mean())

    # Longer memory (not part of HAR; only the ML models get these). Volatility
    # moves back to a long-run level, and HAR's longest window is a month.
    # The features are GAPS: this month's log-variance minus a long-run one
    # (positive = more volatile than usual). A gap means the same in every period,
    # so the models can use it to learn mean reversion.
    # min_periods=22: available after a month instead of a year of history.
    long_run = {
        "q": var.rolling(66, min_periods=22).mean(),           # quarter
        "y": var.rolling(252, min_periods=22).mean(),          # year
        # exponentially weighted mean of ALL past days; weight halves every hl days
        "ewm63": var.ewm(halflife=63, min_periods=22).mean(),
        "ewm250": var.ewm(halflife=250, min_periods=22).mean(),
    }
    for name, level in long_run.items():
        out[f"gap_{name}"] = out["har_m"] - _log(level)
    # Not for crypto: with only a few years of history per training window
    # (first test year 2021, Binance data from 2017) the long-run level means
    # little, and the ablation showed these features made crypto forecasts
    # clearly worse (h = 22: 7-23% higher QLIKE), while they helped equities.
    # All-NaN columns are dropped by the models (models._Sklearn.fit).
    if asset_class == "crypto":
        out[list(FEATURE_GROUPS["longmem"])] = np.nan

    # Asymmetry / leverage effect
    out["neg_ret"] = ret.clip(upper=0)
    out["har_d_down"] = out["har_d"] * (ret < 0)  # today's log-vol, 0 on days the price rose

    # Activity
    out["rel_volume"] = _log(df["volume"] / df["volume"].rolling(20).mean())

    if asset_class == "crypto":
        out["rel_trades"] = _log(df["n_trades"] / df["n_trades"].rolling(20).mean())
        out["taker_buy_share"] = df["taker_buy_base"] / (df["volume"] + EPS)
        out["rv_5min"] = df["rv_5min"]
        out["overnight"] = np.nan
        out["log_vix"] = np.nan
    else:
        out["overnight"] = _log(overnight_sq(df))
        out["rel_trades"] = np.nan
        out["taker_buy_share"] = np.nan
        out["log_vix"] = np.log(vix.reindex(df.index).ffill()) if vix is not None else np.nan
    # Implied volatility (traditional only; None for crypto). ffill at most a
    # week, so a discontinued index does not carry a stale value for years.
    out["log_ivol"] = (np.log(ivol.reindex(df.index).ffill(limit=5))
                       if ivol is not None else np.nan)

    out["dow"] = df.index.day_of_week

    # Other volatility estimators of today, as extra features
    for name, fn in ESTIMATORS.items():
        out[f"est_{name}"] = np.nan if name == target else _log(_clean(fn(df)))

    # Targets: log of the mean daily variance over the NEXT h days (t+1 ... t+h).
    # rolling(h).mean() at row t = mean of rows t-h+1 ... t (the past h days);
    # shift(-h) pulls the value from row t+h up to row t, so row t gets the
    # mean of t+1 ... t+h. This is the ONLY place where we look into the future,
    # on purpose: it is what the model must learn to predict.
    for h in config.HORIZONS:
        fwd = var.rolling(h).mean().shift(-h)
        out[f"y_{h}"] = _log(fwd)

    return out


def _index(name: str | None) -> pd.Series | None:
    """Close of a downloaded index such as ^VIX, or None if it is not on disk."""
    if name is None:
        return None
    p = config.DATA_RAW / "traditional" / f"{name.replace('^', '')}.parquet"
    return pd.read_parquet(p)["close"] if p.exists() else None


def implied_vol_for(asset: str, asset_class: str) -> pd.Series | None:
    """The asset's own implied-volatility index, else its class's, else None."""
    own = _index(config.IMPLIED_VOL.get(asset))
    return own if own is not None else _index(config.CLASS_IMPLIED_VOL.get(asset_class))


def build_all(target: str = "parkinson") -> pd.DataFrame:
    trad = config.DATA_RAW / "traditional"
    crypto = config.DATA_RAW / "crypto"
    vix = _index(config.VIX_TICKER)

    tables = []
    for t, cls in config.TRAD_TICKERS.items():
        p = trad / f"{t}.parquet"
        if p.exists():
            tables.append(build_asset_table(pd.read_parquet(p), t, cls, target, vix,
                                            implied_vol_for(t, cls)))
    for s in config.CRYPTO_SYMBOLS:
        p = crypto / f"{s}.parquet"
        if p.exists():
            tables.append(build_asset_table(pd.read_parquet(p), s, "crypto", target))
    if not tables:
        raise FileNotFoundError("No raw data found. Run `python -m src.download` first.")
    full = pd.concat(tables)
    full.index.name = "date"
    return full


if __name__ == "__main__":
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for tgt in ESTIMATORS:
        tab = build_all(tgt)
        path = config.DATA_PROCESSED / f"features_{tgt}.parquet"
        tab.to_parquet(path)
        print(f"{tgt}: {len(tab)} rows, {tab['asset'].nunique()} assets -> {path.name}")