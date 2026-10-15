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
    "volume": ["rel_volume"],
    "overnight": ["overnight"],          # traditional only
    "orderflow": ["rel_trades", "taker_buy_share"],  # crypto only
    "vix": ["log_vix"],                  # traditional only
    "calendar": ["dow"],
}


def _log(x):
    return np.log(x + EPS)


def build_asset_table(df: pd.DataFrame, asset: str, asset_class: str,
                      target: str = "parkinson",
                      vix: pd.Series | None = None) -> pd.DataFrame:
    df = df.sort_index().copy()
    df = df[(df["high"] > 0) & (df["low"] > 0)]
    var = ESTIMATORS[target](df)
    # Days with high == low (data errors, exchange outages) give variance 0,
    # i.e. log-variance of about -28: a huge artificial outlier. Treat them as
    # missing and carry yesterday's value forward. Report the count in the paper.
    var = var.where(var > 1e-10).ffill().clip(lower=EPS)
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

    # Asymmetry / leverage effect
    out["neg_ret"] = ret.clip(upper=0)
    out["har_d_down"] = out["har_d"] * (ret < 0)  # yesterday's log-vol, only on down days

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

    out["dow"] = df.index.dayofweek

    # Targets: log of the mean daily variance over the next h days
    for h in config.HORIZONS:
        fwd = var[::-1].rolling(h).mean()[::-1].shift(-1)
        out[f"y_{h}"] = _log(fwd)

    return out


def build_all(target: str = "parkinson") -> pd.DataFrame:
    trad = config.DATA_RAW / "traditional"
    crypto = config.DATA_RAW / "crypto"
    vix_path = trad / f"{config.VIX_TICKER.replace('^', '')}.parquet"
    vix = pd.read_parquet(vix_path)["close"] if vix_path.exists() else None

    tables = []
    for t, cls in config.EQUITY_TICKERS.items():
        p = trad / f"{t}.parquet"
        if p.exists():
            tables.append(build_asset_table(pd.read_parquet(p), t, cls, target, vix))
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