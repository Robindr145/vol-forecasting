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


# Estimators built on the whole high-low range: a real day is never (almost)
# zero for them, so a value far below normal is a broken bar. Rogers-Satchell
# and close-to-close are legitimately close to 0 on many days (a day that closes
# at its high; a day with almost no net return), so the relative check below
# would wrongly remove ~4% of their days; they only get the zero check.
RANGE_BASED = {"parkinson", "garman_klass", "yang_zhang"}


def _clean(var: pd.Series, bad: pd.Series | None = None, relative: bool = True) -> pd.Series:
    """Treat impossible variances as missing and carry yesterday's value forward.

    - variance ~0 (high == low, or a pure trend day for Rogers-Satchell): log-
      variance of about -28, a huge artificial outlier;
    - (relative=True, range-based estimators only) variance more than e^5 (~150x)
      below the asset's median of the past year: a stale or broken bar (e.g.
      thinly traded currency ETFs in 2006); a real market does not become 150
      times calmer from one day to the next;
    - `bad`: bars flagged by _fix_bars (impossible intraday range).
    Report the counts in the paper (build_all prints them).
    """
    typical = var.rolling(252, min_periods=20).median().shift(1)
    ok = var > 1e-10
    if relative:
        ok &= ~(var < typical * np.exp(-5))
    if bad is not None:
        ok &= ~bad.reindex(var.index, fill_value=False)
    return var.where(ok).ffill().clip(lower=EPS)


def _fix_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Make every bar consistent and flag impossible ones.

    - Adjusted prices (dividends, splits) are rounded, so the close sometimes
      lies a cent outside [low, high]: widen high/low to include open and close.
    - A range of high/low > 20 in one day (log > 3) is a bad print, e.g. one
      erroneous trade in Binance's minute data; returned as `bad` for _clean.
    """
    df = df.copy()
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)
    bad = np.log(df["high"] / df["low"]) > 3
    return df, bad


def _drop_flat_start(df: pd.DataFrame, window: int = 60, max_flat: float = 0.05) -> pd.DataFrame:
    """Drop the early years in which most daily bars are flat (high == low).

    Yahoo's early history of some indices only has a closing level (open = high =
    low = close), which carries no intraday range, so range estimators cannot be
    computed. Keep the data from the first day on which, over the last 60 days,
    at most 5% of the bars are flat. Flat bars after that are handled by _clean.
    """
    flat = (df["high"] <= df["low"]).astype(float).to_numpy()
    share = pd.Series(flat).rolling(window, min_periods=1).mean().to_numpy()
    ok = np.flatnonzero(share <= max_flat)
    if len(ok) == 0:
        return df.iloc[0:0]
    # the first 60-day window that is (almost) free of flat bars ends at ok[0];
    # keep the data from the start of that window
    return df.iloc[max(0, ok[0] - window + 1):]


def build_asset_table(df: pd.DataFrame, asset: str, asset_class: str,
                      target: str = "parkinson",
                      vix: pd.Series | None = None,
                      ivol: pd.Series | None = None) -> pd.DataFrame:
    df = df.sort_index().copy()
    df = df[(df["high"] > 0) & (df["low"] > 0)]
    df = _drop_flat_start(df)
    # the first days after a listing or IPO are not a normal market
    df = df.iloc[5:]
    df, bad = _fix_bars(df)
    var = _clean(ESTIMATORS[target](df), bad, relative=target in RANGE_BASED)
    ret = np.log(df["close"]).diff()

    out = pd.DataFrame(index=df.index)
    out["asset"] = asset
    out["asset_class"] = asset_class
    out["ret"] = ret
    out["var"] = var
    raw = ESTIMATORS[target](df)
    out.attrs["cleaned_days"] = int((raw != var).sum())   # reported by build_all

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
    # (indices often report no volume: then 0, which becomes NaN here)
    volume = df["volume"].where(df["volume"] > 0) if "volume" in df else pd.Series(np.nan, df.index)
    out["rel_volume"] = _log(volume / volume.rolling(20, min_periods=10).mean())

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
        out[f"est_{name}"] = np.nan if name == target else _log(_clean(fn(df), bad, relative=name in RANGE_BASED))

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
        name = config.asset_name(t)
        p = trad / f"{name}.parquet"
        if p.exists():
            tables.append(build_asset_table(pd.read_parquet(p), name, cls, target, vix,
                                            implied_vol_for(t, cls)))
    for s in config.CRYPTO_SYMBOLS:
        p = crypto / f"{s}.parquet"
        if p.exists():
            tables.append(build_asset_table(pd.read_parquet(p), s, "crypto", target))
    if not tables:
        raise FileNotFoundError("No raw data found. Run `python -m src.download` first.")
    cleaned = {t["asset"].iloc[0]: t.attrs.get("cleaned_days", 0) for t in tables if len(t)}
    flagged = {a: n for a, n in cleaned.items() if n}
    print(f"{target}: days with an impossible variance, replaced by the day before: "
          + (", ".join(f"{a} {n}" for a, n in sorted(flagged.items(), key=lambda x: -x[1])) or "none"))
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