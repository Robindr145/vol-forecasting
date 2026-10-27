"""Download all raw data once and store it locally as Parquet.

Usage:
    python -m src.download            # everything
    python -m src.download --only trad
    python -m src.download --only crypto

Traditional assets: daily OHLCV from Yahoo Finance (yfinance).
Crypto: monthly 1-minute kline ZIPs from data.binance.vision, aggregated
to one row per day immediately, so the 1-minute data never has to be kept
in memory or on disk in full.
"""
import argparse
import io
import zipfile
from datetime import date

import pandas as pd
import requests

from . import config
from .targets import realized_variance

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


# ---------------------------------------------------------------- traditional
def download_traditional() -> None:
    import yfinance as yf

    out = config.DATA_RAW / "traditional"
    out.mkdir(parents=True, exist_ok=True)
    tickers = list(config.EQUITY_TICKERS) + [config.VIX_TICKER]
    for t in tickers:
        df = yf.download(
            t, start=config.TRAD_START, end=config.TRAD_END,
            interval="1d", auto_adjust=True, progress=False,
            multi_level_index=False,
        )
        if df.empty:
            raise RuntimeError(f"No data returned for {t}")
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        name = t.replace("^", "")
        df.to_parquet(out / f"{name}.parquet")
        print(f"{t}: {len(df)} days ({df.index[0].date()} to {df.index[-1].date()})")
    (out / "DOWNLOADED_ON.txt").write_text(str(date.today()))


# --------------------------------------------------------------------- crypto
def _months(start: str, end: str):
    return pd.period_range(start, end, freq="M")


def _read_kline_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None, names=KLINE_COLS)
    # Some files contain a header row
    if not str(df.iloc[0, 0]).isdigit():
        df = df.iloc[1:]
    df = df.astype({c: float for c in KLINE_COLS[1:6] + KLINE_COLS[7:11]})
    ts = df["open_time"].astype("int64")
    # Binance switched spot timestamps from ms to µs in 2025
    unit = "us" if ts.iloc[0] > 1e14 else "ms"
    df.index = pd.to_datetime(ts, unit=unit)
    return df


def _daily_from_minutes(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby(m.index.floor("D"))
    daily = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "quote_volume": g["quote_volume"].sum(),   # volume in USDT (dollar volume)
        "n_trades": g["n_trades"].sum(),
        "taker_buy_base": g["taker_buy_base"].sum(),
        "n_minutes": g["close"].size(),
    })
    daily["rv_5min"] = realized_variance(m["close"])
    return daily


def download_crypto() -> None:
    out = config.DATA_RAW / "crypto"
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for sym in config.CRYPTO_SYMBOLS:
        parts = []
        for p in _months(config.CRYPTO_START, config.CRYPTO_END):
            url = f"{config.BINANCE_BASE}/{sym}/1m/{sym}-1m-{p.year}-{p.month:02d}.zip"
            r = session.get(url, timeout=60)
            if r.status_code == 404:
                print(f"  {sym} {p}: not available, skipped")
                continue
            r.raise_for_status()
            parts.append(_daily_from_minutes(_read_kline_zip(r.content)))
        daily = pd.concat(parts).sort_index()
        daily = daily[~daily.index.duplicated(keep="first")]
        daily.index.name = "date"
        daily.to_parquet(out / f"{sym}.parquet")
        print(f"{sym}: {len(daily)} days ({daily.index[0].date()} to {daily.index[-1].date()})")
    (out / "DOWNLOADED_ON.txt").write_text(str(date.today()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["trad", "crypto"])
    args = ap.parse_args()
    if args.only in (None, "trad"):
        download_traditional()
    if args.only in (None, "crypto"):
        download_crypto()
