"""Download all raw data once and store it locally as Parquet.

Usage:
    python -m src.download            # everything
    python -m src.download --only trad
    python -m src.download --only crypto
    python -m src.download --force    # download again, also what is already on disk

Traditional files already on disk are skipped; for crypto only the months
that are not on disk yet are downloaded (crypto takes long). --force redoes all.
A ticker that returns no data is reported and skipped, not fatal.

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
def trad_tickers() -> list[str]:
    """ETFs, then the VIX and every implied-volatility index in config."""
    indices = {config.VIX_TICKER, *config.IMPLIED_VOL.values(), *config.CLASS_IMPLIED_VOL.values()}
    return list(config.TRAD_TICKERS) + sorted(indices)


def download_traditional(force: bool = False) -> None:
    import time
    import yfinance as yf

    out = config.DATA_RAW / "traditional"
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for t in trad_tickers():
        path = out / f"{t.replace('^', '')}.parquet"
        if path.exists() and not force:
            print(f"{t}: already downloaded, skipped")
            continue
        df = yf.download(
            t, start=config.TRAD_START, end=config.TRAD_END,
            interval="1d", auto_adjust=True, progress=False,
            multi_level_index=False,
        )
        if df.empty:
            print(f"{t}: NO DATA returned, skipped")
            missing.append(t)
            continue
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        df.to_parquet(path)
        print(f"{t}: {len(df)} days ({df.index[0].date()} to {df.index[-1].date()})")
        time.sleep(1)  # be gentle with Yahoo's rate limit
    note = f"{date.today()}\nno data: {', '.join(missing) or 'none'}\n"
    (out / "DOWNLOADED_ON.txt").write_text(note)
    if missing:
        print(f"\nNo data for: {', '.join(missing)}. Features that need them stay empty.")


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


def download_crypto(force: bool = False) -> None:
    """Download the months that are not on disk yet (all months with --force).

    So extending CRYPTO_START or CRYPTO_END, or adding a coin, only downloads
    what is new.
    """
    out = config.DATA_RAW / "crypto"
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for sym in config.CRYPTO_SYMBOLS:
        path = out / f"{sym}.parquet"
        old = pd.read_parquet(path) if path.exists() and not force else None
        have = set(old.index.to_period("M")) if old is not None else set()
        parts = [old] if old is not None else []
        new_days = 0
        for p in _months(config.CRYPTO_START, config.CRYPTO_END):
            if p in have:
                continue
            url = f"{config.BINANCE_BASE}/{sym}/1m/{sym}-1m-{p.year}-{p.month:02d}.zip"
            r = session.get(url, timeout=60)
            if r.status_code == 404:   # not listed yet in that month (or delisted)
                continue
            r.raise_for_status()
            month = _daily_from_minutes(_read_kline_zip(r.content))
            parts.append(month)
            new_days += len(month)
        if not parts:
            print(f"{sym}: NO DATA on Binance, skipped")
            continue
        daily = pd.concat(parts).sort_index()
        daily = daily[~daily.index.duplicated(keep="first")]
        daily.index.name = "date"
        daily.to_parquet(path)
        print(f"{sym}: {len(daily)} days ({daily.index[0].date()} to {daily.index[-1].date()}), "
              f"{new_days} new")
    (out / "DOWNLOADED_ON.txt").write_text(str(date.today()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["trad", "crypto"])
    ap.add_argument("--force", action="store_true", help="download again, also files already on disk")
    args = ap.parse_args()
    if args.only in (None, "trad"):
        download_traditional(args.force)
    if args.only in (None, "crypto"):
        download_crypto(args.force)