"""Central configuration: assets, periods, horizons and paths.

Change things here, not in the individual scripts, so every experiment
uses the same settings.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# Traditional assets (daily OHLCV via yfinance)
EQUITY_TICKERS = {
    "SPY": "equity",
    "QQQ": "equity",
    "IWM": "equity",
    "TLT": "bond",
    "GLD": "gold",
}
VIX_TICKER = "^VIX"  # used only as a feature
TRAD_START = "2005-01-01"
TRAD_END = "2026-01-01"

# Crypto (1-minute klines via Binance Vision, aggregated to daily)
CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT"]
CRYPTO_START = "2018-01"  # first month (YYYY-MM)
CRYPTO_END = "2025-12"    # last month (YYYY-MM)
BINANCE_BASE = "https://data.binance.vision/data/spot/monthly/klines"

# Forecast horizons in trading days (day, week, month; Corsi 2009)
HORIZONS = [1, 5, 22]

# Walk-forward: first test year per asset class (training = everything before)
FIRST_TEST_YEAR = {"traditional": 2013, "crypto": 2021}
LAST_TEST_YEAR = 2025

# Hyperparameter tuning, inside every training window (never the test year):
# the last CV_SPLITS blocks of VAL_BLOCK x the window's days are validation
# blocks, each scored with a model fitted on everything before it (minus an
# h-day gap). The setting with the lowest mean QLIKE over the blocks wins.
CV_SPLITS = 4
VAL_BLOCK = 0.1

SEED = 42