"""Central configuration: assets, periods, horizons and paths.

Change things here, not in the individual scripts, so every experiment
uses the same settings.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# Traditional assets (daily OHLCV via yfinance), with their asset class.
# A leading '^' marks an index on Yahoo; files and tables drop it (^N225 -> N225).
# Several assets per class, so a conclusion about a class never rests on one
# ETF. Each series starts at the ETF's launch (yfinance returns what exists).
TRAD_TICKERS = {
    # equity: broad US indices, international, and the nine original sector SPDRs
    "SPY": "equity",  # S&P 500 (1993)
    "QQQ": "equity",  # Nasdaq-100 (1999)
    "IWM": "equity",  # Russell 2000, small caps (2000)
    "DIA": "equity",  # Dow Jones (1998)
    "EFA": "equity",  # developed markets ex-US (2001)
    "EEM": "equity",  # emerging markets (2003)
    "XLB": "equity", "XLE": "equity", "XLF": "equity",  # sectors (all 1998)
    "XLI": "equity", "XLK": "equity", "XLP": "equity",
    "XLU": "equity", "XLV": "equity", "XLY": "equity",
    # bond: Treasuries along the curve, inflation-linked, corporate, high yield
    "TLT": "bond",   # 20+ year Treasuries (2002)
    "IEF": "bond",   # 7-10 year Treasuries (2002)
    "SHY": "bond",   # 1-3 year Treasuries (2002)
    "TIP": "bond",   # inflation-linked (2003)
    "AGG": "bond",   # aggregate US bond market (2003)
    "LQD": "bond",   # investment-grade corporate (2002)
    "HYG": "bond",   # high-yield corporate (2007)
    # commodity
    "GLD": "commodity",  # gold (2004)
    "SLV": "commodity",  # silver (2006)
    "USO": "commodity",  # crude oil (2006)
    "UNG": "commodity",  # natural gas (2007)
    "DBC": "commodity",  # broad commodity basket (2006)
    "DBA": "commodity",  # agriculture (2007)
    # fx: currencies against the US dollar
    "FXE": "fx",  # euro (2005)
    "FXY": "fx",  # yen (2007)
    "FXB": "fx",  # pound (2006)
    "FXA": "fx",  # Australian dollar (2006)
    "UUP": "fx",  # dollar index (2007)
    # stock: the 30 Dow Jones stocks (composition of 2025), the universe of
    # Christensen, Siggaard & Veliyev (2023). A single stock has, besides the
    # market, a large volatility of its own (earnings, news): new information
    # that more index ETFs would not add. Survivorship: today's members.
    "AAPL": "stock", "AMGN": "stock", "AMZN": "stock", "AXP": "stock",
    "BA": "stock", "CAT": "stock", "CRM": "stock", "CSCO": "stock",
    "CVX": "stock", "DIS": "stock", "GS": "stock", "HD": "stock",
    "HON": "stock", "IBM": "stock", "JNJ": "stock", "JPM": "stock",
    "KO": "stock", "MCD": "stock", "MMM": "stock", "MRK": "stock",
    "MSFT": "stock", "NKE": "stock", "NVDA": "stock", "PG": "stock",
    "SHW": "stock", "TRV": "stock", "UNH": "stock", "V": "stock",
    "VZ": "stock", "WMT": "stock",
    # intl: stock indices on their own exchange (local opening hours, local
    # crises), not US-listed country ETFs that trade while those markets are
    # closed. Indices have no (or no meaningful) volume: those features stay empty.
    "^N225": "intl",      # Japan, Nikkei 225
    "^HSI": "intl",       # Hong Kong, Hang Seng
    "^KS11": "intl",      # South Korea, KOSPI
    "^AXJO": "intl",      # Australia, ASX 200
    "^BSESN": "intl",     # India, Sensex
    "^GDAXI": "intl",     # Germany, DAX
    "^FCHI": "intl",      # France, CAC 40
    "^FTSE": "intl",      # United Kingdom, FTSE 100
    "^STOXX50E": "intl",  # euro area, Euro Stoxx 50
    "^BVSP": "intl",      # Brazil, Bovespa
}
VIX_TICKER = "^VIX"  # market-wide fear gauge, a feature for every traditional asset

# Implied volatility: the market's own forecast of the asset's volatility over
# the next 30 days, from option prices (feature `log_ivol`). An asset's own index
# where one exists, otherwise its class's index; assets without either get none.
# Indices that yfinance does not return are skipped by the download.
# (Not on Yahoo, so left out: RVX, VXEEM, VXEFA, VXXLE, VXSLV, EVZ.)
IMPLIED_VOL = {
    "SPY": "^VIX", "QQQ": "^VXN", "DIA": "^VXD",
    "GLD": "^GVZ", "USO": "^OVX",
}
CLASS_IMPLIED_VOL = {
    "equity": "^VIX",
    "bond": "^MOVE",  # Treasury option volatility (ICE BofAML MOVE)
}
TRAD_START = "1993-01-01"  # SPY's launch; the other ETFs start later
TRAD_END = "2026-01-01"

# Crypto (1-minute klines via Binance Vision, aggregated to daily). Binance's
# public archive starts in August 2017, so earlier history does not exist at
# this granularity. Coins listed later simply start later; months that do not
# exist are skipped by the download.
CRYPTO_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "LTCUSDT", "ADAUSDT",
    "ETCUSDT", "XLMUSDT", "TRXUSDT", "NEOUSDT", "LINKUSDT", "DOGEUSDT",
]
CRYPTO_START = "2017-08"  # first month (YYYY-MM)
CRYPTO_END = "2025-12"    # last month (YYYY-MM)
BINANCE_BASE = "https://data.binance.vision/data/spot/monthly/klines"

# Leading markets for the spillover features (features.build_all)
US_MARKET = "SPY"
CRYPTO_MARKET = "BTCUSDT"

ASSET_CLASS = {**{t.replace("^", ""): c for t, c in TRAD_TICKERS.items()},
               **{s: "crypto" for s in CRYPTO_SYMBOLS}}
CLASSES = ["equity", "stock", "intl", "bond", "commodity", "fx", "crypto"]


def asset_name(ticker: str) -> str:
    """Name of an asset in files and tables: the ticker without '^' (^N225 -> N225)."""
    return ticker.replace("^", "")

# Forecast horizons in trading days (day, week, month; Corsi 2009)
HORIZONS = [1, 5, 22]

# Walk-forward: first test year per asset class (training = everything before).
# 2008 puts the financial crisis in the test period. An asset is only tested in
# a year once it has at least 500 training days (walkforward.py), so ETFs that
# launched later simply join later.
FIRST_TEST_YEAR = {"traditional": 2008, "crypto": 2021}
LAST_TEST_YEAR = 2025

# Hyperparameter tuning, inside every training window (never the test year):
# the last CV_SPLITS blocks of VAL_BLOCK x the window's days are validation
# blocks, each scored with a model fitted on everything before it (minus an
# h-day gap). The setting with the lowest mean QLIKE over the blocks wins.
CV_SPLITS = 4
VAL_BLOCK = 0.1

# Neural networks (src/nn.py), trained on all assets together. Hyperparameters
# are searched by Optuna, not set here; these are the search's budget and the
# training-loop mechanics.
NN_TRIALS = 30            # Optuna trials per hyperparameter search
NN_RETUNE_EVERY = 3       # years between searches (weights are refitted every year)
NN_SEEDS = 5              # networks averaged per forecast (more = less noise, slower)
NN_VAL_FRAC = 0.1         # last share of the training dates: validation / early stopping
NN_STEPS_PER_EPOCH = 50   # mini-batches per epoch (an "epoch" is a fixed amount of training);
                          # small, so early stopping can stop at a fine grid of training lengths
NN_MAX_EPOCHS = 400       # upper bound (400 x 50 = 20,000 mini-batches); early stopping decides
NN_PATIENCE = 20          # epochs (= 1,000 mini-batches) without improvement before stopping

SEED = 42