"""Sanity checks on raw data and the feature table, plus first exploratory figures.

Usage:
    python -m src.check_data

Prints a quality report and writes figures to results/figures/.
"""
import numpy as np
import pandas as pd

from . import config

FIG = config.RESULTS / "figures"


def check_raw():
    print("=== Raw data ===")
    rows = []
    for folder in ["traditional", "crypto"]:
        for p in sorted((config.DATA_RAW / folder).glob("*.parquet")):
            df = pd.read_parquet(p)
            idx = df.index
            gaps = idx.to_series().diff().dt.days
            row = {
                "asset": p.stem,
                "days": len(df),
                "start": idx.min().date(),
                "end": idx.max().date(),
                "nan_rows": int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum()),
                "high==low": int((df["high"] <= df["low"]).sum()),
                "high<close/open": int(((df["high"] < df[["open", "close"]].max(axis=1)) |
                                        (df["low"] > df[["open", "close"]].min(axis=1))).sum()),
                "max_gap_days": int(gaps.max()) if len(gaps) > 1 else 0,
                "max_abs_ret": round(float(np.log(df["close"]).diff().abs().max()), 3),
            }
            if "n_minutes" in df:
                row["days<1400min"] = int((df["n_minutes"] < 1400).sum())
            rows.append(row)
    rep = pd.DataFrame(rows).set_index("asset")
    print(rep.to_string())
    print("\nWhat to look for:")
    print(" - high==low or high<close/open > 0: bad bars (handled in features.py, but report them)")
    print(" - max_gap_days > 4 for ETFs, > 1 for crypto: missing data (exchange outages)")
    print(" - days<1400min for crypto: incomplete days -> realized variance is biased there")
    print(" - max_abs_ret > 0.3: check that date by hand (split? crash? error?)")
    return rep


def check_features(target="parkinson"):
    print(f"\n=== Feature table ({target}) ===")
    tab = pd.read_parquet(config.DATA_PROCESSED / f"features_{target}.parquet")
    print(tab.groupby("asset")[["har_d", "y_1", "y_22"]].describe().round(2)
          .loc[:, (slice(None), ["count", "mean", "min", "max"])].to_string())
    extreme = tab[tab["har_d"] < tab.groupby("asset")["har_d"].transform("mean") - 6]
    print(f"\nRows with log-variance > 6 below the asset mean: {len(extreme)}")
    if len(extreme):
        print(extreme[["asset", "har_d"]].head(10).to_string())
    return tab


def figures(tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    assets = list(tab["asset"].unique())

    # 1. Annualized volatility over time (volatility clustering is visible)
    fig, axes = plt.subplots(len(assets), 1, figsize=(10, 1.6 * len(assets)), sharex=True)
    for ax, a in zip(axes, assets):
        d = tab[tab.asset == a]
        vol = np.sqrt(d["var"].rolling(5).mean() * 252) * 100
        ax.plot(d.index, vol, lw=0.6)
        ax.set_ylabel(a, rotation=0, ha="right", va="center", fontsize=9)
    axes[0].set_title("Annualized volatility (5-day mean of Parkinson variance, %)")
    fig.tight_layout()
    fig.savefig(FIG / "vol_over_time.png", dpi=150)
    plt.close(fig)

    # 2. Fat tails: standardized daily returns vs normal
    from scipy import stats
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in ["SPY", "BTCUSDT"]:
        if a in assets:
            r = tab[tab.asset == a]["ret"].dropna()
            z = (r - r.mean()) / r.std()
            ax.hist(z, bins=150, density=True, histtype="step", label=f"{a} (kurtosis {stats.kurtosis(z):.1f})")
    x = np.linspace(-6, 6, 300)
    ax.plot(x, stats.norm.pdf(x), "k--", lw=1, label="Normal")
    ax.set_yscale("log"); ax.set_xlim(-8, 8); ax.set_ylim(1e-4, 1)
    ax.set_xlabel("Standardized daily return"); ax.set_ylabel("Density (log scale)")
    ax.set_title("Fat tails: extreme returns are far more common than under a normal distribution")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "fat_tails.png", dpi=150); plt.close(fig)

    # 3. Volatility clustering: autocorrelation of returns vs absolute returns
    fig, ax = plt.subplots(figsize=(7, 4))
    lags = range(1, 101)
    for a, ls in [("SPY", "-"), ("BTCUSDT", "--")]:
        if a in assets:
            r = tab[tab.asset == a]["ret"].dropna()
            ax.plot(lags, [r.autocorr(l) for l in lags], ls, lw=1, label=f"{a} returns")
            ax.plot(lags, [r.abs().autocorr(l) for l in lags], ls, lw=2, label=f"{a} |returns|")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Lag (days)"); ax.set_ylabel("Autocorrelation")
    ax.set_title("Returns are unpredictable, their size is not")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "autocorrelation.png", dpi=150); plt.close(fig)

    print(f"\nFigures written to {FIG}")


if __name__ == "__main__":
    check_raw()
    tab = check_features()
    figures(tab)