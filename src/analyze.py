"""Compare every model with HAR, per asset, per asset class and per horizon.

Usage:
    python -m src.analyze                          # every target with a predictions file
    python -m src.analyze --target parkinson yang_zhang

Reads  results/predictions_<target>.parquet       (written by run_experiment.py)
Writes results/analysis_<target>.csv              (per asset: QLIKE, ratio to HAR, DM test)
       results/analysis_class_<target>.csv        (the same per asset class)
       results/figures/qlike_vs_har_<target>.png  (heatmap, one panel per horizon)
"""
import argparse

import numpy as np
import pandas as pd

from . import config
from .metrics import diebold_mariano, qlike_losses

BENCHMARK = "har"
MODEL_ORDER = ["naive", "garch", "lasso", "ridge", "rf", "lgbm"]
ASSET_ORDER = list(config.EQUITY_TICKERS) + config.CRYPTO_SYMBOLS
ASSET_CLASS = {**config.EQUITY_TICKERS, **{s: "crypto" for s in config.CRYPTO_SYMBOLS}}
CLASS_ORDER = ["equity", "bond", "gold", "crypto"]


def _stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def _vs_benchmark(losses: pd.DataFrame, h: int, benchmark: str) -> list[dict]:
    """losses: one column per model, one row per test day. Returns one dict per model."""
    rows = []
    for model in losses.columns:
        if model == benchmark:
            base = losses[benchmark].dropna()
            rows.append({"model": model, "n": len(base), "qlike": base.mean(), "ratio": 1.0,
                         "dm_stat": np.nan, "dm_p": np.nan})
            continue
        # only the days on which both have a forecast, so the comparison is fair
        both = losses[[model, benchmark]].dropna()
        stat, p = diebold_mariano(both[model], both[benchmark], h)
        rows.append({"model": model, "n": len(both), "qlike": both[model].mean(),
                     "ratio": both[model].mean() / both[benchmark].mean(),
                     "dm_stat": stat, "dm_p": p})
    return rows


def _with_stars(out: pd.DataFrame) -> pd.DataFrame:
    out["signif"] = out["dm_p"].map(lambda p: _stars(p) if pd.notna(p) else "")
    return out


def compare(preds: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """One row per (asset, h, model): QLIKE, QLIKE / HAR QLIKE, DM statistic and p-value.

    The DM test compares the daily QLIKE losses of the model and HAR on the same
    test days. A negative statistic means the model has the lower loss.
    """
    preds = preds.assign(loss=qlike_losses(preds["y_true"], preds["y_pred"]))
    rows = []
    for (asset, h), g in preds.groupby(["asset", "h"]):
        losses = g.pivot_table(index=g.index, columns="model", values="loss")
        if benchmark in losses:
            rows += [{"asset": asset, "h": h, **r} for r in _vs_benchmark(losses, h, benchmark)]
    return _with_stars(pd.DataFrame(rows))


def compare_classes(preds: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """The same comparison per asset class (equity, bond, gold, crypto).

    For every test day the losses are averaged over the assets of the class, and
    the DM test runs on that daily average. Testing the class as a whole has more
    power than looking at one asset, and the assets are not treated as independent.
    """
    preds = preds.assign(loss=qlike_losses(preds["y_true"], preds["y_pred"]),
                         asset_class=preds["asset"].map(ASSET_CLASS))
    rows = []
    for (cls, h), g in preds.groupby(["asset_class", "h"]):
        losses = g.pivot_table(index=g.index, columns="model", values="loss", aggfunc="mean")
        if benchmark in losses:
            rows += [{"asset_class": cls, "h": h, "assets": g["asset"].nunique(), **r}
                     for r in _vs_benchmark(losses, h, benchmark)]
    return _with_stars(pd.DataFrame(rows))


def overview(res: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Per model and horizon: on how many assets is it significantly (5%) better / worse than HAR?"""
    r = res[res["model"] != benchmark]
    better = (r["dm_p"] < 0.05) & (r["dm_stat"] < 0)
    worse = (r["dm_p"] < 0.05) & (r["dm_stat"] > 0)
    return (r.assign(better=better, worse=worse)
             .groupby(["model", "h"])
             .agg(mean_ratio=("ratio", "mean"), better=("better", "sum"),
                  worse=("worse", "sum"), assets=("asset", "nunique"))
             .round(3))


def heatmap(res: pd.DataFrame, path, title: str, benchmark: str = BENCHMARK) -> None:
    """QLIKE relative to HAR per asset (rows) and model (columns), one panel per horizon.

    Blue = lower loss than HAR (better), red = higher (worse), light gray = equal.
    Each cell shows the ratio and the DM significance stars.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("better_worse", ["#2a78d6", "#f0efec", "#e34948"])
    norm = TwoSlopeNorm(vmin=-0.2, vcenter=0.0, vmax=0.2)   # log ratio, clipped at about ±20%
    ink, muted, surface = "#1f2328", "#5c6370", "#fcfcfb"

    models = [m for m in MODEL_ORDER if m in set(res["model"])]
    assets = [a for a in ASSET_ORDER if a in set(res["asset"])]
    horizons = sorted(res["h"].unique())

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 0.45 * len(assets) + 1.6),
                             facecolor=surface, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        sub = res[res["h"] == h]
        ratio = sub.pivot(index="asset", columns="model", values="ratio").reindex(index=assets, columns=models)
        stars = sub.pivot(index="asset", columns="model", values="signif").reindex(index=assets, columns=models)
        ax.imshow(np.log(ratio.to_numpy(dtype=float)), cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(assets)):
            for j in range(len(models)):
                v = ratio.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}{stars.iat[i, j]}", ha="center", va="center", fontsize=8, color=ink)
        ax.set_xticks(range(len(models)), models, fontsize=9, color=ink)
        ax.set_yticks(range(len(assets)), assets, fontsize=9, color=ink)
        ax.set_title(f"h = {h}", fontsize=11, color=ink)
        ax.set_facecolor(surface)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        # 2px gap between cells
        ax.set_xticks(np.arange(-0.5, len(models)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(assets)), minor=True)
        ax.grid(which="minor", color=surface, linewidth=2)
        ax.tick_params(which="minor", length=0)
    fig.suptitle(title, fontsize=12, color=ink)
    fig.text(0.5, 0.01, "Diebold-Mariano test vs HAR: * p<0.10, ** p<0.05, *** p<0.01. "
             "Blue = lower loss than HAR, red = higher.", ha="center", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def _table(sub: pd.DataFrame, index: str, order: list[str]) -> pd.DataFrame:
    """Ratio + stars as text, one row per asset (or class), one column per model."""
    models = [m for m in MODEL_ORDER if m in set(sub["model"])]
    rows = [r for r in order if r in set(sub[index])]
    return (sub.assign(cell=sub["ratio"].map("{:.3f}".format) + sub["signif"])
               .pivot(index=index, columns="model", values="cell")
               .reindex(index=rows, columns=models))


def analyze(target: str) -> None:
    preds = pd.read_parquet(config.RESULTS / f"predictions_{target}.parquet")
    res = compare(preds)
    res_cls = compare_classes(preds)
    res.to_csv(config.RESULTS / f"analysis_{target}.csv", index=False)
    res_cls.to_csv(config.RESULTS / f"analysis_class_{target}.csv", index=False)

    fig_dir = config.RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    heatmap(res, fig_dir / f"qlike_vs_har_{target}.png",
            f"QLIKE relative to HAR (below 1 = better), target = {target}")

    print(f"\n=== target = {target}: QLIKE relative to HAR (below 1 = better) ===")
    for h in sorted(res["h"].unique()):
        print(f"\nh = {h}, per asset class")
        print(_table(res_cls[res_cls["h"] == h], "asset_class", CLASS_ORDER).to_string())
        print(f"\nh = {h}, per asset")
        print(_table(res[res["h"] == h], "asset", ASSET_ORDER).to_string())
    print("\nSignificantly better / worse than HAR at 5% (number of assets):")
    print(overview(res).to_string())
    print(f"\nWritten: analysis_{target}.csv, analysis_class_{target}.csv, "
          f"figures/qlike_vs_har_{target}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", nargs="+", default=None,
                    help="target estimator(s); default: every results/predictions_<target>.parquet")
    args = ap.parse_args()
    targets = args.target or sorted(p.stem.removeprefix("predictions_")
                                    for p in config.RESULTS.glob("predictions_*.parquet"))
    if not targets:
        raise SystemExit("No results/predictions_<target>.parquet found; run src.run_experiment first.")
    pd.set_option("display.width", 140)
    for target in targets:
        analyze(target)


if __name__ == "__main__":
    main()