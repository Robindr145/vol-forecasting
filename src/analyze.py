"""Compare every model with HAR, per asset, per asset class and per horizon,
and (RQ3) per test year and per volatility regime.

Usage:
    python -m src.analyze                          # every target with a predictions file
    python -m src.analyze --target parkinson yang_zhang
    python -m src.analyze --compare parkinson_base parkinson   # run B vs run A, per model
    python -m src.analyze --bias-correct           # same, after a fair scale correction (_bc)

Reads  results/predictions_<target>.parquet       (written by run_experiment.py)
       results/pooled/predictions_<target>_<model>_h<h>.parquet (pooled models, if run)
Writes results/analysis_<target>.csv              (per asset: QLIKE, ratio to HAR, DM test)
       results/analysis_class_<target>.csv        (the same per asset class)
       results/analysis_year_<target>.csv         (per asset class and test year)
       results/analysis_regime_<target>.csv       (per asset class and calm/normal/turbulent days)
       results/analysis_regime_past_<target>.csv  (the same, days labelled by past realised volatility)
       results/figures/qlike_vs_har_<target>.png  (heatmap, one panel per horizon)
       results/figures/ratio_by_year_<target>.png (ratio to HAR per test year)
       results/diagnostics_<target>.csv           (bias, calibration, R2, train vs test)
       results/mcs_<target>.csv                   (Model Confidence Set per class and horizon)
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import config
from .metrics import diebold_mariano, qlike_losses

BENCHMARK = "har"
MODEL_ORDER = ["naive", "garch", "garch_raw", "lasso", "ridge", "rf", "lgbm",
               "har_pool", "ridge_pool", "lgbm_pool", "mlp", "lstm", "combo", "combo_all"]
# Forecast combination: the equal-weight mean of these log forecasts (a geometric mean
# of the variance forecasts). Fixed weights: nothing is estimated, so nothing can leak.
# "combo": HAR, the best linear and the best network; these members were picked after
# seeing the results of the main run, so it is a summary, not a clean test.
COMBO = ["har", "ridge_pool", "lstm"]
# "combo_all": every model, by a rule fixed in advance (Timmermann 2006: equal weights
# of all forecasts are hard to beat), except the no-change forecast and the uncalibrated
# GARCH, which are reference points rather than forecasting models.
COMBO_ALL_EXCLUDE = {"naive", "garch_raw", "combo", "har_pool"}
POOLED_KINDS = ["ridge_pool", "lgbm_pool", "mlp", "lstm"]   # as in pooled.py
ASSET_ORDER = [config.asset_name(t) for t in config.TRAD_TICKERS] + config.CRYPTO_SYMBOLS
ASSET_CLASS = config.ASSET_CLASS
CLASS_ORDER = config.CLASSES + ["all"]   # "all" = every asset together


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


def _with_all(preds: pd.DataFrame) -> pd.DataFrame:
    """Add the asset class, plus a copy of every row with class "all" (all assets together)."""
    preds = preds.assign(asset_class=preds["asset"].map(ASSET_CLASS))
    return pd.concat([preds, preds.assign(asset_class="all")])


def compare_classes(preds: pd.DataFrame, benchmark: str = BENCHMARK, by: str | None = None) -> pd.DataFrame:
    """The same comparison per asset class (see config.CLASSES, and all assets).

    For every test day the losses are averaged over the assets of the class, and
    the DM test runs on that daily average. Testing the class as a whole has more
    power than looking at one asset, and the assets are not treated as independent.

    `by` splits each class further on a column of `preds`, e.g. "year" (the test
    year, from walkforward.py) or "regime" (see add_regime).
    """
    preds = _with_all(preds.assign(loss=qlike_losses(preds["y_true"], preds["y_pred"])))
    keys = ["asset_class", "h"] + ([by] if by else [])
    rows = []
    for key, g in preds.groupby(keys, observed=True):
        losses = g.pivot_table(index=g.index, columns="model", values="loss", aggfunc="mean")
        if benchmark in losses:
            rows += [{**dict(zip(keys, key)), "assets": g["asset"].nunique(), **r}
                     for r in _vs_benchmark(losses, h=key[1], benchmark=benchmark)]
    return _with_stars(pd.DataFrame(rows))


REGIMES = ["calm", "normal", "turbulent"]


def add_regime(preds: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Label every test day as calm, normal or turbulent (thirds per asset and horizon).

    The label comes from HAR's forecast for that day, so it only uses information
    known when the forecast is made. Splitting on the realized volatility instead
    would favour whichever model happened to forecast high values on volatile days.
    The thresholds are the terciles of the asset's own HAR forecasts over the whole
    test period; they only group the evaluation, the forecasts themselves are unchanged.
    """
    har = preds[preds["model"] == benchmark]
    regime = (har.groupby(["asset", "h"])["y_pred"]
                 .transform(lambda s: pd.qcut(s, 3, labels=REGIMES).astype(str)))
    lookup = pd.Series(regime.to_numpy(),
                       index=pd.MultiIndex.from_arrays([har["asset"], har["h"], har.index]))
    keys = pd.MultiIndex.from_arrays([preds["asset"], preds["h"], preds.index])
    out = preds.assign(regime=lookup.reindex(keys).to_numpy())
    out["regime"] = pd.Categorical(out["regime"], categories=REGIMES, ordered=True)
    return out


def add_regime_past(preds: pd.DataFrame, target: str) -> pd.DataFrame:
    """Robustness check of add_regime: label the days by the asset's PAST realised volatility
    (har_m: the mean variance of the last 22 days, known at the forecast), not by HAR's
    forecast. A label built from the benchmark's own forecast picks, in "turbulent", the
    days on which that forecast is high, and so also the days on which it is too high
    (HAR's Mincer-Zarnowitz slope is below 1); every other model then looks better there.
    The past realised volatility belongs to no model. Thirds per asset, over the test period."""
    base = target.split("_bc")[0]
    path = config.DATA_PROCESSED / f"features_{base}.parquet"
    if not path.exists():
        return None
    f = pd.read_parquet(path, columns=["asset", "har_m"]).rename_axis("date").reset_index()
    keys = pd.MultiIndex.from_arrays([preds["asset"], preds.index.rename("date")])
    days = keys.unique().to_frame(index=False).merge(f, on=["asset", "date"], how="left")
    days["label"] = days.groupby("asset")["har_m"].transform(
        lambda s: pd.qcut(s, 3, labels=REGIMES).astype(str))
    lookup = pd.Series(days["label"].to_numpy(), index=pd.MultiIndex.from_frame(days[["asset", "date"]]))
    regime = lookup.reindex(keys).to_numpy()
    out = preds.assign(regime=regime)
    out["regime"] = pd.Categorical(out["regime"], categories=REGIMES, ordered=True)
    return out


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

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 0.3 * len(assets) + 1.8),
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


def by_year_figure(res_year: pd.DataFrame, path, title: str, benchmark: str = BENCHMARK) -> None:
    """QLIKE relative to HAR per test year: one panel per asset class (rows) and horizon (columns).

    One line per model; a filled marker means the difference with HAR is significant
    at 5% in that year (DM test), a hollow marker means it is not. Log scale, so
    0.8 and 1.25 are equally far from 1.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#1f2328", "#5c6370", "#e4e3df", "#fcfcfb"
    # colour and marker per model; a pooled model has its per-asset twin's colour, dashed
    style = {"garch": ("#2a78d6", "o", "-"), "lasso": ("#eb6834", "s", "-"),
             "ridge": ("#1baf7a", "D", "-"), "rf": ("#eda100", "^", "-"),
             "lgbm": ("#e87ba4", "v", "-"), "garch_raw": ("#008300", "P", "-"),
             "ridge_pool": ("#1baf7a", "D", "--"), "lgbm_pool": ("#e87ba4", "v", "--"),
             "mlp": ("#6250d6", "X", "-"), "lstm": ("#e34948", "*", "-")}
    models = [m for m in style if m in set(res_year["model"])]
    classes = [c for c in CLASS_ORDER if c in set(res_year["asset_class"])]
    horizons = sorted(res_year["h"].unique())

    fig, axes = plt.subplots(len(classes), len(horizons), figsize=(4.2 * len(horizons), 2.4 * len(classes)),
                             facecolor=surface, sharey=True, squeeze=False)
    for i, cls in enumerate(classes):
        for j, h in enumerate(horizons):
            ax = axes[i, j]
            sub = res_year[(res_year["asset_class"] == cls) & (res_year["h"] == h)]
            ax.axhline(1.0, color=muted, linewidth=1)
            for m in models:
                s = sub[sub["model"] == m].sort_values("year")
                color, marker, dash = style[m]
                ax.plot(s["year"], s["ratio"], color=color, linewidth=2, linestyle=dash, label=m)
                signif = s["dm_p"] < 0.05
                ax.scatter(s["year"][signif], s["ratio"][signif], color=color, marker=marker,
                           s=40, zorder=3, edgecolors=color, linewidths=1.5)
                ax.scatter(s["year"][~signif], s["ratio"][~signif], facecolors=surface, marker=marker,
                           edgecolors=color, s=40, zorder=3, linewidths=1.5)
            ax.set_yscale("log")
            ax.set_facecolor(surface)
            ax.grid(axis="y", color=grid, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(grid)
            ax.tick_params(colors=muted, labelsize=8)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            if i == 0:
                ax.set_title(f"h = {h}", fontsize=11, color=ink)
            if j == 0:
                ax.set_ylabel(cls, fontsize=10, color=ink)
    ticks = [0.6, 0.8, 1.0, 1.25, 1.6]
    for ax in axes.flat:
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    handles = [plt.Line2D([], [], color=style[m][0], marker=style[m][1], linestyle=style[m][2],
                          linewidth=2, label=m) for m in models]
    fig.legend(handles=handles, loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 0.955), fontsize=9, labelcolor=ink)
    fig.suptitle(title, fontsize=12, color=ink)
    fig.text(0.5, 0.01, "Filled marker: significantly different from HAR in that year (DM test, 5%); "
             "hollow: not significant. Log scale.", ha="center", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def _table(sub: pd.DataFrame, index: str, order: list[str]) -> pd.DataFrame:
    """Ratio + stars as text, one row per asset (or class), one column per model."""
    models = [m for m in MODEL_ORDER if m in set(sub["model"])]
    rows = [r for r in order if r in set(sub[index])]
    return (sub.assign(cell=sub["ratio"].map("{:.3f}".format) + sub["signif"])
               .pivot(index=index, columns="model", values="cell")
               .reindex(index=rows, columns=models))


def load_predictions(name: str, bias_correct: bool = False) -> pd.DataFrame:
    """predictions_<name>.parquet plus the pooled-model files of that run (results/pooled/)."""
    parts = []
    main = config.RESULTS / f"predictions_{name}.parquet"
    if main.exists():
        parts.append(pd.read_parquet(main))
    # a run split over several jobs, e.g. --tag wide-stock, wide-bond, ... -> name "<target>_wide"
    for p in sorted(config.RESULTS.glob(f"predictions_{name}-*.parquet")):
        parts.append(pd.read_parquet(p))
    for m in POOLED_KINDS:
        for p in sorted((config.RESULTS / "pooled").glob(f"predictions_{name}_{m}_h*.parquet")):
            parts.append(pd.read_parquet(p))
    # pooled HAR (hpc/submit.sh harpool): the pooled Ridge on HAR's inputs only, shown as
    # model "har_pool" next to the main run, so pooling (har -> har_pool) and the extra
    # inputs (har_pool -> ridge_pool) can be read off one table
    for p in sorted((config.RESULTS / "pooled").glob(f"predictions_{name}_harpool_ridge_pool_h*.parquet")):
        parts.append(pd.read_parquet(p).assign(model="har_pool"))
    if not parts:
        raise FileNotFoundError(f"no predictions for {name}")
    preds = pd.concat(parts)
    preds = add_combination(preds)
    members = sorted(set(preds["model"]) - COMBO_ALL_EXCLUDE)
    if len(members) > 1:
        preds = add_combination(preds, members, name="combo_all")
    if bias_correct:
        preds = apply_bias_correction(preds)
    return _common_rows(preds)


def add_combination(preds: pd.DataFrame, members: list[str] = COMBO, name: str = "combo") -> pd.DataFrame:
    """Add model `name`: per (asset, horizon, day) the mean of the members' log forecasts,
    on the days that every member forecast. Nothing is added when a member is missing
    (e.g. the robustness targets and ablations, which have no pooled models)."""
    if not set(members) <= set(preds["model"]):
        return preds
    sub = preds[preds["model"].isin(members)].rename_axis("date").reset_index()
    keys = ["asset", "h", "date"]
    g = sub.groupby(keys)
    combo = g.agg(y_pred=("y_pred", "mean"), y_true=("y_true", "first"), year=("year", "first"),
                  n=("model", "nunique"))
    combo = combo[combo["n"] == len(members)].drop(columns="n").reset_index()
    combo["model"] = name
    combo = combo.set_index("date")
    return pd.concat([preds, combo[[c for c in preds.columns if c in combo.columns]]])


def _common_rows(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep only the (asset, horizon, day) rows that EVERY model of that horizon forecast.

    The per-asset walk-forward and the pooled one start an asset when it has 500
    training rows, but count them slightly differently (rows with a target vs rows
    with a target and har_m), so a pooled model can miss an asset's first test year
    (FXE 2008, DOGEUSDT 2021). Without this, a class average would mix different
    days for different models."""
    date = preds.index.rename("date")
    per_row = preds.groupby([preds["asset"], preds["h"], date])["model"].transform("size")
    per_h = preds.groupby("h")["model"].transform("nunique")
    keep = per_row.to_numpy() == per_h.to_numpy()
    dropped = int((~keep).sum())
    if dropped:
        print(f"(left out {dropped} forecasts on days not every model forecast)")
    return preds[keep]


def diagnostics(preds: pd.DataFrame) -> pd.DataFrame:
    """Does a model learn enough, and does it overfit? One row per model and horizon.

    Per asset, then averaged over assets (so level differences between assets
    do not count as skill):
    - bias: mean of (true - forecast) in log variance; above 0 = forecasts too low.
      A model with the QLIKE-optimal scale has a NEGATIVE bias in logs (its log
      forecast is log E[v], above E[log v]); compare models on qlike_scaled.
    - slope: of the regression true = a + slope * forecast (Mincer-Zarnowitz).
      1 is ideal; below 1 = the forecasts move too much (overfitting), above 1 =
      too little (underfitting).
    - r2: share of the variation of the target around the asset's own test mean
      that the forecast explains.
    - qlike, and qlike_scaled: QLIKE if the model's scale had been perfect (best
      constant shift per asset, known only afterwards). The difference is what
      the model loses through its scale alone.
    For the pooled models also train / validation QLIKE (relative to the asset's
    level, from the run): train far below validation and test = overfitting.
    Compare these within a model only: Ridge and LightGBM are fitted on MSE, so
    their QLIKE includes the scale loss that a network trained on QLIKE avoids.
    """
    rows = []
    for (model, h), g in preds.groupby(["model", "h"]):
        per = []
        for _, a in g.groupby("asset"):
            y, f = a["y_true"].to_numpy(), a["y_pred"].to_numpy()
            if len(y) < 50 or np.std(f) == 0:
                continue
            e = np.clip(y - f, -20, 20)
            slope = np.cov(y, f)[0, 1] / np.var(f, ddof=1)
            per.append({"bias": e.mean(), "slope": slope,
                        "r2": 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2),
                        "qlike": np.mean(np.exp(e) - e - 1),
                        "qlike_scaled": np.log(np.mean(np.exp(e))) - e.mean()})
        row = {"model": model, "h": h, "assets": len(per), **pd.DataFrame(per).mean().to_dict()}
        if "params" in g and model in POOLED_KINDS:
            info = g.drop_duplicates("year")["params"].map(json.loads)
            row["train_qlike"] = info.map(lambda d: d.get("train_qlike", np.nan)).mean()
            row["val_qlike"] = info.map(lambda d: d.get("val_qlike", np.nan)).mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(["har"] + MODEL_ORDER)}
    return out.sort_values(["h", "model"], key=lambda c: c.map(order) if c.name == "model" else c)


def model_confidence_set(preds: pd.DataFrame, size: float = 0.10, reps: int = 1000) -> pd.DataFrame:
    """Model Confidence Set (Hansen, Lunde & Nason, 2011) per asset class and horizon.

    Instead of testing every model against HAR, the MCS asks: which models can
    NOT be distinguished from the best one? It removes models that are
    significantly worse, one by one, with a block bootstrap, until the rest are
    statistically equal. The result is the set that contains the best model
    with 90% confidence; it handles the many-comparisons problem in one test.
    Losses: daily QLIKE averaged over the assets of the class, on the days
    every model has a forecast.
    """
    from arch.bootstrap import MCS
    preds = _with_all(preds.assign(loss=qlike_losses(preds["y_true"], preds["y_pred"])))
    rows = []
    for (cls, h), g in preds.groupby(["asset_class", "h"]):
        losses = g.pivot_table(index=g.index, columns="model", values="loss", aggfunc="mean").dropna()
        if len(losses) < 250 or losses.shape[1] < 2:
            continue
        mcs = MCS(losses, size=size, reps=reps, block_size=max(10, 2 * h), method="R", seed=config.SEED)
        mcs.compute()
        best = losses.mean().idxmin()
        for m in losses.columns:
            rows.append({"asset_class": cls, "h": h, "model": m, "qlike": losses[m].mean(),
                         "in_set": m in mcs.included, "mcs_p": mcs.pvalues.loc[m, "Pvalue"],
                         "best": m == best})
    return pd.DataFrame(rows)


def apply_bias_correction(preds: pd.DataFrame) -> pd.DataFrame:
    """Shift every model's log forecast by a constant learned from its own past errors.

    Models fitted by least squares on log variance forecast E[log v], which lies
    below log E[v] (Jensen); QLIKE punishes forecasts that are too low, so such
    models lose QLIKE through their scale alone. A network trained on QLIKE learns
    the right scale itself, so without this correction the comparison is unfair.

    For a log forecast, the constant c that minimises QLIKE is log(mean(exp(e))),
    with e = y_true - y_pred. For each model, asset and horizon, the c used in test
    year Y comes from that model's own out-of-sample errors in the years before Y,
    without the last h days (their targets reach into Y): no look-ahead. The first
    test year of every asset has no past errors, so it is left out of the
    bias-corrected comparison, for every model alike.
    """
    out = []
    for _, g in preds.groupby(["model", "asset", "h"], sort=False):
        g = g.sort_index()
        h = int(g["h"].iloc[0])
        e = np.clip((g["y_true"] - g["y_pred"]).to_numpy(), -20, 20)
        years = g["year"].to_numpy()
        shift = np.full(len(g), np.nan)
        for y in np.unique(years):
            past = np.flatnonzero(years < y)
            past = past[:max(0, len(past) - h)]
            if len(past):
                shift[years == y] = np.log(np.mean(np.exp(e[past])))
        g = g.assign(y_pred=g["y_pred"] + shift)
        out.append(g[np.isfinite(shift)])
    return pd.concat(out)


def analyze(target: str, bias_correct: bool = False) -> None:
    preds = load_predictions(target, bias_correct)
    title_note = ", bias-corrected" if bias_correct else ""
    target = target + ("_bc" if bias_correct else "")      # output names
    res = compare(preds)
    res_cls = compare_classes(preds)
    res.to_csv(config.RESULTS / f"analysis_{target}.csv", index=False)
    res_cls.to_csv(config.RESULTS / f"analysis_class_{target}.csv", index=False)

    fig_dir = config.RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    heatmap(res, fig_dir / f"qlike_vs_har_{target}.png",
            f"QLIKE relative to HAR (below 1 = better), target = {target}{title_note}")

    print(f"\n=== target = {target}: QLIKE relative to HAR (below 1 = better) ===")
    for h in sorted(res["h"].unique()):
        print(f"\nh = {h}, per asset class")
        print(_table(res_cls[res_cls["h"] == h], "asset_class", CLASS_ORDER).to_string())
        print(f"\nh = {h}, per asset")
        print(_table(res[res["h"] == h], "asset", ASSET_ORDER).to_string())
    print("\nSignificantly better / worse than HAR at 5% (number of assets):")
    print(overview(res).to_string())

    # RQ3: does the advantage of ML depend on the period or the volatility regime?
    res_year = compare_classes(preds, by="year")
    res_regime = compare_classes(add_regime(preds), by="regime")
    res_year.to_csv(config.RESULTS / f"analysis_year_{target}.csv", index=False)
    res_regime.to_csv(config.RESULTS / f"analysis_regime_{target}.csv", index=False)
    regime_past = add_regime_past(preds, target)
    if regime_past is not None:
        res_regime_past = compare_classes(regime_past, by="regime")
        res_regime_past.to_csv(config.RESULTS / f"analysis_regime_past_{target}.csv", index=False)
    by_year_figure(res_year, fig_dir / f"ratio_by_year_{target}.png",
                   f"QLIKE relative to HAR per test year (below 1 = better), target = {target}{title_note}")

    print(f"\n--- per volatility regime (from HAR's own forecast), per asset class ---")
    for h in sorted(res_regime["h"].unique()):
        sub = res_regime[res_regime["h"] == h]
        sub = sub.assign(row=sub["asset_class"].astype(str) + " / " + sub["regime"].astype(str))
        order = [f"{c} / {r}" for c in CLASS_ORDER for r in REGIMES]
        print(f"\nh = {h}\n{_table(sub, 'row', order).to_string()}")

    if regime_past is not None:
        print(f"\n--- per volatility regime from the PAST realised volatility (har_m; no model), "
              f"per asset class: robustness check of the table above ---")
        for h in sorted(res_regime_past["h"].unique()):
            sub = res_regime_past[res_regime_past["h"] == h]
            sub = sub.assign(row=sub["asset_class"].astype(str) + " / " + sub["regime"].astype(str))
            order = [f"{c} / {r}" for c in CLASS_ORDER for r in REGIMES]
            print(f"\nh = {h}\n{_table(sub, 'row', order).to_string()}")

    shown = [m for m in ["lgbm", "ridge", "lstm"] if m in set(res_year["model"])]
    print(f"\n--- per test year, per asset class: {' | '.join(shown)} ---")
    for h in sorted(res_year["h"].unique()):
        sub = res_year[(res_year["h"] == h) & res_year["model"].isin(shown)]
        cell = sub["ratio"].map("{:.2f}".format) + sub["signif"]
        wide = (sub.assign(cell=cell, col=sub["asset_class"].astype(str) + " " + sub["model"])
                   .pivot(index="year", columns="col", values="cell"))
        cols = [f"{c} {m}" for c in CLASS_ORDER for m in shown if f"{c} {m}" in wide]
        print(f"\nh = {h}\n{wide[cols].fillna('').to_string()}")

    diag = diagnostics(preds)
    diag.to_csv(config.RESULTS / f"diagnostics_{target}.csv", index=False)
    print("\n--- diagnostics (means over assets; see analyze.diagnostics) ---")
    print(diag.round(3).to_string(index=False))

    mcs = model_confidence_set(preds)
    mcs.to_csv(config.RESULTS / f"mcs_{target}.csv", index=False)
    if len(mcs):
        print("\n--- Model Confidence Set (90%): models that cannot be told apart from the best "
              "(* = lowest QLIKE) ---")
        kept = mcs[mcs["in_set"]].assign(name=lambda d: d["model"] + np.where(d["best"], "*", ""))
        table = kept.groupby(["asset_class", "h"])["name"].apply(", ".join).unstack("h")
        print(table.reindex([c for c in CLASS_ORDER if c in table.index]).fillna("").to_string())

    print(f"\nWritten: analysis_{target}.csv, analysis_class_{target}.csv, "
          f"analysis_year_{target}.csv, analysis_regime[_past]_{target}.csv,\n"
          f"         diagnostics_{target}.csv, mcs_{target}.csv,\n"
          f"         figures/qlike_vs_har_{target}.png, figures/ratio_by_year_{target}.png")


def compare_runs(name_a: str, name_b: str, bias_correct: bool = False) -> pd.DataFrame:
    """Run B against run A, model by model (e.g. without vs with a feature group).

    For every model in both runs, per asset class (and all assets) and horizon:
    ratio = QLIKE of B / QLIKE of A on the same days (below 1: B is better), with
    a DM test on the daily losses averaged over the assets of the class.
    Writes results/compare_<A>_vs_<B>.csv.
    """
    # combinations are left out: their members differ between runs (e.g. no HAR in an ablation)
    a, b = (x[~x["model"].str.startswith("combo")]
            for x in (load_predictions(name_a, bias_correct), load_predictions(name_b, bias_correct)))
    if bias_correct:
        name_a, name_b = name_a + "_bc", name_b + "_bc"
    keys = ["asset", "h", "model"]
    # the date is the index (named "date" in real runs); make it an ordinary column
    a, b = (x.rename_axis("date").reset_index() for x in (a, b))
    both = a[keys + ["date", "y_true", "y_pred"]].merge(
        b[keys + ["date", "y_pred"]], on=keys + ["date"], suffixes=("_a", "_b"))
    both = _with_all(both.assign(loss_a=qlike_losses(both["y_true"], both["y_pred_a"]),
                                 loss_b=qlike_losses(both["y_true"], both["y_pred_b"])))
    rows = []
    for (cls, h, model), g in both.groupby(["asset_class", "h", "model"]):
        daily = g.groupby("date")[["loss_a", "loss_b"]].mean()
        if np.allclose(daily["loss_a"], daily["loss_b"]):
            continue                      # identical in both runs (naive, GARCH, HAR)
        stat, p = diebold_mariano(daily["loss_b"], daily["loss_a"], h)
        rows.append({"asset_class": cls, "h": h, "model": model, "days": len(daily),
                     "qlike_a": daily["loss_a"].mean(), "qlike_b": daily["loss_b"].mean(),
                     "ratio": daily["loss_b"].mean() / daily["loss_a"].mean(),
                     "dm_stat": stat, "dm_p": p})
    assets = sorted(both["asset"].unique())
    if len(assets) <= 15:      # few assets (e.g. one class): also per asset
        for (asset, h, model), g in both[both["asset_class"] != "all"].groupby(["asset", "h", "model"]):
            if np.allclose(g["loss_a"], g["loss_b"]):
                continue
            stat, p = diebold_mariano(g["loss_b"], g["loss_a"], h)
            rows.append({"asset_class": asset, "h": h, "model": model, "days": len(g),
                         "qlike_a": g["loss_a"].mean(), "qlike_b": g["loss_b"].mean(),
                         "ratio": g["loss_b"].mean() / g["loss_a"].mean(), "dm_stat": stat, "dm_p": p})
    res = _with_stars(pd.DataFrame(rows))
    res.to_csv(config.RESULTS / f"compare_{name_a}_vs_{name_b}.csv", index=False)

    print(f"\n=== {name_b} relative to {name_a}: QLIKE ratio (below 1 = {name_b} better) ===")
    for h in sorted(res["h"].unique()):
        order = CLASS_ORDER + (assets if len(assets) <= 15 else [])
        print(f"\nh = {h}\n{_table(res[res['h'] == h], 'asset_class', order).to_string()}")
    print(f"\nWritten: compare_{name_a}_vs_{name_b}.csv")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", nargs="+", default=None,
                    help="target estimator(s) or run name(s); default: every target with a main run")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None,
                    help="compare two runs model by model, e.g. --compare parkinson_base parkinson")
    ap.add_argument("--bias-correct", action="store_true",
                    help="shift every model's forecasts by a constant learned from its own past "
                         "errors (see apply_bias_correction); outputs get the suffix _bc")
    args = ap.parse_args()
    pd.set_option("display.width", 140)
    if args.compare:
        compare_runs(*args.compare, bias_correct=args.bias_correct)
        return
    # default: the main run of every target (ablation runs, e.g. *_no_market, have no
    # HAR and are compared with --compare)
    from .targets import ESTIMATORS
    targets = args.target or [t for t in ESTIMATORS
                               if (config.RESULTS / f"predictions_{t}.parquet").exists()]
    if not targets:
        raise SystemExit("No results/predictions_<target>.parquet found; run src.run_experiment first.")
    for target in targets:
        analyze(target, args.bias_correct)


if __name__ == "__main__":
    main()