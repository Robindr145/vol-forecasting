"""Economic value of the one-day forecasts (h = 1): what a better QLIKE buys in practice.

Two uses of a variance forecast, every model on exactly the same days:

1. Volatility targeting. Each day hold w_t = 1 / sigma_hat_t of the asset (sigma_hat_t =
   the forecast of tomorrow's volatility) and earn w_t * r_{t+1}. A good forecast keeps the
   risk of this position steady. Measured per asset, all scale-free (the same for every
   constant target volatility, and unaffected by the forecast's overall scale):
     - vol_of_vol: the variation of the position's realised volatility over the months
       (standard deviation / mean of the monthly volatilities; lower = steadier risk)
     - sharpe: annualised mean / standard deviation of the position's returns
2. Value-at-Risk at 1%. VaR_t = k * sigma_hat_t, with k the 1% quantile of r_{t+1} /
   sigma_hat_t over the model's own EARLIER test years only (filtered historical
   simulation). This calibrates the scale and the fat tails without looking ahead, and
   also bridges the target (trading hours) and the return (close to close). Measured:
     - hit_rate: share of days with r_{t+1} < -VaR_t (should be 1%), Kupiec test
     - tick_loss: the quantile (pinball) loss, a proper score: lower = better quantile;
       compared with HAR by a Diebold-Mariano test

    python -m src.economic                       # target garman_klass, bias-corrected
    python -m src.economic --target parkinson --raw

Forecasts are first kept within 100x (variance) of the realised range seen so far, per
asset and model, so a single exploding forecast (an unstable GARCH fit) cannot dominate a
class average; the number of clipped days is printed. Rarely touches the other models.

Writes results/economic_<target>.csv (per asset and model) and prints class averages.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .analyze import (ASSET_CLASS, BENCHMARK, CLASS_ORDER, MODEL_ORDER, _stars,
                      load_predictions)
from .metrics import diebold_mariano

ALPHA = 0.01
MIN_PAST = 250        # earlier test days needed before a VaR scale is used
CLIP = np.log(100)    # forecasts are kept within 100x (variance; 10x volatility) of the realised range so far


def _returns(target: str) -> pd.DataFrame:
    """Next day's return r_{t+1} per (asset, date t): the return the forecast made on t is about."""
    f = pd.read_parquet(config.DATA_PROCESSED / f"features_{target}.parquet", columns=["asset", "ret"])
    f = f.rename_axis("date").reset_index().sort_values(["asset", "date"])
    f["r_next"] = f.groupby("asset")["ret"].shift(-1)
    return f[["asset", "date", "r_next"]]


def _clip(g: pd.DataFrame) -> pd.Series:
    """Per (model, asset): keep the log-variance forecast within CLIP of the lowest and highest
    realised value seen BEFORE the forecast day (y_true of row t is known after day t+1, so
    shift by one row). Only an exploding or collapsing forecast is touched, e.g. an unstable
    GARCH fit; without it one such day can dominate the VaR results of a whole class."""
    past = g["y_true"].shift(1)
    lo, hi = past.expanding().min() - CLIP, past.expanding().max() + CLIP
    return g["y_pred"].clip(lower=lo, upper=hi).fillna(g["y_pred"])


def _var_scale(g: pd.DataFrame) -> pd.Series:
    """Per row: the ALPHA-quantile of z = r/sigma over this model's and asset's earlier test
    years (the last day before the year is left out: its return falls in the year itself)."""
    k = pd.Series(np.nan, index=g.index)
    z, years = g["z"].to_numpy(), g["year"].to_numpy()
    for y in np.unique(years):
        past = np.flatnonzero(years < y)[:-1]
        if len(past) >= MIN_PAST:
            k[years == y] = np.quantile(z[past], ALPHA)
    return k


def _kupiec(hits: np.ndarray) -> float:
    """p-value of the Kupiec (1995) test that the hit rate equals ALPHA."""
    n, x = len(hits), int(hits.sum())
    if n == 0:
        return np.nan
    p = x / n
    ll0 = (n - x) * np.log(1 - ALPHA) + x * np.log(ALPHA)
    ll1 = (n - x) * np.log(1 - p) + x * np.log(p) if 0 < x < n else 0.0
    return float(stats.chi2.sf(-2 * (ll0 - ll1), 1))


def evaluate(target: str, bias_correct: bool = True) -> pd.DataFrame:
    preds = load_predictions(target, bias_correct)
    preds = preds[preds["h"] == 1].rename_axis("date").reset_index()
    d = preds.merge(_returns(target), on=["asset", "date"]).dropna(subset=["r_next", "y_pred"])
    d = d.sort_values(["model", "asset", "date"])
    clipped = d.groupby(["model", "asset"], group_keys=False).apply(_clip)
    d["clipped"] = (clipped != d["y_pred"]).astype(float)
    d["y_pred"] = clipped
    d["sigma"] = np.exp(d["y_pred"] / 2)            # forecast of tomorrow's volatility
    d["z"] = d["r_next"] / d["sigma"]

    # VaR: scale from earlier years only; keep the days on which EVERY model has a scale
    d["k"] = d.groupby(["model", "asset"], group_keys=False).apply(_var_scale)
    has_k = d.dropna(subset=["k"]).groupby(["asset", "date"])["model"].transform("nunique")
    n_models = d["model"].nunique()
    v = d.dropna(subset=["k"])[has_k == n_models].copy()
    v["var"] = -v["k"] * v["sigma"]                   # positive number: the loss threshold
    q = -v["var"]
    v["hit"] = (v["r_next"] < q).astype(float)
    v["tick"] = (ALPHA - v["hit"]) * (v["r_next"] - q)

    rows = []
    for (asset, model), g in d.groupby(["asset", "model"]):
        pos = g["r_next"] / g["sigma"]                 # w = 1/sigma: scale-free
        monthly = pos.groupby(g["date"].dt.to_period("M")).std()
        days = 365 if ASSET_CLASS.get(asset) == "crypto" else 252
        gv = v[(v["asset"] == asset) & (v["model"] == model)]
        rows.append({"asset": asset, "model": model, "days": len(g), "clipped": int(g["clipped"].sum()),
                     "vol_of_vol": monthly.std() / monthly.mean(),
                     "sharpe": pos.mean() / pos.std() * np.sqrt(days),
                     "var_days": len(gv), "hit_rate": gv["hit"].mean(),
                     "kupiec_p": _kupiec(gv["hit"].to_numpy()), "tick_loss": gv["tick"].mean()})
    out = pd.DataFrame(rows)

    # tick loss relative to HAR, per asset, with a DM test on the daily losses
    ticks = v.pivot_table(index=["asset", "date"], columns="model", values="tick")
    ratio, dm_p = [], []
    for _, r in out.iterrows():
        if r["model"] == BENCHMARK or r["model"] not in ticks:
            ratio.append(1.0 if r["model"] == BENCHMARK else np.nan); dm_p.append(np.nan); continue
        t = ticks.loc[r["asset"]][[r["model"], BENCHMARK]].dropna()
        ratio.append(t[r["model"]].mean() / t[BENCHMARK].mean())
        dm_p.append(diebold_mariano(t[r["model"]], t[BENCHMARK], 1)[1] if len(t) > 30 else np.nan)
    out["tick_vs_har"], out["tick_dm_p"] = ratio, dm_p
    out["vov_vs_har"] = out["vol_of_vol"] / out["asset"].map(
        out[out["model"] == BENCHMARK].set_index("asset")["vol_of_vol"])
    out["asset_class"] = out["asset"].map(ASSET_CLASS)

    # per class: the same daily tick loss averaged over the class's assets, DM vs HAR
    v["asset_class"] = v["asset"].map(ASSET_CLASS)
    cls_rows = []
    for cls, g in pd.concat([v, v.assign(asset_class="all")]).groupby("asset_class"):
        daily = g.pivot_table(index="date", columns="model", values="tick", aggfunc="mean").dropna()
        for m in daily.columns:
            stat, p = diebold_mariano(daily[m], daily[BENCHMARK], 1) if m != BENCHMARK else (np.nan, np.nan)
            cls_rows.append({"asset_class": cls, "model": m,
                             "tick_vs_har": daily[m].mean() / daily[BENCHMARK].mean(), "dm_p": p})
    return out, pd.DataFrame(cls_rows)


def _order(df: pd.DataFrame) -> list[str]:
    return [m for m in [BENCHMARK] + MODEL_ORDER if m in set(df["model"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="garman_klass")
    ap.add_argument("--raw", action="store_true", help="without the bias correction")
    args = ap.parse_args()
    out, cls = evaluate(args.target, bias_correct=not args.raw)
    name = args.target + ("" if args.raw else "_bc")
    out.to_csv(config.RESULTS / f"economic_{name}.csv", index=False)
    cls.to_csv(config.RESULTS / f"economic_class_{name}.csv", index=False)
    models = _order(out)
    pd.set_option("display.width", 250)

    def table(col, fmt="{:.3f}", how="mean"):
        t = out.groupby(["asset_class", "model"])[col].agg(how).unstack()
        t.loc["all"] = out.groupby("model")[col].agg(how)
        t = t.reindex([c for c in CLASS_ORDER if c in t.index])[models]
        return t.map(lambda x: fmt.format(x) if pd.notna(x) else "")

    print(f"\n=== economic value, target = {name}, h = 1 ===")
    cl = out.groupby("model")["clipped"].sum().reindex(models)
    print(f"\nForecast days clipped to the realised range so far (x{np.exp(CLIP/2):.0f} in volatility), "
          f"out of {out.groupby('model')['days'].sum().max()}")
    print(cl.to_frame("clipped").T.to_string())
    print("\nVolatility targeting: variation of the monthly risk, relative to HAR (mean over assets; below 1 = steadier)")
    print(table("vov_vs_har").to_string())
    print("\nVolatility targeting: Sharpe ratio (mean over assets)")
    print(table("sharpe", "{:.2f}").to_string())
    print(f"\nVaR {ALPHA:.0%}: hit rate (should be {ALPHA:.1%}; mean over assets)")
    print(table("hit_rate", "{:.2%}").to_string())
    rej = out.assign(rej=out["kupiec_p"] < 0.05).groupby("model")["rej"].sum().reindex(models)
    print(f"\nVaR {ALPHA:.0%}: assets where the Kupiec test rejects a {ALPHA:.0%} hit rate (5%), out of {out['asset'].nunique()}")
    print(rej.to_frame("rejected").T.to_string())
    c = cls.assign(v=[f"{r:.3f}{_stars(p)}" if pd.notna(p) else f"{r:.3f}" for r, p in zip(cls["tick_vs_har"], cls["dm_p"])])
    t = c.pivot(index="asset_class", columns="model", values="v")
    t = t.reindex([x for x in CLASS_ORDER if x in t.index])[[m for m in models if m in t.columns]]
    print(f"\nVaR {ALPHA:.0%}: tick loss relative to HAR per class (below 1 = better quantile; DM test on daily class means)")
    print(t.to_string())
    print(f"\nVaR {ALPHA:.0%}: tick loss relative to HAR per asset, MEDIAN over the class's assets (robust to single assets)")
    print(table("tick_vs_har", how="median").to_string())
    print(f"\nWritten: economic_{name}.csv, economic_class_{name}.csv")


if __name__ == "__main__":
    main()
