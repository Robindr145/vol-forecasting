"""Main comparison: every model x asset x horizon, walk-forward.

Usage:
    python -m src.run_experiment
    python -m src.run_experiment --models har lgbm --horizons 1 --target garman_klass
    python -m src.run_experiment --drop longmem --tag base   # ablation: ML models without a feature group
    python -m src.run_experiment --classes bond fx           # only some asset classes (or --assets SPY TLT)
    python -m src.run_experiment --resume                    # continue a run that was stopped
    python -m src.run_experiment --models ridge_pool lgbm_pool mlp lstm --resume   # pooled models
    python -m src.run_experiment --forget --classes intl crypto   # redo those classes on the next --resume

The predictions file is written after every asset, so a job that hits its time
limit keeps what it finished; --resume then only runs the asset/model/horizon
combinations that are not in the file yet (so a new model can be added later).

The pooled models (ridge_pool, lgbm_pool, mlp, lstm; src/pooled.py) are trained
on all selected assets together and are not in the default model list: ask for
them with --models. They write
results/pooled/predictions_<target>[_<tag>]_<model>_h<h>.parquet (one file per
model and horizon, so they can run as parallel jobs), saved after every test
year and resumed per year; the chosen hyperparameters go to the matching
results/pooled/tuning_...json.

Writes:
    results/predictions_<target>[_<tag>].parquet   (all out-of-sample forecasts)
    results/summary_<target>[_<tag>].csv           (MSE and QLIKE per model/asset/horizon)
"""
import argparse
import time

import pandas as pd

from . import config
from .features import FEATURE_GROUPS
from .metrics import summarize
from .models import MODELS
from .pooled import POOLED_KINDS
from .walkforward import run_walkforward


def pooled_path(name, model, h, kind="predictions"):
    """Pooled models get one file per model and horizon (results/pooled/), so
    their runs can be separate jobs at the same time. analyze.load_predictions
    merges them with predictions_<name>.parquet."""
    ext = "json" if kind == "tuning" else "parquet"
    return config.RESULTS / "pooled" / f"{kind}_{name}_{model}_h{h}.{ext}"


def run_pooled(args, table, name, models):
    from .pooled import run_pooled_walkforward
    (config.RESULTS / "pooled").mkdir(parents=True, exist_ok=True)
    for m in models:
        for h in args.horizons:
            path = pooled_path(name, m, h)
            parts = [pd.read_parquet(path)] if args.resume and path.exists() else []
            done = set(parts[0]["year"]) if parts else set()
            if done:
                print(f"{m} h={h}: resuming, years done: {sorted(done)}")

            def on_year(frame, parts=parts, path=path, m=m, h=h):
                parts.append(frame.assign(model=m, h=h))
                pd.concat(parts).to_parquet(path)       # save after every test year

            run_pooled_walkforward(table, m, h, dropped_groups=args.drop, done_years=done,
                                   tuning_path=pooled_path(name, m, h, "tuning"), on_year=on_year,
                                   n_trials=args.nn_trials, n_seeds=args.nn_seeds)
            if parts:
                summ = summarize(pd.concat(parts))
                print(f"\n{m} h={h}: mean QLIKE {summ['qlike'].mean():.4f} over {len(summ)} assets")


def forget(args, out_path):
    """Delete finished runs from the predictions file, so --resume redoes them.

    For when the features of some assets or models changed. --classes / --assets
    / --models say what to delete (all conditions must hold); e.g.
        --forget --classes intl crypto      everything for those classes
        --forget --models lasso ridge       those models for every asset
    """
    if not (args.classes or args.assets or args.models_given):
        raise SystemExit("--forget needs --classes, --assets and/or --models")
    if not out_path.exists():
        # nothing computed yet for this run: nothing to forget, --resume computes everything
        print(f"{out_path.name}: not found, nothing to forget")
        return
    old = pd.read_parquet(out_path)
    hit = pd.Series(True, index=range(len(old)))
    if args.classes:
        hit &= old["asset"].map(config.ASSET_CLASS).isin(args.classes).to_numpy()
    if args.assets:
        hit &= old["asset"].isin(args.assets).to_numpy()
    if args.models_given:
        hit &= old["model"].isin(args.models).to_numpy()
    old[~hit.to_numpy()].to_parquet(out_path)
    print(f"{out_path.name}: forgot {int(hit.sum())} of {len(old)} rows "
          f"({old[hit.to_numpy()].groupby('model').size().to_dict()})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, choices=list(MODELS) + POOLED_KINDS)
    ap.add_argument("--horizons", nargs="+", type=int, default=config.HORIZONS)
    ap.add_argument("--target", default="parkinson")
    ap.add_argument("--features", default=None,
                    help="path to a feature table (default: data/processed/features_<target>.parquet)")
    ap.add_argument("--drop", nargs="+", default=[], choices=list(FEATURE_GROUPS),
                    help="feature groups (features.py) the ML models do NOT get; HAR is unchanged")
    ap.add_argument("--assets", nargs="+", default=None, help="only these assets")
    ap.add_argument("--classes", nargs="+", default=None, choices=config.CLASSES,
                    help="only assets of these classes")
    ap.add_argument("--resume", action="store_true",
                    help="keep the predictions already in the output file and skip those assets")
    ap.add_argument("--nn-trials", type=int, default=None,
                    help=f"Optuna trials per search (default config.NN_TRIALS = {config.NN_TRIALS})")
    ap.add_argument("--nn-seeds", type=int, default=None,
                    help=f"networks per ensemble (default config.NN_SEEDS = {config.NN_SEEDS})")
    ap.add_argument("--forget", action="store_true",
                    help="delete the finished runs selected by --classes/--assets/--models from "
                         "the predictions file and stop (then run again with --resume)")
    ap.add_argument("--wide-grid", action="store_true",
                    help="tune Random Forest and LightGBM on their wider grids (models.py "
                         "grid_wide); use with --tag, e.g. --tag wide-stock")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, e.g. 'base' -> predictions_<target>_base.parquet")
    args = ap.parse_args()
    args.models_given = args.models is not None
    args.models = args.models or list(MODELS)

    dropped = {c for g in args.drop for c in FEATURE_GROUPS[g]}
    for cls in MODELS.values():
        if cls is not MODELS["har"] and hasattr(cls, "features"):
            cls.features = [c for c in cls.features if c not in dropped]
    if args.wide_grid:
        for cls in MODELS.values():
            if hasattr(cls, "grid_wide"):
                cls.grid = cls.grid_wide
    name = args.target + (f"_{args.tag}" if args.tag else "")

    path = args.features or config.DATA_PROCESSED / f"features_{args.target}.parquet"
    table = pd.read_parquet(path)
    if args.assets:
        table = table[table["asset"].isin(args.assets)]
    if args.classes:
        table = table[table["asset_class"].isin(args.classes)]

    config.RESULTS.mkdir(exist_ok=True)
    out_path = config.RESULTS / f"predictions_{name}.parquet"
    if args.forget:
        forget(args, out_path)
        return
    classic = [m for m in args.models if m in MODELS]
    all_preds, have = [], set()
    # the main file is only touched when classic models are asked for, so a
    # network job can run next to a classic job of the same target
    if classic and args.resume and out_path.exists():
        old = pd.read_parquet(out_path)
        all_preds.append(old)
        have = set(zip(old["asset"], old["model"], old["h"]))
        print(f"Resuming: {len(have)} asset/model/horizon runs already done")

    def save():
        if all_preds:
            pd.concat(all_preds).to_parquet(out_path)

    for asset, df in table.groupby("asset"):
        todo = [(m, h) for h in args.horizons for m in classic if (asset, m, h) not in have]
        if not todo:
            continue
        cls = "crypto" if df["asset_class"].iloc[0] == "crypto" else "traditional"
        for m, h in todo:
            t0 = time.time()
            p = run_walkforward(df, MODELS[m], h, config.FIRST_TEST_YEAR[cls])
            if p.empty:
                continue
            all_preds.append(p.assign(model=m, h=h))
            print(f"{asset:8s} h={h:2d} {m:9s} {len(p):5d} preds  {time.time()-t0:5.1f}s")
        # save after every asset, so a stopped job keeps its work (see --resume)
        save()

    pooled = [m for m in args.models if m in POOLED_KINDS]
    if pooled:
        run_pooled(args, table, name, pooled)
    if not classic or not all_preds:
        return
    preds = pd.concat(all_preds)
    preds.to_parquet(out_path)
    summ = summarize(preds)
    summ.to_csv(config.RESULTS / f"summary_{name}.csv", index=False)
    print("\nMean QLIKE per model and horizon (lower is better):")
    print(summ.pivot_table(index="model", columns="h", values="qlike").round(4))


if __name__ == "__main__":
    main()