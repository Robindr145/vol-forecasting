"""Main comparison: every model x asset x horizon, walk-forward.

Usage:
    python -m src.run_experiment
    python -m src.run_experiment --models har lgbm --horizons 1 --target garman_klass
    python -m src.run_experiment --drop longmem --tag base   # ablation: ML models without a feature group
    python -m src.run_experiment --classes bond fx           # only some asset classes (or --assets SPY TLT)
    python -m src.run_experiment --resume                    # continue a run that was stopped

The predictions file is written after every asset, so a job that hits its time
limit keeps what it finished; --resume then skips the assets already done.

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
from .walkforward import run_walkforward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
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
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, e.g. 'base' -> predictions_<target>_base.parquet")
    args = ap.parse_args()

    dropped = {c for g in args.drop for c in FEATURE_GROUPS[g]}
    for cls in MODELS.values():
        if cls is not MODELS["har"] and hasattr(cls, "features"):
            cls.features = [c for c in cls.features if c not in dropped]
    name = args.target + (f"_{args.tag}" if args.tag else "")

    path = args.features or config.DATA_PROCESSED / f"features_{args.target}.parquet"
    table = pd.read_parquet(path)
    if args.assets:
        table = table[table["asset"].isin(args.assets)]
    if args.classes:
        table = table[table["asset_class"].isin(args.classes)]

    config.RESULTS.mkdir(exist_ok=True)
    out_path = config.RESULTS / f"predictions_{name}.parquet"
    all_preds, done = [], set()
    if args.resume and out_path.exists():
        old = pd.read_parquet(out_path)
        # an asset counts as done only if every requested model and horizon is there
        wanted = {(m, h) for m in args.models for h in args.horizons}
        for asset, g in old.groupby("asset"):
            if wanted <= set(zip(g["model"], g["h"])):
                done.add(asset)
        all_preds.append(old[old["asset"].isin(done)])   # the rest is redone
        print(f"Resuming: {len(done)} assets already done: {', '.join(sorted(done))}")

    for asset, df in table.groupby("asset"):
        if asset in done:
            continue
        cls = "crypto" if df["asset_class"].iloc[0] == "crypto" else "traditional"
        for h in args.horizons:
            for m in args.models:
                t0 = time.time()
                p = run_walkforward(df, MODELS[m], h, config.FIRST_TEST_YEAR[cls])
                if p.empty:
                    continue
                all_preds.append(p.assign(model=m, h=h))
                print(f"{asset:8s} h={h:2d} {m:6s} {len(p):5d} preds  {time.time()-t0:5.1f}s")
        # save after every asset, so a stopped job keeps its work (see --resume)
        if all_preds:
            pd.concat(all_preds).to_parquet(out_path)

    preds = pd.concat(all_preds)
    preds.to_parquet(out_path)
    summ = summarize(preds)
    summ.to_csv(config.RESULTS / f"summary_{name}.csv", index=False)
    print("\nMean QLIKE per model and horizon (lower is better):")
    print(summ.pivot_table(index="model", columns="h", values="qlike").round(4))


if __name__ == "__main__":
    main()