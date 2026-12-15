"""Build every figure (figures/*.pdf) and generated table (tables/*.tex) of the report
from the result files of the repository, so no number is typed by hand.

    python make_assets.py --results ../results          # path to the repo's results/ folder

Only reads the CSV files written by src.analyze and src.economic (commit 84df6a9).
"""
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

matplotlib.use("pdf")
HERE = Path(__file__).resolve().parent
FIG, TAB = HERE / "figures", HERE / "tables"

# ---------------------------------------------------------------- style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BETTER, WORSE, NEUTRAL = "#1757ac", "#c42e2f", "#9c9c9c"
DIVERGING = LinearSegmentedColormap.from_list(
    "bluegrayred", ["#0f4a96", "#519ced", "#b6d5f8", "#efefef", "#f9c4c4", "#ec4647", "#a81f20"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "legend.frameon": False, "axes.titlecolor": INK,
})
COL, FULL = 3.25, 6.75          # column and page width of the two-column layout (inches)

NAMES = {
    "naive": "Naive", "garch": "GARCH", "garch_raw": "GARCH (raw)", "har": "HAR",
    "lasso": "Lasso", "ridge": "Ridge", "rf": "Random forest", "lgbm": "LightGBM",
    "har_pool": "Pooled HAR", "ridge_pool": "Pooled Ridge", "lgbm_pool": "Pooled LightGBM",
    "mlp": "MLP", "lstm": "LSTM", "combo": "Combo (selected)", "combo_all": "Combo (all)",
}
ORDER = ["naive", "garch", "garch_raw", "lasso", "ridge", "rf", "lgbm",
         "har_pool", "ridge_pool", "lgbm_pool", "mlp", "lstm", "combo", "combo_all"]
SHORT = {"naive": "Naive", "garch": "GARCH", "garch_raw": "GARCH\nraw", "lasso": "Lasso",
         "ridge": "Ridge", "rf": "RF", "lgbm": "LGBM", "har_pool": "P-HAR",
         "ridge_pool": "P-Ridge", "lgbm_pool": "P-LGBM", "mlp": "MLP", "lstm": "LSTM",
         "combo": "Combo\nsel.", "combo_all": "Combo\nall"}
CLASSES = ["equity", "stock", "intl", "bond", "commodity", "fx", "crypto", "all"]
CLASS_NAMES = {"equity": "Equity ETFs", "stock": "Dow stocks", "intl": "Intl. indices",
               "bond": "Bonds", "commodity": "Commodities", "fx": "FX", "crypto": "Crypto",
               "all": "All assets"}
TARGET_NAMES = {"garman_klass": "Garman-Klass", "parkinson": "Parkinson",
                "rogers_satchell": "Rogers-Satchell", "yang_zhang": "Yang-Zhang",
                "close_to_close": "Close-to-close"}


def stars(p):
    if pd.isna(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def tex_cell(r, p, best=False, digits=3):
    s = f"{r:.{digits}f}"
    st = stars(p)
    s = f"{s}$^{{{st}}}$" if st else f"{s}\\phantom{{$^{{***}}$}}"
    return f"\\textbf{{{s}}}" if best else s


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- loaders
def load(results: Path):
    R = {}
    for t in TARGET_NAMES:
        for suffix in ("_bc", ""):
            p = results / f"analysis_class_{t}{suffix}.csv"
            if p.exists():
                R[f"class_{t}{suffix}"] = pd.read_csv(p)
    R["year"] = pd.read_csv(results / "analysis_year_garman_klass_bc.csv")
    R["regime"] = pd.read_csv(results / "analysis_regime_garman_klass_bc.csv")
    R["regime_past"] = pd.read_csv(results / "analysis_regime_past_garman_klass_bc.csv")
    R["regime_past_yz"] = pd.read_csv(results / "analysis_regime_past_yang_zhang_bc.csv")
    R["mcs"] = pd.read_csv(results / "mcs_garman_klass_bc.csv")
    R["diag"] = pd.read_csv(results / "diagnostics_garman_klass_bc.csv")
    R["diag_raw"] = pd.read_csv(results / "diagnostics_garman_klass.csv")
    R["econ"] = pd.read_csv(results / "economic_garman_klass_bc.csv")
    R["econ_cls"] = pd.read_csv(results / "economic_class_garman_klass_bc.csv")
    abl = []
    for tag in ["no_past", "no_market", "no_session", "no_asym", "no_measures",
                "no_activity", "no_longmem"]:
        d = pd.read_csv(results / f"compare_garman_klass_bc_vs_garman_klass_{tag}_bc.csv")
        abl.append(d.assign(tag=tag))
    R["abl"] = pd.concat(abl)
    R["tuning"] = {}
    for m in ["ridge_pool", "lgbm_pool", "mlp", "lstm"]:
        for h in (1, 5, 22):
            R["tuning"][(m, h)] = json.load(open(results / "pooled" / f"tuning_garman_klass_{m}_h{h}.json"))
    return R


# ---------------------------------------------------------------- figures
def fig_overall(R):
    """All assets: QLIKE ratio vs HAR per model and horizon; bias-corrected (filled) and raw (open)."""
    bc, raw = R["class_garman_klass_bc"], R["class_garman_klass"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.55), sharey=True)
    models = [m for m in ORDER if m in set(bc["model"])][::-1]
    y = np.arange(len(models))
    for ax, h in zip(axes, (1, 5, 22)):
        b = bc[(bc.asset_class == "all") & (bc.h == h)].set_index("model")
        r = raw[(raw.asset_class == "all") & (raw.h == h)].set_index("model")
        ax.axvline(1, color=INK2, lw=0.8, zorder=1)
        for i, m in enumerate(models):
            rr, p = b.loc[m, "ratio"], b.loc[m, "dm_p"]
            c = NEUTRAL if p >= 0.05 else (BETTER if rr < 1 else WORSE)
            if m in r.index:
                ax.plot([r.loc[m, "ratio"], rr], [i, i], color=GRID, lw=1.2, zorder=1)
                ax.scatter(r.loc[m, "ratio"], i, s=16, facecolor="white", edgecolor=INK2, lw=0.8, zorder=2)
            ax.scatter(rr, i, s=24, color=c, edgecolor="white", lw=0.6, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.7, 1.7)
        ax.set_xticks([0.75, 0.9, 1.0, 1.25, 1.5])
        ax.set_xticklabels(["0.75", "0.9", "1", "1.25", "1.5"])
        ax.minorticks_off()
        ax.set_title(f"h = {h} day{'s' if h > 1 else ''}")
        ax.set_xlabel("QLIKE relative to HAR (log scale)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([NAMES[m] for m in models])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=BETTER, label="better than HAR (DM, 5%)"),
               Line2D([], [], marker="o", ls="", color=WORSE, label="worse than HAR (DM, 5%)"),
               Line2D([], [], marker="o", ls="", color=NEUTRAL, label="not significant"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2,
                      label="without bias correction")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.07))
    save(fig, "overall")


def fig_heatmap(R):
    """Asset class x model, per horizon: bias-corrected QLIKE ratio vs HAR."""
    bc = R["class_garman_klass_bc"]
    models = [m for m in ORDER if m in set(bc["model"])]
    fig, axes = plt.subplots(3, 1, figsize=(FULL, 5.6))
    norm = TwoSlopeNorm(vmin=0.8, vcenter=1.0, vmax=1.25)
    for ax, h in zip(axes, (1, 5, 22)):
        d = bc[bc.h == h]
        M = d.pivot(index="asset_class", columns="model", values="ratio").reindex(index=CLASSES, columns=models)
        P = d.pivot(index="asset_class", columns="model", values="dm_p").reindex(index=CLASSES, columns=models)
        im = ax.imshow(M.clip(0.8, 1.25).to_numpy(), cmap=DIVERGING, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v, p = M.iat[i, j], P.iat[i, j]
                if pd.isna(v):
                    continue
                dark = v < 0.88 or v > 1.15
                ax.text(j, i, f"{v:.2f}" if v < 9.995 else f"{v:.1f}", ha="center", va="center",
                        fontsize=5.6, color="white" if dark else INK,
                        fontweight="bold" if p < 0.05 else "normal")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([SHORT[m] for m in models] if h == 22 else [])
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels([CLASS_NAMES[c] for c in CLASSES])
        ax.axhline(len(CLASSES) - 1.5, color="white", lw=2)
        ax.set_xticks(np.arange(-0.5, len(models)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        ax.set_ylabel(f"h = {h}", color=INK, fontsize=7.5)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01, ticks=[0.8, 0.9, 1.0, 1.1, 1.25])
    cb.set_label("QLIKE relative to HAR (blue = better)")
    cb.outline.set_visible(False)
    save(fig, "heatmap_classes")


def fig_years(R):
    d = R["year"]
    d = d[(d.asset_class == "all") & (d.h == 1)]
    show = ["lstm", "mlp", "ridge_pool", "combo_all", "garch"]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    ax.axhline(1, color=INK2, lw=0.8)
    for k, m in enumerate(show):
        g = d[d.model == m].sort_values("year")
        ax.plot(g.year, g.ratio, color=SERIES[k], lw=1.4, label=NAMES[m])
        sig = g[g.dm_p < 0.05]
        ax.scatter(sig.year, sig.ratio, s=12, color=SERIES[k], zorder=3, edgecolor="white", lw=0.5)
        ns = g[g.dm_p >= 0.05]
        ax.scatter(ns.year, ns.ratio, s=12, facecolor="white", edgecolor=SERIES[k], lw=0.8, zorder=3)
    ax.set_yscale("log")
    ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.25, 1.5])
    ax.set_yticklabels(["0.8", "0.9", "1", "1.1", "1.25", "1.5"])
    ax.minorticks_off()
    ax.set_ylabel("QLIKE relative to HAR")
    ax.set_xlabel("Test year (h = 1, all assets)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "by_year")


def fig_regimes(R):
    show = ["lstm", "mlp", "ridge_pool", "ridge", "lgbm"]
    regs = ["calm", "normal", "turbulent"]
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.9), sharex=True, sharey="row")
    for col, (key, title) in enumerate([("regime", "label from HAR forecast"),
                                        ("regime_past", "label from past volatility")]):
        for row, h in enumerate((1, 5)):
            ax = axes[row, col]
            d = R[key]
            d = d[(d.asset_class == "all") & (d.h == h)]
            ax.axhline(1, color=INK2, lw=0.8)
            for k, m in enumerate(show):
                g = d[d.model == m].set_index("regime").reindex(regs)
                ax.plot(range(3), g.ratio, color=SERIES[k], lw=1.4, marker="o", ms=3.5,
                        label=NAMES[m])
            ax.set_xticks(range(3))
            ax.set_xticklabels(regs, fontsize=6)
            ax.set_xlim(-0.25, 2.25)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"h = {h}: QLIKE vs HAR")
    fig.subplots_adjust(wspace=0.18)
    axes[0, 0].legend(ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.62), columnspacing=0.8,
                      handlelength=1.5)
    save(fig, "regimes")


def fig_ablation(R):
    a = R["abl"]
    a = a[a.asset_class == "all"]
    tags = ["no_past", "no_market", "no_session", "no_asym", "no_measures", "no_activity", "no_longmem"]
    tag_names = {"no_past": "past volatility (HAR)", "no_market": "market (VIX, implied vol, spillover)",
                 "no_session": "session (overnight, weekday)", "no_asym": "asymmetry (falling prices)",
                 "no_measures": "other estimators / RV", "no_activity": "activity (volume, trades)",
                 "no_longmem": "long memory (> 1 month)"}
    cols = [(1, "ridge"), (1, "lgbm"), (1, "ridge_pool"), (1, "lgbm_pool"), (1, "mlp"),
            (5, "ridge"), (5, "lgbm"), (5, "ridge_pool"), (5, "lgbm_pool"),
            (22, "ridge"), (22, "lgbm"), (22, "ridge_pool"), (22, "lgbm_pool")]
    M = np.full((len(tags), len(cols)), np.nan)
    P = np.full_like(M, np.nan)
    for i, t in enumerate(tags):
        for j, (h, m) in enumerate(cols):
            r = a[(a.tag == t) & (a.h == h) & (a.model == m)]
            if len(r):
                M[i, j], P[i, j] = r.ratio.iloc[0], r.dm_p.iloc[0]
    fig, ax = plt.subplots(figsize=(FULL, 2.05))
    norm = TwoSlopeNorm(vmin=0.9, vcenter=1.0, vmax=1.1)
    im = ax.imshow(np.clip(M, 0.9, 1.1), cmap=DIVERGING.reversed(), norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                continue
            dark = abs(M[i, j] - 1) > 0.06
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=5.8,
                    color="white" if dark else INK, fontweight="bold" if P[i, j] < 0.05 else "normal")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{SHORT[m]}" for h, m in cols])
    for x, h in [(2, 1), (6.5, 5), (10.5, 22)]:
        ax.text(x, -0.95, f"h = {h}", ha="center", va="bottom", fontsize=7, color=INK)
    for x in (4.5, 8.5):
        ax.axvline(x, color="white", lw=3)
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([tag_names[t] for t in tags])
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tags)), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=[0.9, 0.95, 1.0, 1.05, 1.1])
    cb.set_label("QLIKE without / with group\n(blue = group helps)")
    cb.outline.set_visible(False)
    save(fig, "ablation")


def fig_economic(R):
    e, c = R["econ"], R["econ_cls"]
    models = [m for m in ORDER if m in set(e["model"])][::-1]
    vov = e.groupby("model").vov_vs_har.mean()
    tick = c[c.asset_class == "all"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.55), sharey=True)
    y = np.arange(len(models))
    for ax, vals, title in [(axes[0], vov, "Volatility targeting:\nvariation of monthly risk"),
                            (axes[1], tick["tick_vs_har"], "1% Value-at-Risk:\ntick loss")]:
        ax.axvline(1, color=INK2, lw=0.8)
        for i, m in enumerate(models):
            v = vals.get(m, np.nan)
            p = tick.loc[m, "dm_p"] if (ax is axes[1] and m in tick.index) else np.nan
            if ax is axes[1]:
                col = NEUTRAL if (pd.isna(p) or p >= 0.05) else (BETTER if v < 1 else WORSE)
            else:
                col = INK2          # no significance test for this measure
            ax.scatter(v, i, s=22, color=col, edgecolor="white", lw=0.6, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("relative to HAR")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([NAMES[m] for m in models])
    save(fig, "economic")


# ---------------------------------------------------------------- tables
def tab_main(R):
    bc, raw, mcs = R["class_garman_klass_bc"], R["class_garman_klass"], R["mcs"]
    allb, allr = bc[bc.asset_class == "all"], raw[raw.asset_class == "all"]
    inset = mcs[(mcs.asset_class == "all") & mcs.in_set]
    lines = []
    har = allb[allb.model == "har"].set_index("h")["qlike"]
    lines.append("HAR (QLIKE) & " + " & ".join(f"{har[h]:.3f}" for h in (1, 5, 22))
                 + f" & {allr[(allr.model == 'har') & (allr.h == 1)].qlike.iloc[0]:.3f}"
                 + " \\\\ \\midrule")
    groups = [["naive", "garch", "garch_raw"], ["lasso", "ridge", "rf", "lgbm"],
              ["har_pool", "ridge_pool", "lgbm_pool", "mlp", "lstm"], ["combo", "combo_all"]]
    for gi, g in enumerate(groups):
        for m in g:
            cells = []
            for h in (1, 5, 22):
                r = allb[(allb.model == m) & (allb.h == h)].iloc[0]
                best = allb[allb.h == h].ratio.min() == r.ratio
                sup = stars(r.dm_p) + ("\\dagger" if ((inset.model == m) & (inset.h == h)).any() else "")
                v = f"{r.ratio:.3f}" + (f"$^{{{sup}}}$" if sup else "")
                cells.append(f"\\textbf{{{v}}}" if best else v)
            r = allr[(allr.model == m) & (allr.h == 1)].iloc[0]
            cells.append(tex_cell(r.ratio, r.dm_p))
            lines.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
        if gi < len(groups) - 1:
            lines.append("\\midrule")
    (TAB / "main.tex").write_text("\n".join(lines) + "\n")


def tab_decomp(R):
    bc = R["class_garman_klass_bc"]
    a = bc[bc.asset_class == "all"]
    steps = [("har", "HAR per asset (benchmark)"), ("har_pool", "+ pooling (pooled HAR)"),
             ("ridge_pool", "+ all inputs (pooled Ridge)"), ("mlp", "+ non-linearity (MLP)"),
             ("lstm", "+ sequence memory (LSTM)")]
    lines = []
    for m, label in steps:
        cells = []
        for h in (1, 5, 22):
            r = a[(a.model == m) & (a.h == h)].iloc[0]
            cells.append("1.000" if m == "har" else tex_cell(r.ratio, r.dm_p))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    (TAB / "decomposition.tex").write_text("\n".join(lines) + "\n")


def tab_robust(R):
    models = ["ridge", "lgbm", "garch", "combo_all", "ridge_pool", "mlp", "lstm"]
    lines = []
    for h in (1, 5, 22):
        lines.append(f"\\multicolumn{{{len(models) + 2}}}{{l}}{{\\emph{{h = {h}}}}} \\\\")
        for t, tn in TARGET_NAMES.items():
            d = R[f"class_{t}_bc"]
            d = d[(d.asset_class == "all") & (d.h == h)].set_index("model")
            n = int(d["assets"].iloc[0])
            cells = []
            for m in models:
                cells.append(tex_cell(d.loc[m, "ratio"], d.loc[m, "dm_p"], digits=3) if m in d.index else "--")
            lines.append(f"{tn} & {n} & " + " & ".join(cells) + " \\\\")
        if h != 22:
            lines.append("\\midrule")
    (TAB / "robust.tex").write_text("\n".join(lines) + "\n")


def tab_economic(R):
    e, c = R["econ"], R["econ_cls"]
    tick = c[c.asset_class == "all"].set_index("model")
    g = e.groupby("model").agg(vov=("vov_vs_har", "mean"), sharpe=("sharpe", "mean"),
                               hit=("hit_rate", "mean"), rej=("kupiec_p", lambda s: int((s < 0.05).sum())))
    models = ["har"] + [m for m in ORDER if m in g.index]
    lines = []
    for m in models:
        r = g.loc[m]
        t = "1.000" if m == "har" else tex_cell(tick.loc[m, "tick_vs_har"], tick.loc[m, "dm_p"])
        lines.append(f"{NAMES[m]} & {r.vov:.3f} & {r.sharpe:.2f} & {100 * r.hit:.2f}\\% & {int(r.rej)} & {t} \\\\")
    (TAB / "economic.tex").write_text("\n".join(lines) + "\n")


def tab_diag(R):
    d = R["diag"]
    models = ["har"] + ORDER
    lines = []
    for m in models:
        cells = []
        for h in (1, 22):
            r = d[(d.model == m) & (d.h == h)]
            if not len(r):
                cells += ["--"] * 3
                continue
            r = r.iloc[0]
            cells += [f"{r.slope:.2f}", f"{r.qlike:.3f}", f"{r.qlike_scaled:.3f}"]
        tv = d[(d.model == m) & (d.h == 1)]
        tv = tv.iloc[0] if len(tv) else None
        tvs = (f"{tv.train_qlike:.3f} / {tv.val_qlike:.3f}" if tv is not None and pd.notna(tv.train_qlike) else "--")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + f" & {tvs} \\\\")
    (TAB / "diagnostics.tex").write_text("\n".join(lines) + "\n")


def tab_classes(R):
    """Appendix: per class and horizon, bias-corrected ratio (selected models)."""
    bc = R["class_garman_klass_bc"]
    models = ["garch", "lasso", "ridge", "rf", "lgbm", "har_pool", "ridge_pool", "lgbm_pool", "mlp", "lstm", "combo_all"]
    lines = []
    for h in (1, 5, 22):
        lines.append(f"\\multicolumn{{{len(models) + 1}}}{{l}}{{\\emph{{h = {h}}}}} \\\\")
        d = bc[bc.h == h]
        for c in CLASSES:
            x = d[d.asset_class == c].set_index("model")
            best = x.loc[[m for m in models if m in x.index], "ratio"].min()
            cells = [tex_cell(x.loc[m, "ratio"], x.loc[m, "dm_p"], x.loc[m, "ratio"] == best, digits=2)
                     for m in models]
            lines.append(f"{CLASS_NAMES[c]} & " + " & ".join(cells) + " \\\\")
        if h != 22:
            lines.append("\\midrule")
    (TAB / "classes.tex").write_text("\n".join(lines) + "\n")


def tab_mcs(R):
    m = R["mcs"]
    s = m[m.in_set]
    lines = []
    for c in CLASSES:
        cells = []
        for h in (1, 5, 22):
            g = s[(s.asset_class == c) & (s.h == h)].sort_values("qlike")
            cells.append(", ".join(("\\textbf{" + NAMES[x] + "}") if b else NAMES[x]
                                   for x, b in zip(g.model, g.best)))
        lines.append(f"{CLASS_NAMES[c]} & " + " & ".join(cells) + " \\\\")
    (TAB / "mcs.tex").write_text("\n".join(lines) + "\n")


def tab_tuning(R):
    """Appendix: the hyperparameters the networks chose, per search year."""
    lines = []
    for m in ["mlp", "lstm"]:
        for h in (1, 5, 22):
            d = R["tuning"][(m, h)]
            for k, v in sorted(d.items(), key=lambda kv: int(kv[0].split("|")[-1])):
                p = v["params"]
                year = k.split("|")[-1]
                arch = f"{p['layers']}$\\times${p['hidden']}" + (f", L={p['seq_len']}" if m == "lstm" else "")
                lines.append(f"{NAMES[m]} & {h} & {year} & {arch} & {p['lr']:.1e} & {p['weight_decay']:.0e} & "
                             f"{p['dropout']:.2f} & {p['batch']} & {p['loss'].upper() if p['loss'] == 'mse' else 'QLIKE'} & "
                             f"{p['asset_emb']} & {'yes' if p['balance'] else 'no'} & {v['epochs']} \\\\")
            if not (m == "lstm" and h == 22):
                lines.append("\\midrule")
    (TAB / "tuning_nn.tex").write_text("\n".join(lines) + "\n")
    rows = []
    for m in ["ridge_pool", "lgbm_pool"]:
        for h in (1, 5, 22):
            d = R["tuning"][(m, h)]
            vals = []
            for k, v in sorted(d.items(), key=lambda kv: int(kv[0].split("|")[-1])):
                p = v["params"]
                vals.append(f"$10^{{{np.log10(p['alpha']):.1f}}}$" if m == "ridge_pool"
                            else f"{p['num_leaves']}/{p['min_child_samples']}/{p['reg_lambda']:g}")
            rows.append(f"{NAMES[m]} & {h} & " + " & ".join(vals) + " \\\\")
    (TAB / "tuning_pooled.tex").write_text("\n".join(rows) + "\n")


def numbers(R):
    """Single numbers quoted in the text, written as LaTeX macros (numbers.tex)."""
    bc = R["class_garman_klass_bc"]
    a = bc[bc.asset_class == "all"].set_index(["model", "h"])
    raw = R["class_garman_klass"]
    ar = raw[raw.asset_class == "all"].set_index(["model", "h"])
    out = {}
    for m in ORDER:
        for h in (1, 5, 22):
            key = f"{m.replace('_', '')}{ {1: 'one', 5: 'five', 22: 'month'}[h] }"
            if (m, h) in a.index:
                out["r" + key] = f"{a.loc[(m, h), 'ratio']:.3f}"
            if (m, h) in ar.index:
                out["raw" + key] = f"{ar.loc[(m, h), 'ratio']:.3f}"
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(out.items())]
    (TAB / "numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    R = load(Path(args.results))
    fig_overall(R); fig_heatmap(R); fig_years(R); fig_regimes(R); fig_ablation(R); fig_economic(R)
    tab_main(R); tab_decomp(R); tab_robust(R); tab_economic(R); tab_diag(R)
    tab_classes(R); tab_mcs(R); tab_tuning(R); numbers(R)
    print("written:", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in TAB.iterdir()))


if __name__ == "__main__":
    main()
