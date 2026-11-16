"""Neural networks: a feed-forward net (MLP) and an LSTM, trained on all assets together.

Design choices, and why
-----------------------
Pooled. One network is trained on every asset at once (per walk-forward year),
instead of one per asset. A single asset has only 2,000-8,000 daily rows: far
too few for a network. Pooled there are ~500,000. Volatility behaves alike
across markets (clustering, mean reversion, leverage effect), so the network
can learn that shared behaviour; the asset class is an input, so it can still
treat classes differently.

Comparable across assets. Levels differ a lot (SHY ~ -15, crypto ~ -6 in log
variance). Every log-variance input and the target are therefore taken
relative to the asset's own mean log-variance in the training window (its
"level"), and returns are divided by the asset's typical daily volatility.
Then all inputs are standardised with training statistics only. Missing
inputs (no volume for indices, no VIX for crypto, ...) become 0 plus a 0/1
"missing" indicator, so the network knows the value is absent.

MLP vs LSTM. Both get exactly the same inputs per day. The MLP only sees the
last day (like the other ML models: HAR averages summarise the past). The
LSTM reads the last L days as a sequence (L is tuned: 22, 66 or 132 days), so
it can learn for itself what to remember. The difference between the two is
therefore the value of letting the model look further back.

Linear skip. Each network = a linear model on today's inputs + the network.
The linear part is a pooled HAR-like model, so the network only has to learn
what the linear model misses. That makes a very bad fit unlikely
(underfitting) and the regularisation below keeps the nonlinear part small
when it does not help (overfitting).

Loss. Either QLIKE (the evaluation metric) or MSE on log variance; which one
is a tuned choice.

No fixed hyperparameters. Learning rate, weight decay, dropout, batch size,
width, depth, loss and (LSTM) sequence length are chosen by Optuna (TPE
search with pruning) on a validation period at the END of the training
window, separated from the fitting rows by an h-day gap: the same time-ordered
logic as the other models, never the test year. The number of epochs comes
from early stopping on that period. Hyperparameters are searched again every
NN_RETUNE_EVERY years, the weights are refitted every year.

Ensemble. The final forecast is the mean of NN_SEEDS networks with different
random initialisations, refitted on the full training window for the chosen
number of epochs. Averaging removes the luck of one initialisation; more
seeds is never worse, only slower, so this is a compute budget, not a
hyperparameter.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_GROUPS
from .targets import ESTIMATORS

NN_KINDS = ["mlp", "lstm"]

# Inputs in log-variance units: taken relative to the asset's level.
LOGVAR = ["har_d", "har_w", "har_m", "overnight"] + [f"est_{n}" for n in ESTIMATORS]
# Implied volatility indices (annualised %): converted to daily log variance first.
IMPLIED = ["log_vix", "log_ivol"]
# Inputs that are already relative or scale-free.
RELATIVE = ["rel_volume", "rel_trades", "taker_buy_share",
            "gap_q", "gap_y", "gap_ewm63", "gap_ewm250"]


def _torch():
    import torch
    threads = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    return torch


def _device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ inputs
class Preprocessor:
    """Turns feature-table rows into network inputs, with training statistics only."""

    def __init__(self, dropped_groups=()):
        dropped = {c for g in dropped_groups for c in FEATURE_GROUPS[g]}
        self.logvar = [c for c in LOGVAR if c not in dropped]
        self.implied = [c for c in IMPLIED if c not in dropped]
        self.relative = [c for c in RELATIVE if c not in dropped]
        self.asym = "asym" not in dropped_groups
        self.calendar = "calendar" not in dropped_groups

    def _level(self, df):
        lv = df["asset"].map(self.levels).astype(float)
        return lv.fillna(self.global_level).to_numpy()

    def _raw(self, df):
        """Engineered inputs before scaling (NaN where the input does not exist)."""
        lv = self._level(df)
        cols = {}
        for c in self.logvar:
            if c in df:
                cols[c] = df[c].to_numpy() - lv
        for c in self.implied:
            if c in df:   # log(annualised %) -> daily log variance, relative to the level
                cols[c] = 2 * (df[c].to_numpy() - np.log(100)) - np.log(252) - lv
        for c in self.relative:
            if c in df:
                cols[c] = df[c].to_numpy()
        if self.asym:
            ret_z = np.clip(df["ret"].to_numpy() / np.exp(lv / 2), -10, 10)
            cols["ret_z"] = ret_z
            cols["neg_ret_z"] = np.minimum(ret_z, 0)
            cols["har_d_down"] = (df["har_d"].to_numpy() - lv) * (df["ret"].to_numpy() < 0)
        out = pd.DataFrame(cols, index=df.index)
        if self.calendar:
            for d in range(7):
                out[f"dow_{d}"] = (df["dow"].to_numpy() == d).astype(float)
        for c in config.CLASSES:
            out[f"class_{c}"] = (df["asset_class"].to_numpy() == c).astype(float)
        return out

    def fit(self, train: pd.DataFrame):
        self.levels = train.groupby("asset")["har_d"].mean()
        self.global_level = float(self.levels.mean())
        raw = self._raw(train)
        raw = raw.loc[:, raw.notna().any()]            # inputs that exist in training
        self.columns = list(raw.columns)
        self.mu = raw.mean()
        self.sd = raw.std().replace(0, 1).fillna(1)
        self.missing = [c for c in self.columns if raw[c].isna().any()]
        return self

    def transform(self, df: pd.DataFrame):
        """Returns (X float32 [n, n_inputs], level [n])."""
        raw = self._raw(df).reindex(columns=self.columns)
        z = ((raw - self.mu) / self.sd).clip(-10, 10)
        ind = raw[self.missing].isna().astype(float).add_prefix("missing_")
        x = pd.concat([z.fillna(0.0), ind], axis=1)
        return x.to_numpy(np.float32), self._level(df)


# ----------------------------------------------------------------- network
def _build(kind, n_in, p):
    torch = _torch()
    nn = torch.nn

    class VolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(n_in, 1)     # pooled HAR-like linear part
            if kind == "lstm":
                self.rnn = nn.LSTM(n_in, p["hidden"], num_layers=p["layers"], batch_first=True,
                                   dropout=p["dropout"] if p["layers"] > 1 else 0.0)
                width = p["hidden"]
            else:
                blocks, d = [], n_in
                for _ in range(p["layers"]):
                    blocks += [nn.Linear(d, p["hidden"]), nn.GELU(), nn.Dropout(p["dropout"])]
                    d = p["hidden"]
                self.mlp = nn.Sequential(*blocks)
                width = d
            self.head = nn.Sequential(nn.Dropout(p["dropout"]), nn.Linear(width, 1))

        def forward(self, x):              # x: [batch, days, inputs], last day = today
            today = x[:, -1]
            z = self.rnn(x)[0][:, -1] if kind == "lstm" else self.mlp(today)
            return self.linear(today).squeeze(-1) + self.head(z).squeeze(-1)

    return VolNet()


def _loss(kind):
    torch = _torch()
    if kind == "mse":
        return lambda pred, y: torch.mean((y - pred) ** 2)

    def qlike(pred, y):   # QLIKE on the variance scale, written in log variances
        d = torch.clamp(y - pred, -20, 20)
        return torch.mean(torch.exp(d) - d - 1)
    return qlike


class Data:
    """All rows of the table as tensors, sorted by asset and date."""

    def __init__(self, x, y, start, device):
        torch = _torch()
        self.x = torch.as_tensor(x, device=device)
        self.y = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
        self.start = torch.as_tensor(start, device=device)   # first row of the row's asset
        self.device = device

    def windows(self, idx, seq_len):
        """Inputs of rows idx with their seq_len - 1 previous days of the same asset.

        Only past and current rows: never anything after the forecast day. Rows
        with less history repeat the asset's first day (rare: assets are tested
        only after 500 training days).
        """
        torch = _torch()
        if seq_len == 1:
            return self.x[idx].unsqueeze(1)
        offs = torch.arange(-seq_len + 1, 1, device=self.device)
        w = torch.maximum(idx[:, None] + offs, self.start[idx][:, None])
        return self.x[w]


def _predict(models, data, idx, seq_len, batch=4096):
    torch = _torch()
    out = []
    with torch.no_grad():
        for m in models:
            m.eval()
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            xb = data.windows(b, seq_len)
            out.append(torch.stack([m(xb) for m in models]).mean(0))
    return torch.cat(out).cpu().numpy()


def _qlike_np(y, p):
    d = np.clip(y - p, -20, 20)
    return float(np.mean(np.exp(d) - d - 1))


def train(kind, p, data, fit_idx, seed, val_idx=None, epochs=None, trial=None):
    """Train one network. With val_idx: early stopping, returns the best epoch.

    Returns (model, best_epoch, best_val_qlike).
    """
    torch = _torch()
    torch.manual_seed(seed)
    model = _build(kind, data.x.shape[1], p).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn = _loss(p["loss"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq_len = p.get("seq_len", 1)
    n_epochs = config.NN_MAX_EPOCHS if val_idx is not None else max(1, int(epochs))
    y_val = data.y[val_idx].cpu().numpy() if val_idx is not None else None
    best, best_epoch, best_state, bad = np.inf, 0, None, 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        for _ in range(config.NN_STEPS_PER_EPOCH):
            pick = torch.randint(len(fit_idx), (p["batch"],), generator=gen).to(data.device)
            b = fit_idx[pick]
            loss = loss_fn(model(data.windows(b, seq_len)), data.y[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if val_idx is None:
            continue
        val = _qlike_np(y_val, _predict([model], data, val_idx, seq_len))
        if not np.isfinite(val):
            break
        if val < best - 1e-5:
            best, best_epoch, bad = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if trial is not None:
            import optuna
            trial.report(val, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if bad >= config.NN_PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best


# ------------------------------------------------------------------ tuning
def _sample(trial, kind):
    """The search space. Wide on purpose: the validation period decides."""
    p = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "batch": trial.suggest_categorical("batch", [256, 512, 1024]),
        "loss": trial.suggest_categorical("loss", ["qlike", "mse"]),
    }
    if kind == "mlp":
        p["layers"] = trial.suggest_int("layers", 1, 3)
        p["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128, 256])
        p["seq_len"] = 1
    else:
        p["layers"] = trial.suggest_int("layers", 1, 2)
        p["hidden"] = trial.suggest_categorical("hidden", [16, 32, 64, 128])
        p["seq_len"] = trial.suggest_categorical("seq_len", [22, 66, 132])
    return p


def tune(kind, data, fit_idx, val_idx, n_trials, seed=config.SEED, start_from=None, log=print):
    """Optuna search; start_from = the best settings of the previous search, tried first.
    `seed` drives the search (TPE), the networks themselves start from config.SEED."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    if start_from:
        study.enqueue_trial({k: v for k, v in start_from.items() if k != "seq_len" or kind == "lstm"})

    def objective(trial):
        p = _sample(trial, kind)
        # same initialisation seed as the early-stopping run in run_nn_walkforward,
        # so a resumed run gives exactly the same result as an uninterrupted one
        _, best_epoch, val = train(kind, p, data, fit_idx, config.SEED, val_idx=val_idx, trial=trial)
        trial.set_user_attr("params", p)
        trial.set_user_attr("epochs", best_epoch)
        return val

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    log(f"    tuned {kind}: val QLIKE {best.value:.4f}, {best.user_attrs['epochs']} epochs, "
        f"{len(study.trials)} trials in {time.time() - t0:.0f}s: {best.user_attrs['params']}")
    return best.user_attrs["params"], best.user_attrs["epochs"], best.value


# ------------------------------------------------------------ walk-forward
def _gap_mask(asset_codes, mask, h):
    """Within `mask`, drop the last h rows of every asset (their targets reach past the cut)."""
    rows = np.flatnonzero(mask)
    from_end = pd.Series(asset_codes[rows]).groupby(asset_codes[rows]).cumcount(ascending=False)
    keep = np.zeros_like(mask)
    keep[rows[from_end.to_numpy() >= h]] = True
    return keep


def run_nn_walkforward(table, kind, h, dropped_groups=(), done_years=(), tuning_path=None,
                       on_year=None, n_trials=None, n_seeds=None, log=print):
    """Expanding-window walk-forward for one network type and horizon, pooled over assets.

    Same rules as walkforward.run_walkforward: train on everything before
    1 January of the test year minus an h-day gap per asset; an asset is tested
    from its class's first test year once it has 500 training days.
    on_year(frame) is called after every year (for saving); done_years are skipped.
    """
    n_trials = n_trials or config.NN_TRIALS
    n_seeds = n_seeds or config.NN_SEEDS
    target = f"y_{h}"
    device = _device()
    torch = _torch()

    table = (table.rename_axis("date").reset_index()
                  .sort_values(["asset", "date"], kind="stable").set_index("date"))
    dates = table.index.to_numpy()
    years = table.index.year.to_numpy()
    asset_codes = pd.factorize(table["asset"])[0]
    first_row = pd.Series(np.arange(len(table))).groupby(asset_codes).transform("min").to_numpy()
    has_y = table[target].notna().to_numpy() & table["har_m"].notna().to_numpy()
    first_test = table["asset_class"].map(
        lambda c: config.FIRST_TEST_YEAR["crypto" if c == "crypto" else "traditional"]).to_numpy()

    tuning = {}
    if tuning_path is not None and os.path.exists(tuning_path):
        tuning = json.load(open(tuning_path))
    key = lambda y: f"{kind}|h={h}|{y}"
    first_year = int(first_test.min())

    out = []
    for year in range(first_year, config.LAST_TEST_YEAR + 1):
        if year in done_years:
            continue
        start = np.datetime64(f"{year}-01-01")
        train_mask = _gap_mask(asset_codes, dates < start, h) & has_y
        n_train = pd.Series(train_mask).groupby(asset_codes).transform("sum").to_numpy()
        test_mask = (years == year) & has_y & (first_test <= year) & (n_train >= 500)
        if not test_mask.any():
            continue
        t0 = time.time()

        # inputs with this year's training statistics
        prep = Preprocessor(dropped_groups).fit(table[train_mask])
        x, level = prep.transform(table)
        y = table[target].to_numpy() - level
        data = Data(x, y, first_row, device)

        # validation period: the last NN_VAL_FRAC of the training dates, after an h-day gap
        train_dates = np.unique(dates[train_mask])
        cut = train_dates[int(len(train_dates) * (1 - config.NN_VAL_FRAC))]
        fit_mask = _gap_mask(asset_codes, train_mask & (dates < cut), h) & train_mask
        val_mask = train_mask & (dates >= cut)
        to_idx = lambda m: torch.as_tensor(np.flatnonzero(m), device=device)
        fit_idx, val_idx, all_idx = to_idx(fit_mask), to_idx(val_mask), to_idx(train_mask)

        # hyperparameters: searched every NN_RETUNE_EVERY years (or if none yet)
        tune_years = sorted(int(k.split("|")[-1]) for k in tuning if k.startswith(f"{kind}|h={h}|"))
        due = (year - first_year) % config.NN_RETUNE_EVERY == 0
        tuned_now = False
        if (due and key(year) not in tuning) or not tune_years:
            previous = tuning[key(max(tune_years))]["params"] if tune_years else None
            params, epochs, val = tune(kind, data, fit_idx, val_idx, n_trials,
                                       seed=config.SEED + year + h, start_from=previous, log=log)
            tuning[key(year)] = {"params": params, "epochs": epochs, "val_qlike": val}
            if tuning_path is not None:
                with open(tuning_path, "w") as f:
                    json.dump(tuning, f, indent=1)
            tune_years = sorted(set(tune_years) | {year})
            tuned_now = True
        earlier = [y_ for y_ in tune_years if y_ <= year]
        use = max(earlier) if earlier else min(tune_years)
        params = tuning[key(use)]["params"]

        # epochs for this year's data: early stopping on the validation period
        # (in a tuning year the best trial already did exactly that)
        if not tuned_now:
            _, epochs, val = train(kind, params, data, fit_idx, config.SEED, val_idx=val_idx)
        epochs = max(1, epochs)

        # ensemble: n_seeds networks on the whole training window
        nets = [train(kind, params, data, all_idx, config.SEED + 1 + s, epochs=epochs)[0]
                for s in range(n_seeds)]
        test_idx = to_idx(test_mask)
        pred = _predict(nets, data, test_idx, params.get("seq_len", 1)) + level[test_mask]

        frame = pd.DataFrame({
            "asset": table["asset"].to_numpy()[test_mask],
            "year": year,
            "y_true": table[target].to_numpy()[test_mask],
            "y_pred": pred,
            "params": json.dumps({**params, "epochs": epochs, "tuned_in": use}),
        }, index=table.index[test_mask])
        out.append(frame)
        log(f"{kind:5s} h={h:2d} {year}: {test_mask.sum():6d} preds, {len(nets)} nets x "
            f"{epochs} epochs, val QLIKE {val:.4f}, {time.time() - t0:5.0f}s")
        if on_year is not None:
            on_year(frame)
    return pd.concat(out) if out else pd.DataFrame()