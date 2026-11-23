"""Neural networks: a feed-forward net (MLP) and an LSTM, trained on all assets together.

Design choices, and why
-----------------------
Pooled. One network is trained on every asset at once (per walk-forward year);
the inputs, the walk-forward and the validation period are those of every
pooled model: see src/pooled.py.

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

Asset-specific part (tuned: off, or an embedding of 4 or 8 numbers per asset).
HAR has its own coefficients per asset; a pooled network only knows the asset
class. With the embedding the network can adjust its forecast per asset. It
starts at zero and is penalised by the weight decay, so it only grows where
it helps on the validation period.

Class weighting (tuned: on or off). The 30 stocks are almost half of all rows,
crypto ~6%. With weighting on, every asset class is drawn equally often during
training, so small classes are not ignored.

No fixed hyperparameters. Learning rate, weight decay, dropout, batch size,
width, depth, loss, the two choices above and (LSTM) sequence length are chosen by Optuna (TPE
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
import os
import time

import numpy as np

from . import config
from .pooled import qlike_np


def _torch():
    import torch
    threads = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    return torch


def _device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------- network
def _build(kind, n_in, n_assets, p):
    torch = _torch()
    nn = torch.nn
    emb = int(p.get("asset_emb", 0))

    class VolNet(nn.Module):
        def __init__(self):
            super().__init__()
            if emb:
                self.emb = nn.Embedding(n_assets, emb)
                nn.init.zeros_(self.emb.weight)       # no asset-specific part at the start
            self.linear = nn.Linear(n_in + emb, 1)     # pooled HAR-like linear part
            if kind == "lstm":
                self.rnn = nn.LSTM(n_in, p["hidden"], num_layers=p["layers"], batch_first=True,
                                   dropout=p["dropout"] if p["layers"] > 1 else 0.0)
                width = p["hidden"] + emb
            else:
                blocks, d = [], n_in + emb
                for _ in range(p["layers"]):
                    blocks += [nn.Linear(d, p["hidden"]), nn.GELU(), nn.Dropout(p["dropout"])]
                    d = p["hidden"]
                self.mlp = nn.Sequential(*blocks)
                width = d
            self.head = nn.Sequential(nn.Dropout(p["dropout"]), nn.Linear(width, 1))

        def forward(self, x, asset):       # x: [batch, days, inputs], last day = today
            today = x[:, -1]
            if emb:
                e = self.emb(asset)
                today = torch.cat([today, e], dim=1)
            if kind == "lstm":
                z = self.rnn(x)[0][:, -1]
                z = torch.cat([z, e], dim=1) if emb else z
            else:
                z = self.mlp(today)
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

    def __init__(self, yr, device):
        torch = _torch()
        self.x = torch.as_tensor(yr.x, device=device)
        self.y = torch.as_tensor(np.nan_to_num(yr.y), dtype=torch.float32, device=device)
        self.asset = torch.as_tensor(yr.asset, dtype=torch.long, device=device)
        self.start = torch.as_tensor(yr.first_row, device=device)   # first row of the row's asset
        self.klass = yr.klass
        self.n_assets = int(yr.asset.max()) + 1
        self.device = device

    def idx(self, mask_or_rows):
        torch = _torch()
        rows = np.flatnonzero(mask_or_rows) if mask_or_rows.dtype == bool else mask_or_rows
        return torch.as_tensor(rows, device=self.device)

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
            xb, ab = data.windows(b, seq_len), data.asset[b]
            out.append(torch.stack([m(xb, ab) for m in models]).mean(0))
    return torch.cat(out).cpu().numpy()


def train(kind, p, data, fit_idx, seed, val_idx=None, epochs=None, trial=None):
    """Train one network. With val_idx: early stopping, returns the best epoch.

    Returns (model, best_epoch, best_val_qlike).
    """
    torch = _torch()
    torch.manual_seed(seed)
    model = _build(kind, data.x.shape[1], data.n_assets, p).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn = _loss(p["loss"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq_len = p.get("seq_len", 1)
    n_epochs = config.NN_MAX_EPOCHS if val_idx is not None else max(1, int(epochs))
    y_val = data.y[val_idx].cpu().numpy() if val_idx is not None else None
    best, best_epoch, best_state, bad = np.inf, 0, None, 0
    steps, batch = config.NN_STEPS_PER_EPOCH, p["batch"]
    weights = None
    if p.get("balance"):      # every asset class equally often
        k = data.klass[fit_idx.cpu().numpy()]
        weights = torch.as_tensor(1.0 / np.bincount(k)[k], dtype=torch.float32)

    for epoch in range(1, n_epochs + 1):
        model.train()
        if weights is None:
            picks = torch.randint(len(fit_idx), (steps, batch), generator=gen)
        else:
            picks = torch.multinomial(weights, steps * batch, replacement=True,
                                      generator=gen).view(steps, batch)
        picks = picks.to(data.device)
        for s in range(steps):
            b = fit_idx[picks[s]]
            loss = loss_fn(model(data.windows(b, seq_len), data.asset[b]), data.y[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if val_idx is None:
            continue
        val = qlike_np(y_val, _predict([model], data, val_idx, seq_len))
        if not np.isfinite(val):
            break
        if val < best - 1e-5:
            best, best_epoch, bad = val, epoch, 0
            best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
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
        "asset_emb": trial.suggest_categorical("asset_emb", [0, 4, 8]),
        "balance": trial.suggest_categorical("balance", [False, True]),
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


def tune(kind, data, fit_idx, val_idx, n_trials, seed=config.SEED, start_from=None):
    """Optuna search; start_from = the best settings of the previous search, tried first.
    `seed` drives the search (TPE), the networks themselves start from config.SEED."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        # no pruning in the first 12 epochs (600 mini-batches): too early to judge
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=12),
    )
    if start_from:
        study.enqueue_trial({k: v for k, v in start_from.items() if k != "seq_len" or kind == "lstm"})

    def objective(trial):
        p = _sample(trial, kind)
        # same initialisation seed as the early-stopping run in fit_year, so a
        # resumed run gives exactly the same result as an uninterrupted one
        _, best_epoch, val = train(kind, p, data, fit_idx, config.SEED, val_idx=val_idx, trial=trial)
        trial.set_user_attr("params", p)
        trial.set_user_attr("epochs", best_epoch)
        return val

    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    return best.user_attrs["params"], best.user_attrs["epochs"], best.value, len(study.trials)


# ------------------------------------------------------- one walk-forward year
def fit_year(kind, yr, params, previous, n_trials, n_seeds, log):
    """Called by pooled.run_pooled_walkforward. params=None: search first.

    Returns (forecast for the test rows, params, info, predict(rows))."""
    data = Data(yr, _device())
    fit_idx, val_idx, all_idx = data.idx(yr.fit), data.idx(yr.val), data.idx(yr.train)
    info = {}
    if params is None:
        t0 = time.time()
        params, epochs, val, n = tune(kind, data, fit_idx, val_idx, n_trials,
                                      seed=config.SEED + yr.year + yr.h, start_from=previous)
        info["search"] = f"{n} trials in {time.time() - t0:.0f}s"
    else:   # epochs for this year's data: early stopping on the validation period
        _, epochs, val = train(kind, params, data, fit_idx, config.SEED, val_idx=val_idx)
    epochs = max(1, epochs)
    # ensemble: n_seeds networks on the whole training window
    nets = [train(kind, params, data, all_idx, config.SEED + 1 + s, epochs=epochs)[0]
            for s in range(n_seeds)]
    seq_len = params.get("seq_len", 1)
    predict = lambda rows: _predict(nets, data, data.idx(np.asarray(rows)), seq_len)
    info.update(val_qlike=float(val), epochs=int(epochs), nets=len(nets))
    return predict(np.flatnonzero(yr.test)), params, info, predict
