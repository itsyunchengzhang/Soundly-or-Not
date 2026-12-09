"""Our model:  prediction = BT(x) + 0.5 * Huber(x) + 0.5 * SCSN(x)

  BT     boosted decision trees (HistGradientBoosting, absolute-error loss), one per target, on the 79 inputs
  Huber  robust linear regression (Huber loss) that predicts the trees' error
  SCSN   Schedule-Constrained Sleep Network: an MLP anchored on the tree forecast whose output layer encodes
         wake = softmin(natural wake, first event tomorrow - preparation time) and
         TST  = efficiency * (wake - fall-asleep time); quantile heads (10 / 50 / 90%) give the 80% interval
The two corrections learn the trees' errors on OUT-OF-FOLD tree predictions: the training nights (ordered by
participant, then by date) are cut into 10 consecutive blocks and each block is predicted by trees trained on the
other nine.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold

# ---- hyper-parameters (chosen on the validation set) -----------------------------------------
TREES = {
    "tst_min":     dict(learning_rate=0.02, max_leaf_nodes=31, max_depth=3, min_samples_leaf=10, l2_regularization=20.0, max_iter=500, max_features=1.0),
    "onset_min":   dict(learning_rate=0.05, max_leaf_nodes=7, max_depth=5, min_samples_leaf=80, l2_regularization=0.0, max_iter=100, max_features=0.3),
    "offset_min":  dict(learning_rate=0.03, max_leaf_nodes=31, max_depth=5, min_samples_leaf=40, l2_regularization=5.0, max_iter=1000, max_features=0.8),
    "n_awake_all": dict(learning_rate=0.01, max_leaf_nodes=4, max_depth=3, min_samples_leaf=80, l2_regularization=1.0, max_iter=1000, max_features=0.5),
}
OOF_BLOCKS = 10
HUBER_L2 = 30.0
SCSN_HP = dict(hidden=64, dropout=0.2, lr=1e-3, wd=1e-3, tau=0.25, seeds=3)   # tau: soft-min temperature in hours
WEIGHTS = (0.5, 0.5)                                                           # Huber, SCSN
QS = (0.1, 0.5, 0.9)
CONV = np.array([60, 60, 60, 1.0])                                             # minutes -> hours for the network


class Prep:
    """median imputation and standardization, fitted on training rows only"""

    def fit(self, X):
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        Xi = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = Xi.mean(0), Xi.std(0)
        self.sd[self.sd < 1e-8] = 1.0
        return self

    def transform(self, X):
        return (np.where(np.isnan(X), self.med, X) - self.mu) / self.sd


# ---- stage 1: boosted trees -------------------------------------------------------------------
def trees(X, y, tr, p):
    """tree forecast for every row: out-of-fold on the training rows, from all training rows elsewhere"""
    ok = tr[~np.isnan(y[tr])]
    fit_pred = lambda a, b: HistGradientBoostingRegressor(random_state=0, loss="absolute_error", **p).fit(X[a], y[a]).predict(X[b])
    g = fit_pred(ok, np.arange(len(y)))
    for a, b in KFold(OOF_BLOCKS, shuffle=False).split(ok):          # consecutive blocks, no shuffling
        g[ok[b]] = fit_pred(ok[a], ok[b])
    return g


# ---- stage 2a: robust linear correction ------------------------------------------------------
def huber(X, Y, G, tr, te):
    Xs = np.clip(Prep().fit(X[tr]).transform(X), -5, 5)
    out = np.zeros((len(te), 4))
    for j in range(4):
        ok = tr[~np.isnan(Y[tr, j])]
        r = Y[:, j] - G[:, j]
        s = np.mean(np.abs(r[ok]))
        Z = np.c_[Xs, (G[:, j] - G[tr, j].mean()) / G[tr, j].std()]
        out[:, j] = s * HuberRegressor(epsilon=1.35, alpha=HUBER_L2, max_iter=5000).fit(Z[ok], r[ok] / s).predict(Z[te])
    return out


# ---- stage 2b: SCSN ---------------------------------------------------------------------------
class SCSN(nn.Module):
    def __init__(self, d_in, hidden, dropout, scale, tau):
        super().__init__()
        self.scale, self.tau = scale, tau
        self.trunk = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, 4 + 2 + 8)        # 4 deviations, preparation time, efficiency, 4 x 2 interval widths
        nn.init.zeros_(self.head.weight)                 # starts exactly at the tree forecast
        nn.init.zeros_(self.head.bias)

    def forward(self, x, A, first, has_first):
        """A = anchors (tree forecast: TST h, fall-asleep h, wake h, awakenings); first = event time (h after noon)"""
        o = self.head(self.trunk(x))
        _, d_on, d_wake, d_awk, lead_raw, eff_raw = (o[:, i] for i in range(6))
        onset, natural = A[:, 1] + d_on, A[:, 2] + d_wake
        lead = 0.25 + Fn.softplus(lead_raw + 1.0)        # preparation time before the event, at least 15 min
        soft = -self.tau * torch.logsumexp(torch.stack([-natural / self.tau, -(first - lead) / self.tau]), 0)
        wake = torch.where(has_first, soft, natural)     # softmin(natural wake, event - preparation)
        eff0 = torch.clamp(A[:, 0] / torch.clamp(A[:, 2] - A[:, 1], min=1.0), 0.5, 0.99)
        tst = torch.sigmoid(torch.logit(eff0) + eff_raw) * torch.clamp(wake - onset, min=0.5)   # efficiency x window
        med = torch.stack([tst, onset, wake, A[:, 3] + d_awk], 1)
        w = Fn.softplus(o[:, 6:].view(-1, 4, 2) + 1.0) * self.scale[None, :, None]
        return torch.stack([med - w[:, :, 0], med, med + w[:, :, 1]], 2)     # [n, 4 targets, 3 quantiles]


def pinball(pred, y, scale):
    m = ~torch.isnan(y)
    y0 = torch.nan_to_num(y)
    loss = 0
    for k, q in enumerate(QS):
        e = (y0 - pred[:, :, k]) / scale
        loss = loss + (torch.maximum(q * e, (q - 1) * e) * m).sum() / m.sum()
    return loss


def units(Y, G, first, idx):
    fh = first[idx] + 12
    return Y[idx] / CONV, G[idx] / CONV, np.nan_to_num(fh, nan=99.0), ~np.isnan(fh)


def predict(net, X, T, raw=False):
    net.eval()
    with torch.no_grad():
        _, A, f, h = T
        out = net(torch.tensor(X, dtype=torch.float32), torch.tensor(A, dtype=torch.float32),
                  torch.tensor(f, dtype=torch.float32), torch.tensor(h))
    return out if raw else out.numpy()


def fit_net(Xtr, Ttr, Xva, Tva, scale, seed, epochs=None):
    """with Xva: early stopping (patience 40) -> returns the best epoch; else trains for `epochs` epochs"""
    hp = SCSN_HP
    torch.manual_seed(seed)
    net = SCSN(Xtr.shape[1], hp["hidden"], hp["dropout"], scale, hp["tau"])
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    T = [torch.tensor(a, dtype=torch.float32) if a.dtype != bool else torch.tensor(a) for a in Ttr]
    X = torch.tensor(Xtr, dtype=torch.float32)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    for ep in range(epochs or 400):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            b = perm[i:i + 64]
            Y, A, f, h = (t[b] for t in T)
            loss = pinball(net(X[b], A, f, h), Y, scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epochs is None:
            with torch.no_grad():
                v = pinball(predict(net, Xva, Tva, raw=True), torch.tensor(Tva[0], dtype=torch.float32), scale).item()
            if v < best - 1e-4:
                best, best_ep, bad = v, ep + 1, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 40:
                    break
    if epochs is None:
        net.load_state_dict(best_state)
        return net, best_ep
    return net, epochs


def scsn(X, Y, G, first, part, tr, te):
    """returns [n_te, 4, 3] quantiles. Training length: early-stopped on the last 15% (by date, per person) of
    the training rows, then refit on all training rows for proportionally more epochs. Average of 3 seeds."""
    torch.set_num_threads(1)
    scale = torch.tensor(np.nanmean(np.abs(Y[tr] - G[tr]), 0) / CONV, dtype=torch.float32)
    itr, iva = [], []
    for p in np.unique(part[tr]):
        idx = tr[part[tr] == p]
        k = int(len(idx) * 0.85)
        itr.append(idx[:k])
        iva.append(idx[k:])
    itr, iva = np.concatenate(itr), np.concatenate(iva)
    preds = []
    for s in range(SCSN_HP["seeds"]):
        pr = Prep().fit(X[itr])
        _, ep = fit_net(pr.transform(X[itr]), units(Y, G, first, itr), pr.transform(X[iva]), units(Y, G, first, iva), scale, s)
        pr = Prep().fit(X[tr])
        net, _ = fit_net(pr.transform(X[tr]), units(Y, G, first, tr), None, None, scale, s, epochs=max(5, int(round(ep / 0.85))))
        preds.append(predict(net, pr.transform(X[te]), units(Y, G, first, te)))
    P = np.mean(preds, 0) * CONV[None, :, None]
    P.sort(axis=2)
    return P


# ---- full model -------------------------------------------------------------------------------
def fit_predict(X, Y, first, part, tr, te, targets):
    """fit on rows tr, predict rows te. X: 79 inputs, Y: 4 targets (NaN = missing label),
    first: tomorrow's first event (hours after midnight, NaN = none), part: participant of each row."""
    G = np.stack(Parallel(n_jobs=4)(delayed(trees)(X, Y[:, j], tr, TREES[t]) for j, t in enumerate(targets)), 1)
    c_lin = huber(X, Y, G, tr, te)
    S = scsn(X, Y, G, first, part, tr, te)
    gb = G[te]
    final = gb + WEIGHTS[0] * c_lin + WEIGHTS[1] * (S[:, :, 1] - gb)
    return {"trees": gb, "final": final, "lo": final - (S[:, :, 1] - S[:, :, 0]), "hi": final + (S[:, :, 2] - S[:, :, 1])}
