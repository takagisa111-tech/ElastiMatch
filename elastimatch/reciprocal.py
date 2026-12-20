"""Two-sided matching: caregiver acceptance model.

The platform observes the outcome of every dispatch offer (accept / decline). We learn P(caregiver c accepts elder e):
    logit p̂(e,c) = b0 + q·x_c − Σ_j μ_j(c)·f_j(e,c)
    Embeddings from the recommender are NOT used: they were learned from training-set hires, which are exactly the accepted
    training offers, so feeding embedding similarity to the acceptance model would leak the label.
    mu(c) = softplus(MLP(caregiver profile))   <- caregiver-side elasticity: sensitivity to distance, workload, pay and dialect
    f     = [distance/radius, elder disability (workload), low elder income (low pay), 1 - dialect intelligibility]
Baselines: constant (global acceptance rate), logreg (same features, one shared coefficient vector, not personalised).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, log_loss


def offer_features(g, data, e, c):
    idx = g.pair_index(e, c)
    ok = idx >= 0
    d = g.cand_d[np.clip(idx, 0, None)]
    f = np.concatenate([d[:, [0]], data.accept_feat[e], d[:, [1]]], 1).astype(np.float32)
    return f, ok


class AcceptanceModel(nn.Module):
    def __init__(self, g, n_feat, kind="elastic", D=None):
        super().__init__()
        self.kind = kind
        fc = g.x["caregiver"].shape[1]; fe = g.x["elder"].shape[1]
        self.b0 = nn.Parameter(torch.zeros(1))
        if kind == "elastic":
            self.mu = nn.Sequential(nn.Linear(fc, 32), nn.ReLU(), nn.Linear(32, n_feat))
            self.q = nn.Linear(fc, 1)
        elif kind == "logreg":
            self.lin = nn.Linear(n_feat + fc + fe, 1)

    def forward(self, g, h, e, c, f):
        if self.kind == "constant":
            return self.b0.expand(len(e))
        if self.kind == "logreg":
            return self.b0 + self.lin(torch.cat([f, g.x["caregiver"][c], g.x["elder"][e]], -1))[:, 0]
        mu = F.softplus(self.mu(g.x["caregiver"][c]))
        return self.b0 + self.q(g.x["caregiver"][c])[:, 0] - (mu * f).sum(-1)


def fit_acceptance(g, data, h, kind="elastic", steps=600, lr=0.02, seed=0):
    torch.manual_seed(seed)
    h = {t: v.detach() for t, v in h.items()}
    of = data.offers
    tr, te = of[of.split == "train"], of[of.split.isin(["test", "cold_test"])]
    f_tr, ok_tr = offer_features(g, data, tr.elder.values, tr.caregiver.values)
    f_te, ok_te = offer_features(g, data, te.elder.values, te.caregiver.values)
    m = AcceptanceModel(g, f_tr.shape[1], kind, h["caregiver"].shape[1])
    T = lambda a, dt=torch.long: torch.as_tensor(np.asarray(a), dtype=dt)
    e, c, f, y = T(tr.elder.values[ok_tr]), T(tr.caregiver.values[ok_tr]), T(f_tr[ok_tr], torch.float32), T(tr.accepted.values[ok_tr], torch.float32)
    if True:
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
        for _ in range(steps):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(m(g, h, e, c, f), y)
            loss.backward(); opt.step()
    with torch.no_grad():
        p = torch.sigmoid(m(g, h, T(te.elder.values[ok_te]), T(te.caregiver.values[ok_te]), T(f_te[ok_te], torch.float32))).numpy()
    yt = te.accepted.values[ok_te]
    met = dict(auc=float(roc_auc_score(yt, p)) if kind != "constant" else 0.5, logloss=float(log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6))),
               n_test_offers=int(len(yt)))
    return m, met


@torch.no_grad()
def predict_accept_logit(m, g, data, h):
    f, _ = offer_features(g, data, g.cand_e, g.cand_c)
    return m(g, {t: v.detach() for t, v in h.items()}, g.t_cand_e, g.t_cand_c, torch.as_tensor(f)).numpy()
