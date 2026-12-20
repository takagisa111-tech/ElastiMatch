"""冷启动：归纳式（新算法自带） / 种子近邻逆距离加权（seed IDW） / 二者融合。
种子 IDW：画像先标准化再算距离；只在同组（同城）种子里找近邻。
"""
import numpy as np
import torch
import torch.nn.functional as F

from .train import candidate_scores, rank_metrics


def seed_idw_prior(g, h, k=5, same_group=True, eps=1e-3):
    cold = np.where(g.is_cold)[0]
    feat = g.x["elder"].numpy()
    se, sc = g.seed_pairs[:, 0], g.seed_pairs[:, 1]
    zc = F.normalize(h["caregiver"], dim=-1).numpy()
    prior = np.zeros((len(cold), zc.shape[1]), np.float32)
    for i, e in enumerate(cold):
        pool = np.where(g.group[se] == g.group[e])[0] if same_group else np.arange(len(se))
        if len(pool) < k:
            pool = np.arange(len(se))
        dist = np.linalg.norm(feat[se[pool]] - feat[e], axis=1)
        o = np.argsort(dist)[:k]
        w = 1.0 / (dist[o] + eps)
        prior[i] = (w[:, None] * zc[sc[pool[o]]]).sum(0) / w.sum()
    return cold, torch.tensor(prior)


@torch.no_grad()
def evaluate_cold_start(model, g, k=10, gamma=1.0):
    model.eval()
    h, lam = model(g)
    s, _, _ = candidate_scores(model, g, h, lam)
    out = {"inductive": rank_metrics(g, s, "cold_test", (), k)}
    if len(g.seed_pairs) == 0 or not g.is_cold.any() or h["elder"].shape[1] != h["caregiver"].shape[1]:
        return out
    cold, prior = seed_idw_prior(g, h)
    for name in ["seed_idw", "blend"]:
        h2 = {t: v.clone() for t, v in h.items()}
        h2["elder"][cold] = prior if name == "seed_idw" else \
            F.normalize(h["elder"][cold], dim=-1) + gamma * F.normalize(prior, dim=-1)
        s2, _, _ = candidate_scores(model, g, h2, lam)
        out[name] = rank_metrics(g, s2, "cold_test", (), k)
    return out
