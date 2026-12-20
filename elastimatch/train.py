"""Training and evaluation.

Losses (combinable):
  choice  choice-set likelihood: L = -log softmax_{feasible candidates}(s)[chosen]; hard rules shrink the set to a few dozen, so it is exact
  bpr     BPR with two-stage negative sampling: random negatives during warm-up, then 50% hard negatives; negatives come from feasible candidates
  anchor  seed anchors: mean(1 - cos(z_e, z_c))
  cl      contrastive regulariser (SimGCL / XSimGCL idea): two noisy views of the final embeddings; InfoNCE pulls views of the same node
          together and pushes different nodes apart, spreading embeddings on the unit sphere and preventing collapse on sparse data
  mixed   L2 on the mixed-logit individual deviation delta
Leakage guard: each epoch the training positives are split in half - one half are served message edges, the other half supervision targets.
"""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F

from .layers import segment_logsumexp


def _cl_loss(z, idx, eps, temp):
    z = z[idx]
    n1 = F.normalize(torch.rand_like(z), dim=-1) * torch.sign(z) * eps
    n2 = F.normalize(torch.rand_like(z), dim=-1) * torch.sign(z) * eps
    v1, v2 = F.normalize(z + n1, dim=-1), F.normalize(z + n2, dim=-1)
    logits = v1 @ v2.T / temp
    return F.cross_entropy(logits, torch.arange(len(idx)))


class Trainer:
    def __init__(self, model, g, tcfg, mcfg=None, loss="choice", anchor=True, cl=False, verbose=False,
                 sup_ratio=0.5):
        self.m, self.g, self.c = model, g, tcfg
        self.loss_type, self.anchor, self.cl, self.verbose = loss, anchor, cl, verbose
        self.mixed_l2 = mcfg.mixed_l2 if mcfg is not None else 1e-3
        self.sup_ratio = sup_ratio
        torch.manual_seed(tcfg.seed); np.random.seed(tcfg.seed)
        self.rng = np.random.default_rng(tcfg.seed)
        tr = g.train_pairs
        pos_idx = g.pair_index(tr[:, 0], tr[:, 1])
        assert (pos_idx >= 0).all(), "training positives must be feasible candidates"
        self.pos_idx = torch.as_tensor(pos_idx)
        self.pos_e = torch.as_tensor(tr[:, 0], dtype=torch.long)
        is_pos = np.zeros(len(g.cand_e), bool); is_pos[pos_idx] = True
        self.is_pos_np, self.is_pos = is_pos, torch.as_tensor(is_pos)
        self.seed_e = torch.as_tensor(g.seed_pairs[:, 0], dtype=torch.long)
        self.seed_c = torch.as_tensor(g.seed_pairs[:, 1], dtype=torch.long)
        self.opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
        self.history = []

    def _neg(self, n_per, scores=None, hard=False):
        e = self.pos_e.numpy().repeat(n_per)
        lo, hi = self.g.cand_ptr[e], self.g.cand_ptr[e + 1]
        if not hard:
            idx = lo + (self.rng.random(len(e)) * (hi - lo)).astype(int)
        else:
            pool = lo[:, None] + (self.rng.random((len(e), self.c.hard_pool)) * (hi - lo)[:, None]).astype(int)
            sc = scores[pool].copy(); sc[self.is_pos_np[pool]] = -np.inf
            idx = pool[np.arange(len(e)), sc.argmax(1)]
        return torch.as_tensor(idx), torch.as_tensor(~self.is_pos_np[idx])

    def step_loss(self, epoch):
        g = self.g
        sup = torch.ones(len(self.pos_idx), dtype=torch.bool)
        uses_graph = self.m.encoder != "none" or self.m.dual
        if uses_graph:
            sup = torch.as_tensor(self.rng.random(len(self.pos_idx)) < self.sup_ratio)
            g.set_served(g.train_pairs[~sup.numpy()])
        h, lam = self.m(g)
        g.set_served(g.train_pairs)
        s = self.m.score(h, lam, g.t_cand_e, g.t_cand_c, g.t_cand_d)
        parts = {}
        if self.loss_type == "choice":
            neg = ~self.is_pos
            lse = segment_logsumexp(s[neg], g.t_cand_e[neg], g.n["elder"])
            sp = s[self.pos_idx]
            main = ((torch.logaddexp(lse[self.pos_e], sp) - sp) * sup).sum() / sup.sum()
        else:
            n = self.c.n_neg
            P = len(self.pos_idx)
            if epoch < self.c.warmup_epochs:
                ni, ok = self._neg(n); rep = torch.arange(P).repeat_interleave(n)
            else:
                nh = int(round(n * self.c.hard_ratio))
                a, oa = self._neg(n - nh); b, ob = self._neg(nh, s.detach().numpy(), hard=True)
                ni, ok = torch.cat([a, b]), torch.cat([oa, ob])
                rep = torch.cat([torch.arange(P).repeat_interleave(n - nh), torch.arange(P).repeat_interleave(nh)])
            w = ok & sup[rep]
            main = (-F.logsigmoid(s[self.pos_idx][rep] - s[ni]) * w).sum() / w.sum().clamp(min=1)
        loss = main; parts["main"] = main.item()
        if self.anchor and len(self.seed_e):
            la = (1 - (F.normalize(h["elder"][self.seed_e], dim=-1) * F.normalize(h["caregiver"][self.seed_c], dim=-1)).sum(-1)).mean()
            loss = loss + self.c.anchor_alpha * la; parts["anchor"] = la.item()
        if self.cl:
            ie = torch.as_tensor(self.rng.choice(g.n["elder"], min(self.c.cl_batch, g.n["elder"]), replace=False))
            ic = torch.as_tensor(self.rng.choice(g.n["caregiver"], min(self.c.cl_batch, g.n["caregiver"]), replace=False))
            lc = _cl_loss(h["elder"], ie, self.c.cl_eps, self.c.cl_temp) + _cl_loss(h["caregiver"], ic, self.c.cl_eps, self.c.cl_temp)
            loss = loss + self.c.cl_alpha * lc; parts["cl"] = lc.item()
        r = self.m.reg()
        if r.requires_grad:
            loss = loss + self.mixed_l2 * r * g.n["elder"] / max(1, len(self.pos_idx))
        return loss, parts

    def fit(self):
        best, best_state, bad = -1, None, 0
        t0 = time.time()
        for ep in range(self.c.epochs):
            self.m.train(); self.opt.zero_grad()
            loss, parts = self.step_loss(ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.m.parameters(), 5.0)
            self.opt.step()
            rec = dict(epoch=ep + 1, **parts)
            if (ep + 1) % self.c.eval_every == 0:
                met = evaluate(self.m, self.g, "val", ("train",), self.c.topk)
                rec.update({f"val_{k}": v for k, v in met.items()})
                if met["recall"] > best + 1e-4:
                    best, best_state, bad = met["recall"], copy.deepcopy(self.m.state_dict()), 0
                else:
                    bad += 1
                if self.verbose:
                    print(f"  ep {ep+1:3d} {parts} val R@10 {met['recall']:.4f} ({time.time()-t0:.0f}s)", flush=True)
                if bad >= self.c.patience:
                    self.history.append(rec); break
            self.history.append(rec)
        if best_state is not None:
            self.m.load_state_dict(best_state)
        self.train_sec = time.time() - t0
        return self


@torch.no_grad()
def candidate_scores(model, g, h=None, lam=None):
    model.eval()
    if h is None:
        h, lam = model(g)
    return model.score(h, lam, g.t_cand_e, g.t_cand_c, g.t_cand_d).numpy(), h, lam


def rank_metrics(g, scores, split, exclude=("train",), k=10):
    inter = g.inter
    nC = g.n["caregiver"]
    target = inter[inter.split == split]
    if len(target) == 0:
        return dict(recall=float("nan"), ndcg=float("nan"), hit=float("nan"), mrr=float("nan"), n_users=0)
    ex = inter[inter.split.isin(exclude)]
    ex_key = ex.elder.values.astype(np.int64) * nC + ex.caregiver.values
    users = np.unique(target.elder.values)
    keep = np.isin(g.cand_e, users) & ~np.isin(g.cand_key, ex_key)
    e, sc, kk = g.cand_e[keep], scores[keep], g.cand_key[keep]
    order = np.lexsort((-sc, e))
    e, kk = e[order], kk[order]
    rank = np.arange(len(e)) - np.searchsorted(e, e, side="left")
    t_key = target.elder.values.astype(np.int64) * nC + target.caregiver.values
    is_rel = np.isin(kk, t_key)
    rel = is_rel & (rank < k)
    npos = target.groupby("elder").size().reindex(users).values
    hits = np.bincount(e[rel], minlength=g.n["elder"])[users]
    dcg = np.bincount(e[rel], weights=1 / np.log2(rank[rel] + 2), minlength=g.n["elder"])[users]
    idcg = np.array([np.sum(1 / np.log2(np.arange(min(p, k)) + 2)) for p in npos])
    first = np.full(g.n["elder"], np.inf)
    np.minimum.at(first, e[is_rel], rank[is_rel])
    mrr = np.where(np.isfinite(first[users]), 1 / (first[users] + 1), 0)
    return dict(recall=float(np.mean(hits / npos)), ndcg=float(np.mean(dcg / idcg)),
                hit=float(np.mean(hits > 0)), mrr=float(np.mean(mrr)), n_users=int(len(users)))


def evaluate(model, g, split, exclude=("train",), k=10, scores=None):
    if scores is None:
        scores, _, _ = candidate_scores(model, g)
    return rank_metrics(g, scores, split, exclude, k)
