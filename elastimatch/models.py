"""Models: one shell whose switches produce every baseline and every ElastiMatch variant.

ElastiMatch score (random utility theory / multinomial logit):
    s(e,c) = ⟨ẑ_e, ẑ_c⟩/τ + b(c) − Σ_k λ_k(e)·φ_k(d_k(e,c))
    lambda(e) = sigmoid(MLP(profile_e) + delta_e)   delta_e: mixed-logit individual deviation (learned from history; 0 for new users)
    phi_k     = linear beta_k*d, or a monotone piecewise-linear spline (learnable shape; larger mismatch never costs less)

Encoders:
    none        input layer only (MF / Wide&Deep / pure elastic logit)
    lightgcn / ngcf   collaborative-filtering graphs (served edges only)
    gat         homogeneous GAT
    rgcn        R-GCN
    hgat        HAN-style relation attention + semantic fusion (optional elastic decay)
    hgt         Heterogeneous Graph Transformer
    simplehgn   Simple-HGN
  dual=True: adds a LightGCN collaborative branch (served edges + caregiver IDs) next to the heterogeneous encoder; the two are summed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (NODE_TYPES, ElasticHGATLayer, HGTLayer, SimpleHGNLayer, RGCNLayer, HomoGATLayer,
                     NGCFLayer, lightgcn, bipartite_norm, unified_edges)

HETERO = {"hgat", "hgt", "rgcn"}
UNIFIED = {"gat", "simplehgn"}
CF = {"lightgcn", "ngcf"}


class InputEncoder(nn.Module):
    def __init__(self, g, dim, elder_id=False, id_dropout=0.0):
        super().__init__()
        self.proj = nn.ModuleDict({t: nn.Linear(g.x[t].shape[1], dim) for t in NODE_TYPES})
        self.emb = nn.ModuleDict({t: nn.Embedding(g.n[t], dim) for t in NODE_TYPES})
        for m in self.emb.values():
            nn.init.normal_(m.weight, std=0.1)
        self.elder_id, self.id_dropout = elder_id, id_dropout
        self.register_buffer("warm", torch.tensor(~g.is_cold, dtype=torch.float32)[:, None])

    def forward(self, g):
        h = {t: self.proj[t](g.x[t]) + (self.emb[t].weight if t != "elder" else 0) for t in NODE_TYPES}
        if self.elder_id:
            ide = self.emb["elder"].weight * self.warm
            if self.training and self.id_dropout > 0:
                ide = ide * (torch.rand(ide.shape[0], 1) > self.id_dropout).float()
            h["elder"] = h["elder"] + ide
        return h


class Elasticity(nn.Module):
    """lambda module. mode: personal / global / none; mixed=True adds an individual deviation delta (mixed logit)."""

    def __init__(self, g, K, hidden=(32, 64), mode="personal", mixed=False):
        super().__init__()
        self.mode, self.mixed, self.K = mode, mixed, K
        fe = g.x["elder"].shape[1]
        if mode == "personal":
            self.net = nn.Sequential(nn.Linear(fe, hidden[0]), nn.ReLU(), nn.Linear(hidden[0], hidden[1]),
                                     nn.ReLU(), nn.Linear(hidden[1], K))
        elif mode == "global":
            self.theta = nn.Parameter(torch.zeros(K))
        if mixed:
            self.delta = nn.Parameter(torch.zeros(g.n["elder"], K))
            self.register_buffer("warm", torch.tensor(~g.is_cold, dtype=torch.float32)[:, None])

    def forward(self, x):
        if self.mode == "none":
            return torch.zeros(x.shape[0], self.K)
        z = self.net(x) if self.mode == "personal" else self.theta.expand(x.shape[0], -1)
        if self.mixed:
            z = z + self.delta * self.warm
        return torch.sigmoid(z)

    def reg(self):
        return (self.delta ** 2).mean() if self.mixed else torch.tensor(0.0)


class Penalty(nn.Module):
    """phi_k(d): linear = beta_k*d; spline = monotone piecewise linear (segment slopes softplus >= 0)."""

    def __init__(self, K, kind="linear", knots=6, init=1.3):
        super().__init__()
        self.kind, self.m = kind, knots
        w0 = torch.log(torch.expm1(torch.tensor(init)))
        if kind == "linear":
            self.raw = nn.Parameter(torch.full((K,), float(w0)))
        else:
            self.raw = nn.Parameter(torch.full((K, knots), float(w0)))
            self.register_buffer("t", torch.linspace(0, 1, knots + 1))

    def forward(self, d):                       # d: [P,K] → [P,K]
        if self.kind == "linear":
            return F.softplus(self.raw) * d
        seg = (d[..., None] - self.t[:-1]).clamp(min=0).minimum(self.t[1:] - self.t[:-1])   # [P,K,m]
        return (seg * F.softplus(self.raw)).sum(-1)

    def curve(self, n=50):
        d = torch.linspace(0, 1, n)[:, None].repeat(1, self.raw.shape[0])
        return d[:, 0], self.forward(d)


class MatchModel(nn.Module):
    def __init__(self, g, mcfg, encoder="hgat", elastic_attn=True, lam_mode="personal", mixed=False,
                 head="utility", penalty="linear", dual=False, tau=0.1):
        super().__init__()
        self.encoder, self.elastic_attn, self.head, self.dual, self.tau = encoder, elastic_attn, head, dual, tau
        D, K = mcfg.hidden, g.K
        elder_id = mcfg.elder_id or encoder in ("none",) or encoder in CF
        self.inp = InputEncoder(g, D, elder_id=elder_id, id_dropout=mcfg.id_dropout if elder_id and encoder != "none" else 0)
        self.lam = Elasticity(g, K, mcfg.lambda_hidden, lam_mode, mixed)
        L, H = mcfg.layers, mcfg.heads
        if encoder == "hgat":
            self.layers = nn.ModuleList([ElasticHGATLayer(g.rel_names, D, H, K, mcfg.dropout, elastic_attn) for _ in range(L)])
        elif encoder == "hgt":
            self.layers = nn.ModuleList([HGTLayer(g.rel_names, D, H, K, mcfg.dropout, elastic_attn) for _ in range(L)])
        elif encoder == "rgcn":
            self.layers = nn.ModuleList([RGCNLayer(g.rel_names, D, mcfg.dropout) for _ in range(L)])
        elif encoder == "simplehgn":
            self.layers = nn.ModuleList([SimpleHGNLayer(len(g.relations), D, H, K, dropout=mcfg.dropout,
                                                        elastic=elastic_attn) for _ in range(L)])
        elif encoder == "gat":
            self.layers = nn.ModuleList([HomoGATLayer(D, H, mcfg.dropout) for _ in range(L)])
        elif encoder == "ngcf":
            self.layers = nn.ModuleList([NGCFLayer(D, mcfg.dropout) for _ in range(L)])
        self.n_layers = L
        if dual:
            self.cf_gate = nn.Parameter(torch.tensor(0.5))
        if head == "utility":
            self.bias = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 1))
            self.pen = Penalty(K, penalty, mcfg.spline_knots)
        elif head == "widedeep":
            fe = g.x["elder"].shape[1]
            self.deep = nn.Sequential(nn.Linear(2 * D + K, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
            self.wide = nn.Linear(K + fe * K, 1)
            self.x_e = g.x["elder"]

    # ---------------------------------------------------------------- encode
    def _cf(self, g, ze, zc):
        r = g.rel("served")
        return lightgcn(ze, zc, r.dst, r.src, self.n_layers)

    def forward(self, g, keep=False):
        h = self.inp(g)
        lam = self.lam(g.x["elder"])
        la = lam if self.elastic_attn else None
        if self.encoder in HETERO:
            outs = [h]
            for layer in self.layers:
                h = layer(h, g, la, keep); outs.append(h)
            h = {t: torch.stack([o[t] for o in outs]).mean(0) for t in NODE_TYPES}
        elif self.encoder in UNIFIED:
            E = unified_edges(g, g.K)
            off = E[0]
            x = torch.cat([h["elder"], h["caregiver"], h["category"]])
            outs, prev = [x], None
            for layer in self.layers:
                x, prev = layer(x, E[1:], la, prev); outs.append(x)
            x = torch.stack(outs).mean(0)
            nE, nC = g.n["elder"], g.n["caregiver"]
            h = dict(elder=x[:nE], caregiver=x[nE:nE + nC], category=x[nE + nC:])
        elif self.encoder == "lightgcn":
            ze, zc = self._cf(g, h["elder"], h["caregiver"])
            h = dict(h, elder=ze, caregiver=zc)
        elif self.encoder == "ngcf":
            r = g.rel("served")
            w = bipartite_norm(r.dst, r.src, g.n["elder"], g.n["caregiver"])[:, None]
            ze, zc = h["elder"], h["caregiver"]
            oe, oc = [ze], [zc]
            for layer in self.layers:
                ze, zc = layer(ze, zc, r.dst, r.src, w); oe.append(ze); oc.append(zc)
            h = dict(h, elder=torch.cat(oe, -1), caregiver=torch.cat(oc, -1))   # NGCF paper: concatenate layers
        if self.dual:
            # CF branch: elders have no ID; their vector = propagation of their past caregivers' IDs (item-based CF, inductive)
            ce, cc = self._cf(g, torch.zeros_like(h["elder"]), self.inp.emb["caregiver"].weight)
            h = dict(h, elder=h["elder"] + self.cf_gate * ce, caregiver=h["caregiver"] + self.cf_gate * cc)
        return h, lam

    # ---------------------------------------------------------------- score
    def score(self, h, lam, e, c, d):
        if self.head == "widedeep":
            ze, zc = h["elder"][e], h["caregiver"][c]
            cross = (self.x_e[e][:, :, None] * d[:, None, :]).flatten(1)
            return (self.deep(torch.cat([ze, zc, d], -1)) + self.wide(torch.cat([d, cross], -1)))[:, 0]
        ze, zc = F.normalize(h["elder"][e], dim=-1), F.normalize(h["caregiver"][c], dim=-1)
        s = (ze * zc).sum(-1) / self.tau
        if self.head == "utility":
            s = s + self.bias(h["caregiver"])[c, 0] - (lam[e] * self.pen(d)).sum(-1)
        return s

    def decompose(self, h, lam, e, c, d):
        """Explainable decomposition: fit, quality, per-dimension penalties."""
        ze, zc = F.normalize(h["elder"][e], dim=-1), F.normalize(h["caregiver"][c], dim=-1)
        fit = (ze * zc).sum(-1) / self.tau
        qual = self.bias(h["caregiver"])[c, 0]
        pen = lam[e] * self.pen(d)
        return fit, qual, pen

    def reg(self):
        return self.lam.reg()
