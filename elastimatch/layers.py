"""Graph neural network layers (pure PyTorch, no DGL / PyG).

  ElasticHGATLayer  Elastic HGAT: relation-level GAT + HAN-style semantic attention + multi-scale elastic decay
  HGTLayer          Heterogeneous Graph Transformer (Hu et al., WWW 2020), optional elastic decay
  SimpleHGNLayer    Simple-HGN (Lv et al., KDD 2021): edge-type embeddings + residual attention, optional elastic decay
  RGCNLayer         R-GCN（Schlichtkrull et al., 2018）
  HomoGATLayer      homogeneous GAT
  lightgcn / NGCFLayer  collaborative-filtering graph models (He et al., SIGIR 2020 / Wang et al., SIGIR 2019)

Elastic decay (shared by every attention layer): e~ = e - sum_k beta_{h,k} * lambda_k(elder) * d_k, subtracted before the softmax,
i.e. alpha ∝ exp(e) * exp(-beta*lambda*d). Each attention head has its own beta (learnable, positive).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_TYPES = ["elder", "caregiver", "category"]


def segment_softmax(e, idx, n):
    H = e.shape[1]
    mx = torch.full((n, H), -1e30, dtype=e.dtype).scatter_reduce(
        0, idx[:, None].expand(-1, H), e.detach(), reduce="amax", include_self=True)
    ex = torch.exp(e - mx[idx])
    s = torch.zeros((n, H), dtype=e.dtype).index_add_(0, idx, ex)
    return ex / (s[idx] + 1e-16)


def segment_logsumexp(x, idx, n):
    mx = torch.full((n,), -1e30, dtype=x.dtype).scatter_reduce(0, idx, x.detach(), reduce="amax", include_self=True)
    s = torch.zeros(n, dtype=x.dtype).index_add_(0, idx, torch.exp(x - mx[idx]))
    return torch.log(s + 1e-30) + mx


def aggregate(msg, idx, n):
    """msg: [E,H,dh] -> [n, H*dh] (a flat index_add is ~2x faster than per-head sparse matmul)."""
    E = msg.shape[0]
    return torch.zeros(n, msg.shape[1] * msg.shape[2]).index_add_(0, idx, msg.reshape(E, -1))


class ElasticBias(nn.Module):
    def __init__(self, heads, K, lo=1.0, hi=8.0):
        super().__init__()
        b0 = torch.linspace(lo, hi, heads)[:, None].repeat(1, K)
        self.raw = nn.Parameter(torch.log(torch.expm1(b0)))

    def beta(self):
        return F.softplus(self.raw)        # [H,K]

    def forward(self, lam_e, d):
        return (lam_e * d) @ self.beta().T  # [E,H]


# ======================================================================== Elastic HGAT
class ElasticHGATLayer(nn.Module):
    def __init__(self, rel_names, dim, heads, K, dropout=0.1, elastic=True):
        super().__init__()
        self.dim, self.H, self.dh, self.elastic = dim, heads, dim // heads, elastic
        self.W_src = nn.ModuleDict({n: nn.Linear(dim, dim, bias=False) for n in rel_names})
        self.W_dst = nn.ModuleDict({n: nn.Linear(dim, dim, bias=False) for n in rel_names})
        self.a_l = nn.ParameterDict({n: nn.Parameter(torch.randn(heads, self.dh) * 0.1) for n in rel_names})
        self.a_r = nn.ParameterDict({n: nn.Parameter(torch.randn(heads, self.dh) * 0.1) for n in rel_names})
        self.sem_W = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.sem_q = nn.ParameterDict({t: nn.Parameter(torch.randn(dim) * 0.1) for t in NODE_TYPES})
        self.W_o = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.W_self = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in NODE_TYPES})
        self.ebias = ElasticBias(heads, K)
        self.drop = nn.Dropout(dropout)
        self.attn = {}

    def forward(self, h, g, lam=None, keep=False):
        Z = {t: [] for t in NODE_TYPES}
        for r in g.relations:
            Nd = g.n[r.dst_type]
            hs = self.W_src[r.name](h[r.src_type]).view(-1, self.H, self.dh)
            hd = self.W_dst[r.name](h[r.dst_type]).view(-1, self.H, self.dh)
            e = F.leaky_relu((hd * self.a_l[r.name]).sum(-1)[r.dst] + (hs * self.a_r[r.name]).sum(-1)[r.src], 0.2)
            if self.elastic and lam is not None and r.d is not None:
                e = e - self.ebias(lam[r.elder], r.d)
            a = segment_softmax(e, r.dst, Nd)
            if keep:
                self.attn[r.name] = a.detach()
            Z[r.dst_type].append(aggregate(hs[r.src] * self.drop(a)[..., None], r.dst, Nd))
        new = {}
        for t in NODE_TYPES:
            Zt = torch.stack(Z[t])
            w = torch.softmax((torch.tanh(self.sem_W[t](Zt)) @ self.sem_q[t]).mean(1), 0)
            upd = F.elu(self.W_o[t]((w[:, None, None] * Zt).sum(0)) + self.W_self[t](h[t]))
            new[t] = self.norm[t](h[t] + self.drop(upd))
        return new


# ======================================================================== HGT
class HGTLayer(nn.Module):
    def __init__(self, rel_names, dim, heads, K, dropout=0.1, elastic=False):
        super().__init__()
        self.dim, self.H, self.dh, self.elastic = dim, heads, dim // heads, elastic
        self.Kp = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.Qp = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.Vp = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.A = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.skip = nn.ParameterDict({t: nn.Parameter(torch.zeros(1)) for t in NODE_TYPES})
        eye = torch.eye(self.dh).repeat(heads, 1, 1)
        self.W_att = nn.ParameterDict({n: nn.Parameter(eye.clone()) for n in rel_names})
        self.W_msg = nn.ParameterDict({n: nn.Parameter(eye.clone()) for n in rel_names})
        self.mu = nn.ParameterDict({n: nn.Parameter(torch.ones(heads)) for n in rel_names})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in NODE_TYPES})
        self.ebias = ElasticBias(heads, K)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, g, lam=None, keep=False):
        k = {t: self.Kp[t](h[t]).view(-1, self.H, self.dh) for t in NODE_TYPES}
        q = {t: self.Qp[t](h[t]).view(-1, self.H, self.dh) for t in NODE_TYPES}
        v = {t: self.Vp[t](h[t]).view(-1, self.H, self.dh) for t in NODE_TYPES}
        new = {}
        for t in NODE_TYPES:
            logits, msgs, dsts = [], [], []
            for r in g.relations:
                if r.dst_type != t:
                    continue
                kr = torch.einsum("nhd,hde->nhe", k[r.src_type], self.W_att[r.name])
                att = (kr[r.src] * q[t][r.dst]).sum(-1) * self.mu[r.name] / math.sqrt(self.dh)
                if self.elastic and lam is not None and r.d is not None:
                    att = att - self.ebias(lam[r.elder], r.d)
                logits.append(att)
                msgs.append(torch.einsum("nhd,hde->nhe", v[r.src_type], self.W_msg[r.name])[r.src])
                dsts.append(r.dst)
            if not logits:
                new[t] = h[t]; continue
            dst = torch.cat(dsts)
            a = self.drop(segment_softmax(torch.cat(logits), dst, g.n[t]))
            agg = aggregate(torch.cat(msgs) * a[..., None], dst, g.n[t])
            out = self.A[t](F.gelu(agg))
            s = torch.sigmoid(self.skip[t])
            new[t] = self.norm[t](s * self.drop(out) + (1 - s) * h[t])
        return new


# ======================================================================== unified edge list (homogeneous view)
def unified_edges(g, K):
    off = dict(elder=0, caregiver=g.n["elder"], category=g.n["elder"] + g.n["caregiver"])
    src, dst, et, d, has, el = [], [], [], [], [], []
    for i, r in enumerate(g.relations):
        E = len(r.src)
        src.append(r.src + off[r.src_type]); dst.append(r.dst + off[r.dst_type])
        et.append(torch.full((E,), i, dtype=torch.long))
        if r.d is not None:
            d.append(r.d); has.append(torch.ones(E, dtype=torch.bool)); el.append(r.elder)
        else:
            d.append(torch.zeros(E, K)); has.append(torch.zeros(E, dtype=torch.bool))
            el.append(torch.zeros(E, dtype=torch.long))
    return off, torch.cat(src), torch.cat(dst), torch.cat(et), torch.cat(d), torch.cat(has), torch.cat(el)


class SimpleHGNLayer(nn.Module):
    def __init__(self, n_etypes, dim, heads, K, edge_dim=16, dropout=0.1, res_att=0.05, elastic=False):
        super().__init__()
        self.H, self.dh, self.dim, self.elastic, self.res_att = heads, dim // heads, dim, elastic, res_att
        self.W = nn.Linear(dim, dim, bias=False)
        self.edge_emb = nn.Embedding(n_etypes, edge_dim)
        self.W_r = nn.Linear(edge_dim, heads * edge_dim, bias=False)
        self.a_l = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_r = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_e = nn.Parameter(torch.randn(heads, edge_dim) * 0.1)
        self.W_res = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.ebias = ElasticBias(heads, K)
        self.drop = nn.Dropout(dropout)
        self.edge_dim = edge_dim

    def forward(self, x, E, lam=None, prev_att=None):
        src, dst, et, d, has, el = E
        N = x.shape[0]
        hx = self.W(x).view(N, self.H, self.dh)
        re = self.W_r(self.edge_emb.weight).view(-1, self.H, self.edge_dim)          # [T,H,de]
        e = (hx * self.a_l).sum(-1)[dst] + (hx * self.a_r).sum(-1)[src] + (re * self.a_e).sum(-1)[et]
        e = F.leaky_relu(e, 0.2)
        if self.elastic and lam is not None:
            e = e - self.ebias(lam[el], d) * has[:, None]
        a = segment_softmax(e, dst, N)
        if prev_att is not None:
            a = (1 - self.res_att) * a + self.res_att * prev_att
        out = aggregate(hx[src] * self.drop(a)[..., None], dst, N)
        return self.norm(x + self.drop(F.elu(out + self.W_res(x)))), a.detach()


class RGCNLayer(nn.Module):
    def __init__(self, rel_names, dim, dropout=0.1):
        super().__init__()
        self.W = nn.ModuleDict({n: nn.Linear(dim, dim, bias=False) for n in rel_names})
        self.W_self = nn.ModuleDict({t: nn.Linear(dim, dim) for t in NODE_TYPES})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in NODE_TYPES})
        self.drop = nn.Dropout(dropout)

    def forward(self, h, g, lam=None, keep=False):
        out = {t: self.W_self[t](h[t]) for t in NODE_TYPES}
        for r in g.relations:
            Nd = g.n[r.dst_type]
            deg = torch.zeros(Nd).index_add_(0, r.dst, torch.ones(len(r.dst))).clamp(min=1)
            m = torch.zeros(Nd, h[r.src_type].shape[1]).index_add_(0, r.dst, self.W[r.name](h[r.src_type])[r.src])
            out[r.dst_type] = out[r.dst_type] + m / deg[:, None]
        return {t: self.norm[t](h[t] + self.drop(F.relu(out[t]))) for t in NODE_TYPES}


class HomoGATLayer(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.H, self.dh, self.dim = heads, dim // heads, dim
        self.W = nn.Linear(dim, dim, bias=False)
        self.a_l = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_r = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.W_self = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, E, lam=None, prev_att=None):
        src, dst = E[0], E[1]
        N = x.shape[0]
        hx = self.W(x).view(N, self.H, self.dh)
        a = self.drop(segment_softmax(F.leaky_relu((hx * self.a_l).sum(-1)[dst] + (hx * self.a_r).sum(-1)[src], 0.2), dst, N))
        return self.norm(x + self.drop(F.elu(aggregate(hx[src] * a[..., None], dst, N) + self.W_self(x)))), None


# ======================================================================== collaborative-filtering graph models
def bipartite_norm(e_idx, c_idx, nE, nC):
    de = torch.zeros(nE).index_add_(0, e_idx, torch.ones(len(e_idx))).clamp(min=1)
    dc = torch.zeros(nC).index_add_(0, c_idx, torch.ones(len(c_idx))).clamp(min=1)
    return (de[e_idx] * dc[c_idx]).rsqrt()


def lightgcn(ze, zc, e_idx, c_idx, layers):
    """LightGCN propagation: symmetric-normalised neighbour mean, no transform / activation, layer average."""
    nE, nC = ze.shape[0], zc.shape[0]
    w = bipartite_norm(e_idx, c_idx, nE, nC)[:, None]
    oe, oc = [ze], [zc]
    for _ in range(layers):
        ne = torch.zeros_like(ze).index_add_(0, e_idx, zc[c_idx] * w)
        nc = torch.zeros_like(zc).index_add_(0, c_idx, ze[e_idx] * w)
        ze, zc = ne, nc
        oe.append(ze); oc.append(zc)
    return torch.stack(oe).mean(0), torch.stack(oc).mean(0)


class NGCFLayer(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.W1, self.W2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, ze, zc, e_idx, c_idx, w):
        me = torch.zeros_like(ze).index_add_(0, e_idx, zc[c_idx] * w)
        mc = torch.zeros_like(zc).index_add_(0, c_idx, ze[e_idx] * w)
        ze2 = F.leaky_relu(self.W1(ze + me) + self.W2(me * ze), 0.2)
        zc2 = F.leaky_relu(self.W1(zc + mc) + self.W2(mc * zc), 0.2)
        return self.drop(F.normalize(ze2, dim=-1)), self.drop(F.normalize(zc2, dim=-1))
