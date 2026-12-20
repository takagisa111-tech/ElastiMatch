"""Heterogeneous graph + hard-constraint candidate set (shared by the simulator and real data).

Nodes: elder (demand) / caregiver (supply) / category (service category)
Relations (bidirectional; reverse relations end with _r):
  needs      elder → category
  has_skill  caregiver → category
  reachable  caregiver <-> elder: geographically reachable (R1) pairs with a K-dim mismatch vector d (e.g. distance/radius, 1-dialect intelligibility, 1-skill coverage)
  served     caregiver <-> elder: historical hires in the training set (split into message / supervision edges during training)
Candidate set (hard constraints R1 and R2): pairs.feasible == True; ranking, negative sampling and dispatch happen only inside it.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch

NODE_TYPES = ["elder", "caregiver", "category"]


@dataclass
class Relation:
    name: str
    src_type: str
    dst_type: str
    src: torch.Tensor
    dst: torch.Tensor
    d: torch.Tensor = None
    elder: torch.Tensor = None


def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


class MatchGraph:
    def __init__(self, data):
        self.data = data
        self.dims = list(data.dims)
        self.K = len(self.dims)
        self.n = dict(elder=data.nE, caregiver=data.nC, category=len(data.cat_x))
        f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.x = dict(elder=f32(zscore(data.elder_x)), caregiver=f32(zscore(data.carer_x)),
                      category=f32(data.cat_x))
        self.is_cold = np.asarray(data.is_cold, bool)
        self.group = np.asarray(data.group)
        inter = data.inter
        self.inter = inter
        self.train_pairs = inter[inter.split == "train"][["elder", "caregiver"]].values
        self.seed_pairs = inter[inter.is_seed][["elder", "caregiver"]].values

        pairs = data.pairs.sort_values(["elder", "caregiver"]).reset_index(drop=True)
        dcols = [f"d_{k}" for k in self.dims]
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long)
        rels = []

        def both(name, e, c, d=None):
            e, c = T(e), T(c)
            dd = None if d is None else f32(d)
            rels.append(Relation(name, "caregiver", "elder", c, e, dd, e))
            rels.append(Relation(name + "_r", "elder", "caregiver", e, c, dd, e))

        both("reachable", pairs.elder.values, pairs.caregiver.values, pairs[dcols].values.clip(0, 1))
        both("served", self.train_pairs[:, 0], self.train_pairs[:, 1])
        nd, sk = data.needs, data.skills
        rels += [Relation("needs", "elder", "category", T(nd[:, 0]), T(nd[:, 1])),
                 Relation("needs_r", "category", "elder", T(nd[:, 1]), T(nd[:, 0])),
                 Relation("has_skill", "caregiver", "category", T(sk[:, 0]), T(sk[:, 1])),
                 Relation("has_skill_r", "category", "caregiver", T(sk[:, 1]), T(sk[:, 0]))]
        self.relations = rels
        self.rel_names = [r.name for r in rels]

        fe = pairs[pairs.feasible].reset_index(drop=True)
        self.cand_e = fe.elder.values.astype(np.int64)
        self.cand_c = fe.caregiver.values.astype(np.int64)
        self.cand_ptr = np.searchsorted(self.cand_e, np.arange(self.n["elder"] + 1))
        self.cand_d = fe[dcols].values.clip(0, 1).astype(np.float32)
        self.cand_key = self.cand_e * self.n["caregiver"] + self.cand_c
        self.t_cand_e = torch.as_tensor(self.cand_e)
        self.t_cand_c = torch.as_tensor(self.cand_c)
        self.t_cand_d = torch.as_tensor(self.cand_d)

    # swap the served edges during training (disjoint message / supervision edges, prevents leakage)
    def set_served(self, pairs):
        e = torch.as_tensor(pairs[:, 0], dtype=torch.long); c = torch.as_tensor(pairs[:, 1], dtype=torch.long)
        for r in self.relations:
            if r.name == "served":
                r.src, r.dst, r.elder = c, e, e
            elif r.name == "served_r":
                r.src, r.dst, r.elder = e, c, e

    def rel(self, name):
        return next(r for r in self.relations if r.name == name)

    def pair_index(self, e, c):
        """(elder, caregiver) -> candidate index; -1 if not a candidate."""
        key = np.asarray(e, np.int64) * self.n["caregiver"] + np.asarray(c, np.int64)
        idx = np.searchsorted(self.cand_key, key)
        idx = np.clip(idx, 0, len(self.cand_key) - 1)
        return np.where(self.cand_key[idx] == key, idx, -1)

    def summary(self):
        return pd.DataFrame([(r.name, r.src_type, r.dst_type, len(r.src)) for r in self.relations],
                            columns=["relation", "src", "dst", "edges"])
