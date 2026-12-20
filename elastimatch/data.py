"""Unified data format MatchData: the simulator and real-data adapters (e.g. Yelp) all produce it; downstream code is shared.

Required fields
  elder_x       [nE, fe]  demand-side profile (standardised; also the input of the lambda-MLP)
  carer_x       [nC, fc]  supply-side profile
  cat_x         [nCat, 1] service-category features
  needs         [*, 2]    (demand side, category)
  skills        [*, 2]    (supply side, category)
  pairs         DataFrame elder, caregiver, d_<dim>..., feasible   -- all geographically reachable (R1) candidate pairs
  dims          mismatch dimension names, e.g. ["geo", "dialect", "service"]
  inter         DataFrame elder, caregiver, split(train/val/test/cold_test), n_orders, avg_rating, is_seed
  group         [nE]      group (city); cold-start neighbours are searched within the same group
  is_cold       [nE]
Optional (simulator only; ground truth used for validation)
  lam_true      [nE, K]   true demand sensitivities
  U_true        true utility, aligned with the feasible candidate pairs
  acc_true      true acceptance logit, aligned with the feasible candidate pairs (two-sided)
  offers        DataFrame elder, caregiver, accepted, split
  accept_feat   [nE, fa]  elder-side factors a caregiver weighs when accepting (workload, income)
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class MatchData:
    elder_x: np.ndarray
    carer_x: np.ndarray
    cat_x: np.ndarray
    needs: np.ndarray
    skills: np.ndarray
    pairs: pd.DataFrame
    dims: list
    inter: pd.DataFrame
    group: np.ndarray
    is_cold: np.ndarray
    elder_feat_names: list = field(default_factory=list)
    carer_feat_names: list = field(default_factory=list)
    lam_true: np.ndarray = None
    U_true: np.ndarray = None
    acc_true: np.ndarray = None
    offers: pd.DataFrame = None
    accept_feat: np.ndarray = None
    elders: pd.DataFrame = None        # raw tables (optional, for analysis / the API)
    caregivers: pd.DataFrame = None
    categories: pd.DataFrame = None
    meta: dict = field(default_factory=dict)

    @property
    def nE(self):
        return len(self.elder_x)

    @property
    def nC(self):
        return len(self.carer_x)

    @property
    def K(self):
        return len(self.dims)


def split_by_time(pair_table: pd.DataFrame, is_cold: np.ndarray, seed_min_orders=4, seed_min_rating=4.8):
    """Split demand-supply pairs by time (hiring order): last -> test, second to last -> val, the rest -> train.

    pair_table needs elder, caregiver, t (order), n_orders, avg_rating.
    All records of cold-start users -> cold_test, invisible during training.
    """
    p = pair_table.sort_values(["elder", "t"]).reset_index(drop=True)
    p["is_cold"] = is_cold[p.elder.values]
    p["rank_from_last"] = p.groupby("elder").t.rank(ascending=False, method="first").astype(int)
    p["n_pairs"] = p.groupby("elder").t.transform("size")
    split = np.full(len(p), "train", dtype=object)
    warm = ~p.is_cold.values
    split[warm & (p.n_pairs.values >= 2) & (p.rank_from_last.values == 1)] = "test"
    split[warm & (p.n_pairs.values >= 3) & (p.rank_from_last.values == 2)] = "val"
    split[~warm] = "cold_test"
    p["split"] = split
    p["is_seed"] = (p.split == "train") & (p.n_orders >= seed_min_orders) & (p.avg_rating >= seed_min_rating)
    return p
