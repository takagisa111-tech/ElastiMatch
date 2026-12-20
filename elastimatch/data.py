"""统一数据格式 MatchData：模拟器和真实数据适配器（如 Yelp）都输出这个结构，下游代码完全共用。

必备字段
  elder_x       [nE, fe]  需求方画像（会被标准化；也是 λ-MLP 的输入）
  carer_x       [nC, fc]  供给方画像
  cat_x         [nCat, 1] 服务类目特征
  needs         [*, 2]    (需求方, 类目)
  skills        [*, 2]    (供给方, 类目)
  pairs         DataFrame elder, caregiver, d_<dim>..., feasible   —— 地理可达(R1)的全部候选对
  dims          失配维度名，如 ["geo", "dialect", "service"]
  inter         DataFrame elder, caregiver, split(train/val/test/cold_test), n_orders, avg_rating, is_seed
  group         [nE]      分组（城市），冷启动只在同组种子里找近邻
  is_cold       [nE]
可选（只有模拟器有，用来做"上帝视角"的验证）
  lam_true      [nE, K]   真值需求敏感度
  U_true        与 feasible 候选对对齐的真实效用
  acc_true      与 feasible 候选对对齐的真实接单 logit（双边）
  offers        DataFrame elder, caregiver, accepted, split
  accept_feat   [nE, fa]  护工接单时会考虑的老人侧因素（工作量、收入）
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
    elders: pd.DataFrame = None        # 原始表（可选，供分析/接口展示）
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
    """按时间（雇佣顺序）切分"需求方–供给方对"：最后一个 → test，倒数第二个 → val，其余 → train。

    pair_table 需含 elder, caregiver, t（先后顺序）, n_orders, avg_rating。
    冷启动需求方的全部记录 → cold_test，训练时完全不可见。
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
