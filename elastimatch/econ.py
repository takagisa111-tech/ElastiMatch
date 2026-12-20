"""经济学解释：把学到的敏感度换算成"愿意多走多少公里"（Willingness to Travel, WTT）。

效用里距离扣分 = λ_geo·φ_geo(距离/半径)。用平均边际：每公里扣分 ≈ λ_geo·φ_geo(0.5)/(0.5·r)，r 取平均服务半径。
  方言 WTT（km）= λ_dialect·φ_dialect(0.70) / 每公里扣分   —— 0.70 ≈ 官话 vs 粤语 的失配度（互懂度 0.30）
  技能 WTT（km）= λ_service·φ_service(0.50) / 每公里扣分   —— 技能覆盖从 100% 掉到 50%
即："为了让护工说同一种方言 / 技能更全，这位老人愿意多接受多远的距离"。
模拟器有真值（线性惩罚，B 相同可约掉），可以直接检验模型估计得准不准。
"""
import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def willingness_to_travel(model, g, data, r_km=8.0, d_dia=0.70, d_srv=0.50):
    model.eval()
    _, lam = model(g)
    lam = lam.numpy()
    K = g.K
    probe = torch.zeros(3, K)
    probe[0, 0] = 0.5
    probe[1, 1] = d_dia
    probe[2, 2] = d_srv
    phi = model.pen(probe).numpy()            # [3,K]
    per_km = lam[:, 0] * phi[0, 0] / (0.5 * r_km)
    out = pd.DataFrame(dict(wtt_dialect_km=lam[:, 1] * phi[1, 1] / per_km,
                            wtt_service_km=lam[:, 2] * phi[2, 2] / per_km))
    if data.lam_true is not None:
        lt = data.lam_true
        per_km_t = lt[:, 0] / r_km
        out["true_wtt_dialect_km"] = lt[:, 1] * d_dia / per_km_t
        out["true_wtt_service_km"] = lt[:, 2] * d_srv / per_km_t
    if data.elders is not None:
        el = data.elders
        out["disability"] = el.disability.values
        out["age_band"] = pd.cut(el.age.values, [59, 69.99, 79.99, 120], labels=["60-69", "70-79", "80+"])
    return out


def wtt_table(wtt):
    cols = [c for c in wtt.columns if "km" in c]
    return wtt.groupby("disability")[cols].median().round(2)
