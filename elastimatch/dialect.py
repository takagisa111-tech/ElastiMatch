"""Dialect prior.

- Each province has a dialect *distribution* (e.g. Guangdong = Yue 70% / Hakka 20% / Min 10%); every person's dialect is
  sampled from the distribution of their home province, and compatibility is computed between people's dialects
  (a one-to-one province -> dialect map would never produce cross-province dialects such as Hakka).
- The 7x7 mutual-intelligibility matrix uses approximate values from C.C. Cheng's work on Chinese dialect
  mutual intelligibility (symmetric).
"""
import numpy as np

DIALECTS = ["Mandarin", "Wu", "Yue", "Min", "Xiang", "Gan", "Hakka"]
D_IDX = {d: i for i, d in enumerate(DIALECTS)}

# approximate mutual intelligibility (after C.C. Cheng)
DIALECT_SIM = np.array([
    # Man   Wu    Yue   Min   Xiang Gan   Hakka
    [1.00, 0.45, 0.30, 0.35, 0.55, 0.50, 0.40],  # Mandarin
    [0.45, 1.00, 0.25, 0.25, 0.35, 0.40, 0.30],  # Wu
    [0.30, 0.25, 1.00, 0.35, 0.30, 0.35, 0.50],  # Yue (Cantonese)
    [0.35, 0.25, 0.35, 1.00, 0.30, 0.35, 0.40],  # Min
    [0.55, 0.35, 0.30, 0.30, 1.00, 0.55, 0.45],  # Xiang
    [0.50, 0.40, 0.35, 0.35, 0.55, 1.00, 0.60],  # Gan
    [0.40, 0.30, 0.50, 0.40, 0.45, 0.60, 1.00],  # Hakka
])
assert np.allclose(DIALECT_SIM, DIALECT_SIM.T)

_M = {"Mandarin": 1.0}
# 34 provincial-level regions -> dialect distribution
PROVINCE_DIALECT_DIST = {
    "Beijing": _M, "Tianjin": _M, "Hebei": _M, "Shanxi": _M, "Inner Mongolia": _M, "Liaoning": _M,
    "Jilin": _M, "Heilongjiang": _M, "Shandong": _M, "Henan": _M, "Hubei": _M, "Sichuan": _M,
    "Chongqing": _M, "Guizhou": _M, "Yunnan": _M, "Shaanxi": _M, "Gansu": _M, "Qinghai": _M,
    "Ningxia": _M, "Xinjiang": _M, "Tibet": _M,
    "Anhui": {"Mandarin": 0.85, "Wu": 0.05, "Gan": 0.10},
    "Jiangsu": {"Mandarin": 0.55, "Wu": 0.45},
    "Shanghai": {"Wu": 1.0},
    "Zhejiang": {"Wu": 0.95, "Min": 0.05},
    "Guangdong": {"Yue": 0.70, "Hakka": 0.20, "Min": 0.10},
    "Guangxi": {"Mandarin": 0.45, "Yue": 0.40, "Hakka": 0.15},
    "Hong Kong": {"Yue": 1.0},
    "Macau": {"Yue": 1.0},
    "Fujian": {"Min": 0.85, "Hakka": 0.15},
    "Taiwan": {"Min": 0.80, "Hakka": 0.20},
    "Hainan": {"Min": 0.85, "Mandarin": 0.15},
    "Hunan": {"Xiang": 0.70, "Mandarin": 0.20, "Gan": 0.10},
    "Jiangxi": {"Gan": 0.75, "Hakka": 0.25},
}
PROVINCES = list(PROVINCE_DIALECT_DIST.keys())
assert len(PROVINCES) == 34


def sample_dialect(province: str, rng: np.random.Generator) -> int:
    dist = PROVINCE_DIALECT_DIST[province]
    keys = list(dist.keys())
    p = np.array([dist[k] for k in keys])
    return D_IDX[keys[rng.choice(len(keys), p=p / p.sum())]]


def dialect_similarity(d_a, d_b):
    """d_a, d_b: dialect indices (scalar or array); returns mutual intelligibility in [0, 1]."""
    return DIALECT_SIM[d_a, d_b]
