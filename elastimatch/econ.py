"""Economic interpretation: convert learned sensitivities into "willingness to travel" (WTT, km).

Distance penalty = lambda_geo * phi_geo(dist/radius). Average marginal cost per km ≈ lambda_geo * phi_geo(0.5) / (0.5 r), r = mean service radius.
  dialect WTT (km) = lambda_dialect * phi_dialect(0.70) / cost per km   -- 0.70 ≈ Mandarin vs Cantonese mismatch (intelligibility 0.30)
  skill WTT (km)   = lambda_service * phi_service(0.50) / cost per km   -- skill coverage dropping from 100% to 50%
i.e. "how much extra distance this elder would accept for a caregiver who speaks the same dialect / has the full skill set".
The simulator has the ground truth (linear penalty; the common scale B cancels), so the estimate can be checked directly.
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
