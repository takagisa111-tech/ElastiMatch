"""Elderly-care matching simulator (v2).

Design:
1. Calibration (calibrated=True)
   - Age structure: per China's 7th census, ages 60-69 are 55.83% of the 60+ population and 80+ about 13.6%.
   - Disability: per the CHARLS / CLHLS literature, ADL disability among people 60+ is about 26% and rises with age.
     A general elderly population is drawn first, then platform users are sampled with weights rising in disability
     (more disabled people need home care more), so platform users are a biased subsample, not a random one.
2. Two-sided: a caregiver accepts an offer with probability sigmoid(acc_logit). Caregivers have their own sensitivities mu:
   distance (older caregivers care more), workload (less experienced caregivers avoid severely disabled elders), and pay.
   After a decline the elder picks the next caregiver, up to max_offers times. All offers (including declines) are logged.
3. Misspecification scenarios (scenario), see config.SCENARIOS: does the new model win only because it shares the simulator's functional form?
"""
import numpy as np
import pandas as pd

from .config import SimConfig
from .data import MatchData, split_by_time
from .dialect import PROVINCES, sample_dialect, dialect_similarity

CITIES = [  # city, province, lat, lon, weight
    ("Shanghai", "Shanghai", 31.23, 121.47, 1.3), ("Beijing", "Beijing", 39.90, 116.40, 1.3),
    ("Guangzhou", "Guangdong", 23.13, 113.26, 1.1), ("Shenzhen", "Guangdong", 22.54, 114.06, 0.9),
    ("Chengdu", "Sichuan", 30.57, 104.07, 1.0), ("Hangzhou", "Zhejiang", 30.27, 120.16, 0.9),
    ("Wuhan", "Hubei", 30.59, 114.31, 0.9), ("Changsha", "Hunan", 28.23, 112.94, 0.8),
    ("Nanchang", "Jiangxi", 28.68, 115.86, 0.7), ("Fuzhou", "Fujian", 26.07, 119.30, 0.7),
]
LABOR_SOURCE = {"Anhui": 3, "Henan": 3, "Sichuan": 3, "Hunan": 2, "Jiangxi": 2, "Guangxi": 2, "Guizhou": 2, "Hubei": 1.5,
                "Hebei": 1, "Gansu": 1, "Chongqing": 1.5, "Jiangsu": 1, "Shandong": 1, "Guangdong": 1, "Fujian": 0.8}
CATEGORY_NAMES = [
    ["Errands", "Walking companion", "Companionship chat", "Housekeeping", "Meal delivery"],
    ["Bathing assistance", "Laundry", "Hospital escort", "Haircut & nail care", "Medication reminders"],
    ["Toileting assistance", "Feeding assistance", "Daily-living care", "Rehab exercise", "ADL training"],
    ["BP & glucose monitoring", "Pressure-ulcer prevention", "Tube care assistance", "Dementia care", "Chronic disease management"],
    ["Nasogastric feeding", "Urinary catheter care", "Wound dressing", "Physiotherapy", "Post-operative care"],
    ["Hospice care", "Sputum suction", "Total care (severe disability)", "Stoma care", "Tracheostomy care"],
]
RIGID_SEVERITY = 3
DIMS = ["geo", "dialect", "service"]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((np.radians(lon2) - np.radians(lon1)) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _jitter(lat, lon, km, n, rng):
    return lat + rng.normal(0, km, n) / 111.0, lon + rng.normal(0, km, n) / (111.0 * np.cos(np.radians(lat)))


# ---------------------------------------------------------------- elder profiles
def sample_elder_profiles(n, cfg, rng):
    if not cfg.calibrated:   # uncalibrated: age U(60,95), disability / income independent uniform
        return rng.uniform(60, 95, n), rng.integers(0, 6, n), rng.integers(1, 6, n)
    pool = n * 6
    band = rng.choice(3, pool, p=[0.5583, 0.3057, 0.1360])          # 7th census: 60-69 / 70-79 / 80+
    lo, hi = np.array([60, 70, 80])[band], np.array([70, 80, 96])[band]
    age = rng.uniform(lo, hi)
    p_any = sigmoid(-2.2 + 0.09 * (age - 60))                         # overall disability ~26%, rising with age
    any_d = rng.random(pool) < p_any
    heavy = np.clip(rng.normal(1.6 + 0.05 * (age - 60), 1.1), 1, 5)   # older -> more severe
    dis = np.where(any_d, np.round(heavy), 0).astype(int)
    w = 0.3 + dis                                                     # selection bias of platform users
    idx = rng.choice(pool, n, replace=False, p=w / w.sum())
    inc = rng.choice(np.arange(1, 6), n, p=[0.25, 0.30, 0.25, 0.13, 0.07])
    return age[idx], dis[idx], inc


def true_sensitivity(age, dis, inc, cfg, rng):
    n = len(age)
    if cfg.scenario == "hidden_lambda":
        return sigmoid(rng.normal(0, 1.2, (n, 3)))
    a, d, i = (age - 75) / 10.0, dis - 2.5, inc - 3.0
    noise = rng.normal(0, 0.35, (n, 3))
    return np.stack([
        sigmoid(-0.3 + 0.75 * d + 0.35 * a - 0.30 * i + noise[:, 0]),
        sigmoid(-0.3 + 0.90 * a + 0.20 * d - 0.10 * i + noise[:, 1]),
        sigmoid(-0.2 + 0.95 * d + 0.25 * i + noise[:, 2])], 1)


def true_penalty(lam, mis, sim, age, dis, scenario):
    """Mismatch penalty in the true utility (the model never sees this functional form)."""
    dg, dd, ds = mis[:, 0], mis[:, 1], mis[:, 2]
    lg, ld, ls = lam[:, 0], lam[:, 1], lam[:, 2]
    if scenario == "nonlinear":
        return (lg * (1.6 * dg ** 3 + 0.8 * (dg > 0.7)) + ld * (1.0 * (sim < 0.5) + 0.2 * dd)
                + ls * 0.9 * np.sqrt(ds))
    if scenario == "interaction":
        cog = (age >= 80) | (dis >= 4)
        return lg * dg + ld * dd * np.where(cog, 1.6, 0.1) + ls * ds + 1.5 * lg * ls * dg * ds
    return lg * dg + ld * dd + ls * ds


def simulate(cfg: SimConfig = SimConfig()) -> MatchData:
    rng = np.random.default_rng(cfg.seed)
    city_w = np.array([c[4] for c in CITIES]); city_w /= city_w.sum()

    cats = pd.DataFrame([dict(cat_id=6 * 0 + k, name=n, severity=s) for s, names in enumerate(CATEGORY_NAMES)
                         for k, n in enumerate(names)])
    cats["cat_id"] = np.arange(len(cats))
    cat_sev = cats.severity.values

    # ---------------- elders
    nE = cfg.n_elders
    e_city = rng.choice(len(CITIES), nE, p=city_w)
    age, dis, inc = sample_elder_profiles(nE, cfg, rng)
    e_prov = np.array([CITIES[c][1] if rng.random() < cfg.elder_local_ratio
                       else PROVINCES[rng.integers(len(PROVINCES))] for c in e_city])
    e_dia = np.array([sample_dialect(p, rng) for p in e_prov])
    e_lat, e_lon = _jitter(np.array([CITIES[c][2] for c in e_city]), np.array([CITIES[c][3] for c in e_city]),
                           cfg.elder_spread_km, nE, rng)
    lam_true = true_sensitivity(age, dis, inc, cfg, rng)

    needs = []
    for e in range(nE):
        allowed = np.where(cat_sev <= dis[e])[0]
        k = min(rng.integers(1, 5), len(allowed))
        w = np.exp(0.8 * (cat_sev[allowed] - dis[e]))
        chosen = set(rng.choice(allowed, k, replace=False, p=w / w.sum()).tolist())
        if dis[e] >= RIGID_SEVERITY and rng.random() < 0.8:
            chosen.add(int(rng.choice(np.where(cat_sev == dis[e])[0])))
        needs += [(e, c) for c in sorted(chosen)]
    needs = np.array(needs)
    need_max = np.zeros(nE, int); np.maximum.at(need_max, needs[:, 0], cat_sev[needs[:, 1]])

    # ---------------- caregivers
    nC = cfg.n_caregivers
    c_city = rng.choice(len(CITIES), nC, p=city_w)
    c_age = rng.uniform(20, 55, nC)
    exp_y = np.clip(np.round(rng.uniform(1, 15, nC) * np.clip((c_age - 18) / 25, 0.2, 1)), 1, 15).astype(int)
    cert = np.clip(np.round(exp_y / 3 + rng.normal(0.5, 1.0, nC)), 0, 5).astype(int)
    radius = rng.uniform(*cfg.radius_range, nC)
    src_p = np.array(list(LABOR_SOURCE.values()), float); src_p /= src_p.sum()
    src_n = list(LABOR_SOURCE)
    c_prov = np.array([CITIES[c][1] if rng.random() < cfg.caregiver_local_ratio
                       else src_n[rng.choice(len(src_n), p=src_p)] for c in c_city])
    c_dia = np.array([sample_dialect(p, rng) for p in c_prov])
    c_lat, c_lon = _jitter(np.array([CITIES[c][2] for c in c_city]), np.array([CITIES[c][3] for c in c_city]),
                           cfg.carer_spread_km, nC, rng)
    quality = 0.06 * (exp_y - 8) + 0.08 * (cert - 2.5) + rng.normal(0, 0.30, nC)
    # caregiver-side true sensitivities (two-sided): distance / workload / pay
    mu_true = np.stack([sigmoid(-0.5 + 0.06 * (c_age - 37) + rng.normal(0, 0.3, nC)),
                        sigmoid(0.3 - 0.25 * (exp_y - 8) + rng.normal(0, 0.3, nC)),
                        sigmoid(rng.normal(0, 0.8, nC))], 1)

    skills = []
    for c in range(nC):
        allowed = np.where(cat_sev <= cert[c])[0]
        k = min(rng.integers(3, 9), len(allowed))
        w = np.exp(0.3 * (cat_sev[allowed] - cert[c]))
        skills += [(c, s) for s in sorted(rng.choice(allowed, k, replace=False, p=w / w.sum()))]
    skills = np.array(skills)

    # ---------------- candidate pairs (R1: geographically reachable)
    cand = []
    for ci in range(len(CITIES)):
        E = np.where(e_city == ci)[0]; C = np.where(c_city == ci)[0]
        d = haversine_km(e_lat[E][:, None], e_lon[E][:, None], c_lat[C][None], c_lon[C][None])
        ei, cj = np.nonzero(d <= radius[C][None])
        cand.append(np.stack([E[ei], C[cj], d[ei, cj]], 1))
    cand = np.concatenate(cand); cand = cand[np.lexsort((cand[:, 1], cand[:, 0]))]
    ce, cc, dist = cand[:, 0].astype(int), cand[:, 1].astype(int), cand[:, 2]
    need_mat = np.zeros((nE, len(cats)), bool); need_mat[needs[:, 0], needs[:, 1]] = True
    skill_mat = np.zeros((nC, len(cats)), bool); skill_mat[skills[:, 0], skills[:, 1]] = True
    wsev = 1.0 + cat_sev
    cover = ((need_mat[ce] & skill_mat[cc]) * wsev).sum(1) / (need_mat[ce] * wsev).sum(1)
    sim = dialect_similarity(e_dia[ce], c_dia[cc])
    rigid_ok = (need_max[ce] < RIGID_SEVERITY) | (cert[cc] >= need_max[ce])
    pairs = pd.DataFrame(dict(elder=ce, caregiver=cc, dist_km=dist, sim=sim, coverage=cover,
                              d_geo=np.clip(dist / radius[cc], 0, 1), d_dialect=1 - sim, d_service=1 - cover,
                              feasible=rigid_ok))

    # ---------------- true utility and acceptance
    fe = pairs[pairs.feasible].reset_index(drop=True)
    fe_e, fe_c = fe.elder.values, fe.caregiver.values
    mis = fe[["d_geo", "d_dialect", "d_service"]].values
    taste_e = rng.normal(0, 1, (nE, cfg.taste_dim)) / np.sqrt(cfg.taste_dim)
    taste_c = rng.normal(0, 1, (nC, cfg.taste_dim))
    U = (quality[fe_c] + cfg.taste_scale * (taste_e[fe_e] * taste_c[fe_c]).sum(1)
         - cfg.choice_beta * true_penalty(lam_true[fe_e], mis, fe.sim.values, age[fe_e], dis[fe_e], cfg.scenario))
    load, lowpay = dis / 5.0, (5 - inc) / 4.0
    acc = (cfg.accept_bias - 0.5 * quality[fe_c] + 0.6 * fe.sim.values
           - 2.5 * (mu_true[fe_c, 0] * fe.d_geo.values + mu_true[fe_c, 1] * load[fe_e] + mu_true[fe_c, 2] * lowpay[fe_e])
           + rng.normal(0, 0.3, len(fe)))
    if not cfg.two_sided:
        acc = np.full(len(fe), 20.0)
    u_mu, u_sd = U.mean(), U.std()

    is_cold = np.zeros(nE, bool)
    is_cold[rng.choice(nE, int(cfg.cold_ratio * nE), replace=False)] = True

    start = np.searchsorted(fe_e, np.arange(nE)); end = np.searchsorted(fe_e, np.arange(nE), side="right")
    order_rows, offer_rows = [], []
    p_acc = sigmoid(acc)
    for e in range(nE):
        s, t = start[e], end[e]
        if t - s < 3:
            continue
        idx = np.arange(s, t)
        n_ep = min(1 + rng.poisson(cfg.mean_episodes), t - s - 1)
        used = np.zeros(t - s, bool)
        for ep in range(n_ep):
            hired = None
            for _ in range(cfg.max_offers):
                g = U[idx] + cfg.choice_noise * rng.gumbel(0, 1, len(idx)); g[used] = -np.inf
                if np.isinf(g.max()):
                    break
                j = int(np.argmax(g)); used[j] = True
                ok = rng.random() < p_acc[idx[j]]
                offer_rows.append((e, int(fe_c[idx[j]]), ep, int(ok)))
                if ok:
                    hired = j; break
            if hired is None:
                continue
            sat = (U[idx[hired]] - u_mu) / u_sd
            base = 1 + 4 * sigmoid(1.6 * sat + 1.2)
            n_ord = 1 + rng.poisson(max(0.0, 6.0 * (base - 4.55)))
            for k in range(n_ord):
                order_rows.append((e, int(fe_c[idx[hired]]), ep, k, round(float(np.clip(base + rng.normal(0, 0.12), 1, 5)), 2)))
    orders = pd.DataFrame(order_rows, columns=["elder", "caregiver", "episode", "seq", "rating"])
    offers = pd.DataFrame(offer_rows, columns=["elder", "caregiver", "episode", "accepted"])

    pt = (orders.groupby(["elder", "caregiver"]).agg(t=("episode", "first"), n_orders=("seq", "size"),
                                                     avg_rating=("rating", "mean")).reset_index())
    inter = split_by_time(pt, is_cold, cfg.seed_min_orders, cfg.seed_min_rating)
    # offers inherit the split of their episode (declined offers go to the same split)
    ep_split = inter.set_index(["elder", "t"]).split
    key = list(zip(offers.elder, offers.episode))
    offers["split"] = [ep_split.get(k, "cold_test" if is_cold[k[0]] else "train") for k in key]

    elders = pd.DataFrame(dict(elder_id=np.arange(nE), age=age.round(1), disability=dis, income=inc,
                               province=e_prov, dialect=e_dia, city=e_city, lat=e_lat, lon=e_lon,
                               need_max_severity=need_max, is_cold=is_cold,
                               lam_geo_true=lam_true[:, 0], lam_dialect_true=lam_true[:, 1],
                               lam_service_true=lam_true[:, 2]))
    caregivers = pd.DataFrame(dict(caregiver_id=np.arange(nC), age=c_age.round(1), radius_km=radius,
                                   experience=exp_y, cert_level=cert, province=c_prov, dialect=c_dia,
                                   city=c_city, lat=c_lat, lon=c_lon, quality=quality,
                                   mu_geo_true=mu_true[:, 0], mu_load_true=mu_true[:, 1], mu_pay_true=mu_true[:, 2]))
    pairs = pairs.rename(columns={})
    return MatchData(
        elder_x=elders[["age", "disability", "income"]].values.astype(float),
        carer_x=caregivers[["age", "radius_km", "experience", "cert_level"]].values.astype(float),
        cat_x=cats[["severity"]].values / 5.0, needs=needs, skills=skills,
        pairs=pairs, dims=list(DIMS), inter=inter, group=e_city, is_cold=is_cold,
        elder_feat_names=["age", "disability", "income"],
        carer_feat_names=["age", "radius_km", "experience", "cert_level"],
        lam_true=lam_true, U_true=U, acc_true=acc, offers=offers,
        accept_feat=np.stack([load, lowpay], 1),
        elders=elders, caregivers=caregivers, categories=cats,
        meta=dict(source="simulator", scenario=cfg.scenario, n_orders=len(orders),
                  accept_rate=float(offers.accepted.mean()) if len(offers) else 1.0))
