"""派单（第四阶段）：容量约束 + 双边接单 + 稳定性 + 公平性。

一轮派单：一部分老人同时下单，每位护工容量 1–2。可选策略：
  nearest            最近距离、先到先得（传统做法）
  greedy             按老人侧得分 s 先到先得
  hungarian          只看老人侧：max Σ s
  recip_hungarian    双边：max Σ p̂_accept·(M + s)，即"期望成交价值"
  gale_shapley       延迟接受算法（老人求婚）：老人按 s 排序，护工按接单 logit 排序且不接 p̂<0.5 的单
  recip_fair         双边 + 公平：护工第二个名额的价值打折 γ，避免订单集中在少数热门护工
  oracle             用真实效用与真实接单概率做 recip_hungarian（上界）
评估全部用模拟器真值：成交率（期望值）、老人真实效用、护工接单意愿、工作量基尼系数、阻塞对比例（稳定性）。
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BIG = 1e3


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _rows(g, R):
    return [np.arange(g.cand_ptr[e], g.cand_ptr[e + 1]) for e in R]


def _greedy(g, R, sc, cap):
    out = []
    for e in R:
        lo, hi = g.cand_ptr[e], g.cand_ptr[e + 1]
        for i in lo + np.argsort(-sc[lo:hi]):
            if cap[g.cand_c[i]] > 0:
                cap[g.cand_c[i]] -= 1; out.append(i); break
    return out


def _hungarian(g, R, weight, cap, slot_discount=0.0):
    rows = _rows(g, R)
    if not rows or sum(len(r) for r in rows) == 0:
        return []
    allc = np.unique(np.concatenate([g.cand_c[r] for r in rows]))
    slots_c = np.repeat(allc, cap[allc])
    slot_k = np.concatenate([np.arange(cap[c]) for c in allc])
    col_of = {}
    for j, c in enumerate(slots_c):
        col_of.setdefault(c, []).append(j)
    W = np.full((len(R), len(slots_c)), -BIG * 10)
    pick = np.full(W.shape, -1)
    for i, r in enumerate(rows):
        for j in r:
            cols = col_of[g.cand_c[j]]
            W[i, cols] = weight[j] - slot_discount * slot_k[cols]
            pick[i, cols] = j
    ri, cj = linear_sum_assignment(-W)
    ok = W[ri, cj] > 0
    return pick[ri[ok], cj[ok]].tolist()


def _gale_shapley(g, R, s_elder, s_carer, cap, accept_min=0.0):
    """老人求婚的延迟接受算法（带容量）。护工只接受 s_carer ≥ accept_min 的单。"""
    prefs = {e: list(np.arange(g.cand_ptr[e], g.cand_ptr[e + 1])[np.argsort(-s_elder[g.cand_ptr[e]:g.cand_ptr[e + 1]])])
             for e in R}
    held = {}            # caregiver -> list of cand idx
    free = list(R)
    ptr = {e: 0 for e in R}
    while free:
        e = free.pop()
        while ptr[e] < len(prefs[e]):
            i = prefs[e][ptr[e]]; ptr[e] += 1
            c = g.cand_c[i]
            if s_carer[i] < accept_min:
                continue
            lst = held.setdefault(c, [])
            if len(lst) < cap[c]:
                lst.append(i); e = None; break
            worst = min(lst, key=lambda j: s_carer[j])
            if s_carer[i] > s_carer[worst]:
                lst.remove(worst); lst.append(i)
                free.append(g.cand_e[worst]); e = None; break
        # e 用完偏好表仍未匹配 → 落单
    return [i for lst in held.values() for i in lst]


def _gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def _evaluate(g, data, chosen, R, cap, city_c):
    chosen = np.array(chosen, int)
    U, A = data.U_true, data.acc_true
    p = sigmoid(A[chosen]) if len(chosen) else np.array([])
    load = np.zeros(g.n["caregiver"]); np.add.at(load, g.cand_c[chosen], p)
    # 阻塞对（真实偏好）：老人更想要 c'，且 c' 愿意接（真接单 logit>0），且 c' 有空位或更想要这位老人
    match_of = {g.cand_e[i]: i for i in chosen}
    held = {}
    for i in chosen:
        held.setdefault(g.cand_c[i], []).append(A[i])
    blocked = 0
    for e in R:
        lo, hi = g.cand_ptr[e], g.cand_ptr[e + 1]
        idx = np.arange(lo, hi)
        cur = U[match_of[e]] if e in match_of else -np.inf
        better = idx[(U[idx] > cur) & (A[idx] > 0)]
        for i in better:
            c = g.cand_c[i]; h = held.get(c, [])
            if len(h) < cap[c] or A[i] > min(h):
                blocked += 1; break
    return dict(expected_match_rate=float(p.sum() / len(R)),
                elder_true_utility=float((U[chosen] * p).sum() / max(p.sum(), 1e-9)),
                carer_accept_logit=float((A[chosen] * p).sum() / max(p.sum(), 1e-9)),
                workload_gini=_gini(load[city_c]),
                carers_used=float((load[city_c] > 0).mean()),
                blocking_pair_rate=blocked / len(R))


def dispatch_round(g, data, s_elder, acc_logit_hat, request_ratio=0.6, seed=0, fair_gamma=0.3, methods=None):
    rng = np.random.default_rng(seed)
    nE, nC = g.n["elder"], g.n["caregiver"]
    R_all = np.where(rng.random(nE) < request_ratio)[0]
    cap = rng.choice([1, 2], size=nC, p=[0.6, 0.4])
    group = g.group
    carer_group = data.caregivers.city.values if data.caregivers is not None else None
    p_hat = sigmoid(acc_logit_hat)
    shift = s_elder.min()
    plans = {
        "nearest": lambda R, c: _greedy(g, R, -g.cand_d[:, 0], c.copy()),
        "greedy": lambda R, c: _greedy(g, R, s_elder, c.copy()),
        "hungarian": lambda R, c: _hungarian(g, R, BIG + s_elder - shift, c),
        "recip_hungarian": lambda R, c: _hungarian(g, R, p_hat * (BIG + s_elder - shift), c),
        "gale_shapley": lambda R, c: _gale_shapley(g, R, s_elder, acc_logit_hat, c, 0.0),
        "recip_fair": lambda R, c: _hungarian(g, R, p_hat * (BIG + s_elder - shift), c, slot_discount=fair_gamma * BIG),
        "oracle": lambda R, c: _hungarian(g, R, sigmoid(data.acc_true) * (BIG + data.U_true - data.U_true.min()), c),
    }
    methods = methods or list(plans)
    res = {}
    for name in methods:
        chosen = []
        order = rng.permutation(R_all)
        for gi in np.unique(group[R_all]):
            R = order[group[order] == gi]
            chosen += plans[name](R, cap)
        city_c = np.isin(carer_group, np.unique(group[R_all])) if carer_group is not None else np.ones(nC, bool)
        res[name] = _evaluate(g, data, chosen, R_all, cap, city_c)
    return pd.DataFrame(res).T
