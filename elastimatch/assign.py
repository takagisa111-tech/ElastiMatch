"""Dispatch (stage 4): capacity constraints + two-sided acceptance + stability + fairness.

One dispatch round: a share of elders request at the same time; each caregiver has capacity 1-2. Strategies:
  nearest            nearest feasible caregiver, first come first served (traditional)
  greedy             first come first served by the elder-side score s
  hungarian          elder side only: max sum s
  recip_hungarian    two-sided: max sum p_accept * (M + s), i.e. "expected value of a completed match"
  gale_shapley       deferred acceptance (elders propose): elders rank by s, caregivers rank by acceptance logit and refuse p<0.5
  recip_fair         two-sided + fairness: a caregiver's second slot is discounted by gamma, spreading orders beyond popular caregivers
  oracle             recip_hungarian with the true utility and true acceptance probability (upper bound)
All metrics use simulator ground truth: expected match rate, elder true utility, caregiver willingness, workload Gini, blocking-pair rate (stability).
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
    """Elder-proposing deferred acceptance with capacities. Caregivers only accept offers with s_carer >= accept_min."""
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
        # e exhausted its list without a match -> unmatched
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
    # blocking pairs (true preferences): the elder prefers c', c' would accept (true logit > 0), and c' has a free slot or prefers this elder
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
