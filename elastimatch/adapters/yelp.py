"""Yelp Open Dataset adapter: proxy validation on real data.

Why it is a valid proxy: the core of elderly-care dispatch is "geographically constrained local-service matching + person-specific distance / category sensitivity".
Yelp health-care and home-service businesses have coordinates and categories, and reviews have timestamps - the structure is the same:
    demand = Yelp user      supply = business (health & medical, home services, local services)
    hire   = review with >= 4 stars (split into train/val/test by time)
    mismatch dims K=2: geo = distance/radius, category = 1 - Jaccard(business categories, user's historical categories)
    hard constraint: distance <= radius_km (rank only reachable businesses)
There is no ground-truth lambda, so it tests ranking quality, not parameter recovery - complementary to the simulator.

Download (accept the terms at yelp.com/dataset, JSON version, ~4GB compressed / ~9GB unpacked):
    put yelp_academic_dataset_business.json / _review.json / _user.json in one folder
    python run.py yelp --yelp-dir ~/Downloads/yelp_dataset
The filtered result is cached to outputs/yelp_cache.pkl on first load.
"""
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

from ..data import MatchData, split_by_time

DEFAULT_CATEGORIES = ["Health & Medical", "Home Services", "Local Services", "Home Health Care", "Senior Centers",
                      "Physical Therapy", "Personal Care Services", "Assisted Living Facilities", "Pharmacy",
                      "Medical Centers", "Rehabilitation Center", "Massage Therapy", "Chiropractors"]


def _haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((np.radians(lon2) - np.radians(lon1)) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _read_jsonl(path, keep=None, fields=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if keep is None or keep(r):
                rows.append({k: r.get(k) for k in fields} if fields else r)
    return rows


def load_yelp(yelp_dir, categories=DEFAULT_CATEGORIES, radius_km=15.0, max_cand=200, min_pos=3,
              star_pos=4, max_users=20000, top_cats=80, seed=0, cache=None):
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    yelp_dir = os.path.expanduser(yelp_dir)
    fn = lambda s: os.path.join(yelp_dir, f"yelp_academic_dataset_{s}.json")
    catset = set(categories)
    biz = pd.DataFrame(_read_jsonl(fn("business"),
                                   keep=lambda r: r.get("categories") and catset & {c.strip() for c in r["categories"].split(",")},
                                   fields=["business_id", "latitude", "longitude", "stars", "review_count", "is_open",
                                           "categories", "state", "city"]))
    bid = set(biz.business_id)
    print(f"[yelp] businesses after filtering: {len(biz)}", flush=True)
    rev = pd.DataFrame(_read_jsonl(fn("review"), keep=lambda r: r["business_id"] in bid,
                                   fields=["user_id", "business_id", "stars", "date"]))
    print(f"[yelp] relevant reviews: {len(rev)}", flush=True)
    pos = rev[rev.stars >= star_pos]
    cnt = pos.groupby("user_id").business_id.nunique()
    users = cnt[cnt >= min_pos].index
    rng = np.random.default_rng(seed)
    if len(users) > max_users:
        users = rng.choice(users, max_users, replace=False)
    uset = set(users)
    pos = pos[pos.user_id.isin(uset)]
    usr = pd.DataFrame(_read_jsonl(fn("user"), keep=lambda r: r["user_id"] in uset,
                                   fields=["user_id", "review_count", "yelping_since", "average_stars", "fans", "useful"]))
    usr = usr.set_index("user_id").loc[list(users)].reset_index()
    uidx = {u: i for i, u in enumerate(usr.user_id)}
    # supply = every relevant business in these users' states (the candidate pool must include unreviewed businesses)
    states = biz.set_index("business_id").loc[pos.business_id.unique()].state.unique()
    biz = biz[biz.state.isin(states)].reset_index(drop=True)
    bidx = {b: i for i, b in enumerate(biz.business_id)}

    pos = pos.assign(elder=pos.user_id.map(uidx), caregiver=pos.business_id.map(bidx),
                     t=pd.to_datetime(pos.date).astype("int64") // 10 ** 9)
    pt = pos.groupby(["elder", "caregiver"]).agg(t=("t", "min"), n_orders=("stars", "size"),
                                                  avg_rating=("stars", "mean")).reset_index()
    nU, nB = len(usr), len(biz)
    inter = split_by_time(pt, np.zeros(nU, bool), seed_min_orders=1, seed_min_rating=5.0)

    # user "home" = median coordinates of training positives (training split only, avoids leakage)
    blat, blon = biz.latitude.values.astype(float), biz.longitude.values.astype(float)
    tr = inter[inter.split == "train"]
    home = tr.groupby("elder").caregiver.apply(lambda v: (np.median(blat[v]), np.median(blon[v])))
    hlat = np.array([home[u][0] for u in range(nU)]); hlon = np.array([home[u][1] for u in range(nU)])
    ustate = biz.state.values[tr.groupby("elder").caregiver.first().reindex(range(nU)).values]

    # categories
    bcat = [[c.strip() for c in s.split(",")] for s in biz.categories]
    allc = pd.Series([c for cs in bcat for c in cs]).value_counts().index[:top_cats]
    cid = {c: i for i, c in enumerate(allc)}
    skills = np.array([(b, cid[c]) for b, cs in enumerate(bcat) for c in cs if c in cid])
    bmat = np.zeros((nB, len(cid)), bool); bmat[skills[:, 0], skills[:, 1]] = True
    umat = np.zeros((nU, len(cid)), bool)
    for u, b in tr[["elder", "caregiver"]].values:
        umat[u] |= bmat[b]
    needs = np.argwhere(umat)

    # candidates: nearest max_cand businesses within R in the same state, plus training positives
    rows = []
    by_state = defaultdict(list)
    for b, s in enumerate(biz.state.values):
        by_state[s].append(b)
    by_state = {s: np.array(v) for s, v in by_state.items()}
    tr_by_u = tr.groupby("elder").caregiver.apply(np.array).to_dict()
    for u in range(nU):
        B = by_state[ustate[u]]
        d = _haversine(hlat[u], hlon[u], blat[B], blon[B])
        ok = np.where(d <= radius_km)[0]
        ok = ok[np.argsort(d[ok])[:max_cand]]
        sel = np.union1d(B[ok], tr_by_u.get(u, []))
        dd = _haversine(hlat[u], hlon[u], blat[sel], blon[sel])
        rows.append(np.stack([np.full(len(sel), u), sel, dd], 1))
    cand = np.concatenate(rows)
    ce, cc, dist = cand[:, 0].astype(int), cand[:, 1].astype(int), cand[:, 2]
    inter_ = (umat[ce] & bmat[cc]).sum(1); union = (umat[ce] | bmat[cc]).sum(1)
    jac = np.where(union > 0, inter_ / np.maximum(union, 1), 0)
    pairs = pd.DataFrame(dict(elder=ce, caregiver=cc, dist_km=dist, d_geo=np.clip(dist / radius_km, 0, 1),
                              d_category=1 - jac, feasible=True))
    years = 2022 - pd.to_datetime(usr.yelping_since).dt.year
    elder_x = np.stack([np.log1p(usr.review_count), years, usr.average_stars, np.log1p(usr.fans), np.log1p(usr.useful)], 1)
    carer_x = np.stack([biz.stars, np.log1p(biz.review_count), biz.is_open], 1).astype(float)
    group = pd.factorize(ustate)[0]
    data = MatchData(elder_x=elder_x, carer_x=carer_x, cat_x=np.ones((len(cid), 1)), needs=needs, skills=skills,
                     pairs=pairs, dims=["geo", "category"], inter=inter, group=group, is_cold=np.zeros(nU, bool),
                     elder_feat_names=["log_reviews", "years", "avg_stars", "log_fans", "log_useful"],
                     carer_feat_names=["stars", "log_reviews", "is_open"],
                     meta=dict(source="yelp", n_users=nU, n_business=nB, n_pos=len(pos),
                               cand_per_user=len(pairs) / nU, test_in_cand=None))
    tt = inter[inter.split == "test"]
    key = set(zip(pairs.elder, pairs.caregiver))
    data.meta["test_in_cand"] = float(np.mean([(e, c) in key for e, c in zip(tt.elder, tt.caregiver)]))
    print(f"[yelp] users {nU}, businesses {nB}, candidate pairs {len(pairs)} ({len(pairs)/nU:.0f}/user), "
          f"test positives inside the candidate set: {data.meta['test_in_cand']:.2%}", flush=True)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pickle.dump(data, open(cache, "wb"))
    return data
