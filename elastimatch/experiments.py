"""Experiment registry + multi-process runner.

Three suites:
  bench    main comparison: classic baselines, graph CF, heterogeneous GNNs, elastic-attention baseline, ElastiMatch encoders, v2 and its ablations
  stress   misspecification stress tests: 6 simulated scenarios x key models
  dispatch dispatch: acceptance model + several dispatch strategies for one round (see run.py)
"""
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import torch
from scipy.stats import spearmanr

from .config import SimConfig, ModelConfig, TrainConfig, SCENARIOS
from .simulate import simulate
from .graph import MatchGraph
from .models import MatchModel
from .train import Trainer, candidate_scores, rank_metrics
from .coldstart import evaluate_cold_start

G_BASE, G_CF, G_HET, G_EATT, G_EM, G_ABL = "Classic baseline", "Graph-CF baseline", "GNN baseline", "Elastic-attention baseline", "ElastiMatch", "v2 ablation"
FAST_CF = dict(lr=0.05, epochs=300, eval_every=10)

V2 = dict(encoder="hgat", elastic_attn=True, lam_mode="personal", mixed=True, head="utility", penalty="spline", dual=True)
V2T = dict(loss="choice", anchor=True, cl=True)


def _abl(**kw):
    m = dict(V2); t = dict(V2T)
    for k, v in kw.items():
        (t if k in ("loss", "anchor", "cl") else m)[k] = v
    return m, t


MODELS = {
    # ---- rules (no training)
    "Popularity": dict(rule="pop", group=G_BASE),
    "Nearest": dict(rule="nearest", group=G_BASE),
    "Oracle": dict(rule="oracle", group="Upper bound"),
    # ---- classic / recommendation
    "MF-BPR": dict(m=dict(encoder="none", lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), tc=FAST_CF, group=G_BASE),
    "Wide&Deep": dict(m=dict(encoder="none", lam_mode="none", head="widedeep"), t=dict(loss="bpr", anchor=False), tc=dict(lr=0.01, epochs=300, eval_every=10), group=G_BASE),
    "LightGCN": dict(m=dict(encoder="lightgcn", lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), tc=FAST_CF, group=G_CF),
    "NGCF": dict(m=dict(encoder="ngcf", lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), tc=dict(lr=0.01, epochs=200, eval_every=10), group=G_CF),
    # ---- graph / heterogeneous graph
    "GAT": dict(m=dict(encoder="gat", elastic_attn=False, lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), group=G_HET),
    "R-GCN": dict(m=dict(encoder="rgcn", elastic_attn=False, lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), group=G_HET),
    "HAN-style HGAT": dict(m=dict(encoder="hgat", elastic_attn=False, lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), group=G_HET),
    "HGT": dict(m=dict(encoder="hgt", elastic_attn=False, lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), group=G_HET),
    "SimpleHGN": dict(m=dict(encoder="simplehgn", elastic_attn=False, lam_mode="none", head="dot"), t=dict(loss="bpr", anchor=False), group=G_HET),
    "Elastic-HGAT (λ in attention only)": dict(m=dict(encoder="hgat", elastic_attn=True, lam_mode="personal", head="dot"), t=dict(loss="bpr", anchor=True), group=G_EATT),
    # ---- ElastiMatch: the elastic utility head on different encoders
    "ElastiMatch v1 (HGAT)": dict(m=dict(encoder="hgat"), t=dict(loss="choice", anchor=True), group=G_EM),
    "ElastiMatch-HGT": dict(m=dict(encoder="hgt"), t=dict(loss="choice", anchor=True), group=G_EM),
    "ElastiMatch-SimpleHGN": dict(m=dict(encoder="simplehgn"), t=dict(loss="choice", anchor=True), group=G_EM),
    "ElastiMatch-LightGCN": dict(m=dict(encoder="lightgcn", elastic_attn=False), t=dict(loss="choice", anchor=True), tc=FAST_CF, group=G_EM),
    "ElastiMatch v2 (full)": dict(m=V2, t=V2T, group=G_EM),
    # ---- v2 ablations
    "v2 − LightGCN CF branch": dict(zip(("m", "t"), _abl(dual=False)), group=G_ABL),
    "v2 − mixed-logit δ": dict(zip(("m", "t"), _abl(mixed=False)), group=G_ABL),
    "v2 − spline → linear": dict(zip(("m", "t"), _abl(penalty="linear")), group=G_ABL),
    "v2 − contrastive reg.": dict(zip(("m", "t"), _abl(cl=False)), group=G_ABL),
    "v2 − seed anchors": dict(zip(("m", "t"), _abl(anchor=False)), group=G_ABL),
    "v2 − elastic attention": dict(zip(("m", "t"), _abl(elastic_attn=False)), group=G_ABL),
    "v2 − elastic utility head": dict(zip(("m", "t"), _abl(head="dot", penalty="linear")), group=G_ABL),
    "v2 global λ": dict(zip(("m", "t"), _abl(lam_mode="global", mixed=False)), group=G_ABL),
    "v2 − choice loss (→ BPR)": dict(zip(("m", "t"), _abl(loss="bpr")), group=G_ABL),
}
BENCH = list(MODELS)
STRESS = ["Nearest", "Oracle", "Wide&Deep", "LightGCN", "HGT", "Elastic-HGAT (λ in attention only)", "ElastiMatch v1 (HGAT)",
          "ElastiMatch v2 (full)"]
SAVE_MODELS = {"ElastiMatch v2 (full)", "ElastiMatch v1 (HGAT)", "Elastic-HGAT (λ in attention only)"}

_CACHE = {}


YELP = ["Popularity", "Nearest", "MF-BPR", "Wide&Deep", "LightGCN", "HGT", "SimpleHGN", "Elastic-HGAT (λ in attention only)",
        "ElastiMatch v1 (HGAT)", "ElastiMatch-HGT", "ElastiMatch v2 (full)", "v2 − elastic utility head", "v2 global λ"]


def get_graph(scenario, fast):
    key = (scenario, fast)
    if key not in _CACHE and scenario == "yelp":
        from .adapters.yelp import load_yelp
        data = load_yelp(os.environ["ELASTIMATCH_YELP_DIR"], cache=os.environ.get("ELASTIMATCH_YELP_CACHE"))
        _CACHE[key] = (data, MatchGraph(data))
    if key not in _CACHE:
        cfg = SimConfig().with_scenario(scenario)
        if fast:
            cfg = cfg.fast()
        data = simulate(cfg)
        _CACHE[key] = (data, MatchGraph(data))
    return _CACHE[key]


def rule_scores(g, data, rule):
    if rule == "nearest":
        return -g.cand_d[:, 0]
    if rule == "pop":
        cnt = np.bincount(g.train_pairs[:, 1], minlength=g.n["caregiver"]).astype(float)
        return cnt[g.cand_c] + 1e-3 * np.random.default_rng(0).random(len(g.cand_c))
    return data.U_true


def run_job(scenario, name, seed, fast=False, out_dir="outputs", threads=2):
    torch.set_num_threads(threads)
    spec = MODELS[name]
    data, g = get_graph(scenario, fast)
    t0 = time.time()
    res = dict(suite_scenario=scenario, name=name, group=spec["group"], seed=seed, fast=fast)
    if "rule" in spec:
        s = rule_scores(g, data, spec["rule"])
        res.update(test=rank_metrics(g, s, "test", ("train", "val")),
                   cold={"inductive": rank_metrics(g, s, "cold_test", ())}, seed=-1)
        return res
    torch.manual_seed(seed)
    model = MatchModel(g, ModelConfig(), **spec["m"])
    tc = dict(spec.get("tc", {}))
    if fast:
        tc["epochs"] = min(tc.get("epochs", 100), 60)
    tcfg = replace(TrainConfig(seed=seed), **tc)
    tr = Trainer(model, g, tcfg, ModelConfig(), **spec["t"]).fit()
    s, h, lam = candidate_scores(model, g)
    res.update(train_sec=round(time.time() - t0, 1),
               best_epoch=max(tr.history, key=lambda r: r.get("val_recall", -1))["epoch"],
               test=rank_metrics(g, s, "test", ("train", "val")),
               cold=evaluate_cold_start(model, g), history=tr.history)
    if spec["m"].get("lam_mode", "personal") != "none" and data.lam_true is not None:
        lam = lam.numpy()
        res["lambda_spearman"] = {d: float(spearmanr(lam[:, i], data.lam_true[:, i]).statistic) for i, d in enumerate(g.dims)}
    if spec["m"].get("head", "utility") == "utility" and data.lam_true is not None and scenario == "base":
        from .econ import willingness_to_travel
        w = willingness_to_travel(model, g, data)
        res["wtt_spearman"] = {k: float(spearmanr(w[f"wtt_{k}_km"], w[f"true_wtt_{k}_km"]).statistic) for k in ("dialect", "service")}
    if name in SAVE_MODELS and seed == 0:
        os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(out_dir, "models", f"{scenario}__{name}.pt".replace(" ", "_").replace("/", "_")))
    return res


def _worker(args):
    try:
        return run_job(*args)
    except Exception:
        return dict(error=traceback.format_exc(), job=args[:3])


def run_suite(jobs, out_path, workers=4, threads=2, fast=False, out_dir="outputs"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["suite_scenario"], r["name"], r["seed"] if r["seed"] != -1 else 0))
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done
            and not ("rule" in MODELS[j[1]] and (j[0], j[1], 0) in done)]
    # rule-based methods run once
    seen, todo2 = set(), []
    for j in todo:
        if "rule" in MODELS[j[1]]:
            if (j[0], j[1]) in seen:
                continue
            seen.add((j[0], j[1]))
        todo2.append(j)
    print(f"{len(jobs)} jobs, {len(todo2)} to run, {workers} processes x {threads} threads", flush=True)
    t0 = time.time()
    args = [(sc, n, s, fast, out_dir, threads) for sc, n, s in todo2]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, a): a for a in args}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            with open(out_path, "a") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if "error" in r:
                print(f"[{k}/{len(args)}] FAILED {r['job']}\n{r['error']}", flush=True)
            else:
                print(f"[{k}/{len(args)}] {time.time()-t0:6.0f}s  {r['suite_scenario']:13s} {r['name']:28s} seed {r['seed']:2d}  "
                      f"R@10 {r['test']['recall']:.4f}  N@10 {r['test']['ndcg']:.4f}  cold {r['cold']['inductive']['recall']:.4f}", flush=True)
