"""ElastiMatch 一键实验入口。

    python run.py bench                 # 主对比 + 消融（26 个模型 × 3 个种子）
    python run.py stress                # 6 个模拟场景的压力测试
    python run.py dispatch              # 双边接单模型 + 派单策略对比（需先跑 bench 的种子 0）
    python run.py yelp --yelp-dir ~/Downloads/yelp_dataset   # 真实数据代理验证（需自行下载 Yelp 数据集）
    python run.py all                   # 依次全跑（不含 yelp）
常用参数：
    --workers 6 --threads 2             # 并行进程数 × 每进程线程数（默认按 CPU 核数自动设置）
    --fast                              # 小规模数据快速检查（几分钟），结果写到 outputs_fast/
    --seeds 0 1 2
中断后重跑会自动跳过已完成的任务。
"""
import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore")


def default_workers():
    n = os.cpu_count() or 2
    return max(1, n // 2), 2


def dispatch_suite(out_dir, fast):
    import numpy as np
    import pandas as pd
    import torch
    from elastimatch.experiments import get_graph, MODELS
    from elastimatch.models import MatchModel
    from elastimatch.config import ModelConfig
    from elastimatch.train import candidate_scores
    from elastimatch.reciprocal import fit_acceptance, predict_accept_logit
    from elastimatch.assign import dispatch_round

    data, g = get_graph("base", fast)
    name = "ElastiMatch v1 (HGAT)"
    path = os.path.join(out_dir, "models", f"base__{name}.pt".replace(" ", "_").replace("/", "_"))
    m = MatchModel(g, ModelConfig(), **MODELS[name]["m"])
    m.load_state_dict(torch.load(path)); m.eval()
    s_em, h_em, _ = candidate_scores(m, g)
    acc_metrics, acc_models = {}, {}
    for kind in ["constant", "logreg", "elastic"]:
        am, met = fit_acceptance(g, data, h_em, kind)
        acc_metrics[kind] = met; acc_models[kind] = am
    acc_hat = predict_accept_logit(acc_models["elastic"], g, data, h_em)
    rounds = []
    for r in range(5):
        df = dispatch_round(g, data, s_em, acc_hat, seed=r)
        df["round"] = r; rounds.append(df)
    allr = pd.concat(rounds)
    os.makedirs(os.path.join(out_dir, "dispatch"), exist_ok=True)
    allr.to_csv(os.path.join(out_dir, "dispatch", "dispatch_rounds.csv"))
    json.dump(acc_metrics, open(os.path.join(out_dir, "dispatch", "acceptance_metrics.json"), "w"), ensure_ascii=False, indent=1)
    print("接单模型（测试集报价）：", acc_metrics)
    print(allr.groupby(level=0).mean().drop(columns="round").round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["bench", "stress", "dispatch", "yelp", "all"])
    ap.add_argument("--yelp-dir", default=None)
    w0, t0 = default_workers()
    ap.add_argument("--workers", type=int, default=w0)
    ap.add_argument("--threads", type=int, default=t0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    from elastimatch.experiments import run_suite, BENCH, STRESS
    from elastimatch.config import SCENARIOS
    out_dir = "outputs_fast" if a.fast else "outputs"
    if a.suite in ("bench", "all"):
        seeds = a.seeds or [0, 1, 2]
        names = a.only or BENCH
        jobs = [("base", n, s) for s in seeds for n in names]
        run_suite(jobs, os.path.join(out_dir, "bench.jsonl"), a.workers, a.threads, a.fast, out_dir)
    if a.suite in ("stress", "all"):
        seeds = a.seeds or [0, 1]
        names = a.only or STRESS
        jobs = [(sc, n, s) for s in seeds for sc in SCENARIOS if sc != "base" for n in names]
        run_suite(jobs, os.path.join(out_dir, "stress.jsonl"), a.workers, a.threads, a.fast, out_dir)
    if a.suite == "yelp":
        from elastimatch.experiments import YELP
        os.environ["ELASTIMATCH_YELP_DIR"] = os.path.expanduser(a.yelp_dir)
        os.environ["ELASTIMATCH_YELP_CACHE"] = os.path.abspath(os.path.join(out_dir, "yelp_cache.pkl"))
        from elastimatch.experiments import get_graph
        get_graph("yelp", False)          # 主进程先读一遍并缓存，子进程直接读缓存
        seeds = a.seeds or [0, 1, 2]
        jobs = [("yelp", n, s) for s in seeds for n in (a.only or YELP)]
        run_suite(jobs, os.path.join(out_dir, "yelp.jsonl"), a.workers, a.threads, False, out_dir)
    if a.suite in ("dispatch", "all"):
        dispatch_suite(out_dir, a.fast)


if __name__ == "__main__":
    main()
