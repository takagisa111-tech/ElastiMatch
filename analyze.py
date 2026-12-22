"""Aggregate all experiment results and draw the figures. Usage: python analyze.py [--out outputs]
Outputs: outputs/report.md + outputs/fig_*.png
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial",
                                   "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
for k, v in {"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
             "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#ececec",
             "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10}.items():
    plt.rcParams[k] = v
BLUE, ORANGE, AQUA, GRAY, LBLUE, TEXT2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#9cc3f0", "#666666"
GROUP_COLOR = {"Classic baseline": GRAY, "Graph-CF baseline": GRAY, "GNN baseline": GRAY, "Elastic-attention baseline": ORANGE,
               "ElastiMatch": BLUE, "v2 ablation": LBLUE, "Upper bound": "#555555"}


def load(path):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if "error" not in r]


def flat(rows):
    out = []
    for r in rows:
        c = r["cold"]
        out.append(dict(scenario=r["suite_scenario"], name=r["name"], group=r["group"], seed=r["seed"],
                        recall=r["test"]["recall"], ndcg=r["test"]["ndcg"], mrr=r["test"].get("mrr", np.nan),
                        cold=c["inductive"]["recall"], cold_seed=c.get("seed_idw", {}).get("recall", np.nan),
                        cold_blend=c.get("blend", {}).get("recall", np.nan),
                        lam_rho=np.mean(list(r["lambda_spearman"].values())) if "lambda_spearman" in r else np.nan,
                        wtt_rho=np.mean(list(r["wtt_spearman"].values())) if "wtt_spearman" in r else np.nan,
                        epoch=r.get("best_epoch", np.nan), sec=r.get("train_sec", np.nan)))
    return pd.DataFrame(out)


def ms(x):
    x = x.dropna()
    if len(x) == 0:
        return "—"
    return f"{x.mean():.4f}" if len(x) == 1 or x.std() == 0 else f"{x.mean():.4f} ± {x.std():.4f}"


def bench_table(df, order):
    lines = ["| Model | Group | Recall@10 | NDCG@10 | MRR | Cold-start Recall@10 | λ recovery ρ | WTT recovery ρ |", "|---|---|---|---|---|---|---|---|"]
    for n in order:
        d = df[df.name == n]
        if len(d) == 0:
            continue
        b = "**" if n.startswith("ElastiMatch v2") else ""
        lines.append(f"| {b}{n}{b} | {d.group.iloc[0]} | {ms(d.recall)} | {ms(d.ndcg)} | {ms(d.mrr)} | {ms(d.cold)} | {ms(d.lam_rho)} | {ms(d.wtt_rho)} |")
    return "\n".join(lines)


def fig_bench(df, order, out):
    names = [n for n in order if n in set(df.name) and n != "Oracle"]
    agg = df.groupby("name").recall.agg(["mean", "std"]).reindex(names)
    grp = df.groupby("name").group.first()
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(names) + 1.2))
    y = np.arange(len(names))[::-1]
    ax.barh(y, agg["mean"], xerr=agg["std"].fillna(0), height=0.62, color=[GROUP_COLOR[grp[n]] for n in names],
            edgecolor="white", linewidth=2, error_kw=dict(ecolor="#555", lw=1, capsize=2))
    for yi, (n, r) in zip(y, agg.iterrows()):
        ax.text(r["mean"] + (0 if np.isnan(r["std"]) else r["std"]) + 0.003, yi, f"{r['mean']:.3f}", va="center", fontsize=8)
    lo = agg["mean"].min() - 0.05
    if "Oracle" in set(df.name):
        orc = df[df.name == "Oracle"].recall.mean()
        ax.axvline(orc, color="#191919", lw=1, ls="--")
        ax.text(orc, len(names) - 0.4, f"upper bound (true utility) {orc:.3f} ", fontsize=8, color=TEXT2, ha="right", va="bottom")
        ax.set_xlim(lo, orc + 0.03)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ns = int(df[df.seed >= 0].groupby("name").seed.nunique().max() or 1)
    ax.set_xlabel(f"Test Recall@10 ({ns} random seed" + ("s, mean ± std)" if ns > 1 else ")"))
    leg = [("Baselines (classic / graph CF / GNN)", GRAY), ("Elastic-attention baseline", ORANGE), ("ElastiMatch", BLUE), ("v2 ablation", LBLUE)]
    ax.legend(handles=[Patch(color=c, label=l) for l, c in leg], loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5)
    ax.set_title("Main comparison and ablations (base scenario)", loc="left", fontsize=12)
    fig.savefig(os.path.join(out, "fig_bench.png")); plt.close(fig)


def stress_tables(df_bench, df_stress, out):
    df = pd.concat([df_bench[df_bench.name.isin(df_stress.name.unique())], df_stress])
    piv = df.groupby(["name", "scenario"]).recall.mean().unstack()
    near, orc = piv.loc["Nearest"], piv.loc["Oracle"]
    gap = (piv - near) / (orc - near)
    models = [m for m in ["Wide&Deep", "LightGCN", "HGT", "Elastic-HGAT (λ in attention only)", "ElastiMatch v1 (HGAT)", "ElastiMatch v2 (full)"] if m in gap.index]
    cols = [c for c in ["base", "nonlinear", "interaction", "hidden_lambda", "noisy", "sparse"] if c in gap.columns]
    gap = gap.loc[models, cols]
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2.5, 0.5 * len(models) + 1.3))
    im = ax.imshow(gap.values, cmap="Blues", vmin=min(0, np.nanmin(gap.values)), vmax=1, aspect="auto")
    for i in range(len(models)):
        for j in range(len(cols)):
            v = gap.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > 0.55 else "#191919")
    lab = {"base": "base (linear)", "nonlinear": "nonlinear", "interaction": "interaction", "hidden_lambda": "λ indep. of profile",
           "noisy": "noisy", "sparse": "sparse"}
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([lab[c] for c in cols])
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models); ax.grid(False)
    ax.set_title("Stress test: share of the nearest → oracle gap closed", loc="left", fontsize=11.5)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.savefig(os.path.join(out, "fig_stress.png")); plt.close(fig)
    raw = piv.loc[[m for m in ["Nearest"] + models + ["Oracle"] if m in piv.index], cols]
    return gap, raw


def model_artifacts(out):
    from elastimatch.experiments import get_graph, MODELS
    from elastimatch.models import MatchModel
    from elastimatch.config import ModelConfig
    from elastimatch.econ import willingness_to_travel, wtt_table
    res = {}
    name = "ElastiMatch v2 (full)"
    fn = lambda sc: os.path.join(out, "models", f"{sc}__{name}.pt".replace(" ", "_").replace("/", "_"))
    if not os.path.exists(fn("base")):
        return res
    data, g = get_graph("base", out.endswith("_fast"))
    m = MatchModel(g, ModelConfig(), **MODELS[name]["m"]); m.load_state_dict(torch.load(fn("base"))); m.eval()
    with torch.no_grad():
        _, lam = m(g)
    lam = lam.numpy(); el = data.elders
    # lambda recovery figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    titles = ["λ_geo (distance)", "λ_dialect", "λ_service (skills)"]
    for k, ax in enumerate(axes):
        pos = np.arange(6)
        b1 = ax.boxplot([data.lam_true[el.disability == d, k] for d in range(6)], positions=pos - 0.18, widths=0.3,
                        patch_artist=True, showfliers=False)
        b2 = ax.boxplot([lam[el.disability == d, k] for d in range(6)], positions=pos + 0.18, widths=0.3,
                        patch_artist=True, showfliers=False)
        for b, c in ((b1, "#d9d9d9"), (b2, [BLUE, ORANGE, AQUA][k])):
            for p in b["boxes"]:
                p.set(facecolor=c, edgecolor="white")
            for m_ in b["medians"]:
                m_.set(color="#191919", lw=1.5)
        rho = pd.Series(lam[:, k]).corr(pd.Series(data.lam_true[:, k]), method="spearman")
        ax.set_title(f"{titles[k]}  ρ = {rho:.2f}", loc="left", fontsize=10.5)
        ax.set_xticks(pos); ax.set_xticklabels(range(6)); ax.set_xlabel("Disability level")
        ax.legend([b1["boxes"][0], b2["boxes"][0]], ["true λ*", "learned λ"], frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Learned demand sensitivities (v2) vs simulator ground truth", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.03, "Note: only λ·φ(d) enters the utility, so the absolute level of λ is not identified (λ and φ can rescale each other); compare rankings (ρ) and the trend across disability levels.",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_lambda.png")); plt.close(fig)
    # WTT
    w = willingness_to_travel(m, g, data)
    res["wtt"] = wtt_table(w)
    # spline shape: base vs nonlinear
    true_shape = {"base": [lambda d: d, lambda d: d, lambda d: d],
                  "nonlinear": [lambda d: 1.6 * d ** 3 + 0.8 * (d > 0.7), lambda d: 1.0 * (d > 0.5) + 0.2 * d,
                                lambda d: 0.9 * np.sqrt(d)]}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    dd = np.linspace(0, 1, 101)
    for sc, ls in (("base", ":"), ("nonlinear", "-")):
        if not os.path.exists(fn(sc)):
            continue
        d2, g2 = get_graph(sc, out.endswith("_fast"))
        m2 = MatchModel(g2, ModelConfig(), **MODELS[name]["m"]); m2.load_state_dict(torch.load(fn(sc)))
        x, phi = m2.pen.curve(101)
        phi = phi.detach().numpy()
        for k, ax in enumerate(axes):
            ax.plot(x, phi[:, k] / max(phi[-1, k], 1e-6), color=BLUE if sc == "nonlinear" else GRAY, lw=2, ls=ls,
                    label=f"learned φ ({'nonlinear scenario' if sc == 'nonlinear' else 'base scenario'})")
            if sc == "nonlinear":
                t = true_shape[sc][k](dd)
                ax.plot(dd, t / t[-1], color=ORANGE, lw=1.5, ls="--", label="true shape (nonlinear scenario)")
    for k, ax in enumerate(axes):
        ax.set_title(["distance d_geo", "dialect d_dialect", "skills d_service"][k], loc="left")
        ax.set_xlabel("mismatch d")
    axes[0].set_ylabel("penalty (normalised to 1 at d=1)"); axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Penalty shapes learned by the monotone spline", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_penalty_shape.png")); plt.close(fig)
    return res


def fig_training(rows, out):
    r = next((x for x in rows if x["name"] == "ElastiMatch v2 (full)" and x["seed"] == 0), None)
    if r is None:
        return
    h = pd.DataFrame(r["history"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for col, c, lab in (("main", BLUE, "choice-set likelihood"), ("anchor", ORANGE, "seed anchors"), ("cl", AQUA, "contrastive reg.")):
        if col in h:
            axes[0].plot(h.epoch, h[col], color=c, lw=2, label=lab)
    axes[0].set_title("Training losses", loc="left"); axes[0].legend(frameon=False); axes[0].set_xlabel("Epoch")
    v = h.dropna(subset=["val_recall"])
    axes[1].plot(v.epoch, v.val_recall, color=BLUE, lw=2, marker="o", ms=4, label="Recall@10")
    axes[1].plot(v.epoch, v.val_ndcg, color=AQUA, lw=2, marker="o", ms=4, label="NDCG@10")
    axes[1].set_title("Validation", loc="left"); axes[1].legend(frameon=False); axes[1].set_xlabel("Epoch")
    fig.suptitle("ElastiMatch v2 training (seed 0)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_training.png")); plt.close(fig)


def dispatch_report(out):
    p = os.path.join(out, "dispatch", "dispatch_rounds.csv")
    if not os.path.exists(p):
        return None, None
    d = pd.read_csv(p, index_col=0)
    m = d.groupby(level=0).mean().drop(columns="round")
    acc = json.load(open(os.path.join(out, "dispatch", "acceptance_metrics.json")))
    order = ["nearest", "greedy", "hungarian", "gale_shapley", "recip_hungarian", "recip_fair", "oracle"]
    lab = {"nearest": "Nearest, first come first served", "greedy": "ElastiMatch Top-1, first come first served", "hungarian": "ElastiMatch + Hungarian (one-sided)",
           "gale_shapley": "ElastiMatch + Gale–Shapley", "recip_hungarian": "ElastiMatch + two-sided Hungarian",
           "recip_fair": "ElastiMatch + two-sided Hungarian + fairness", "oracle": "Upper bound: two-sided Hungarian on ground truth"}
    m = m.reindex([o for o in order if o in m.index])
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    y = np.arange(len(m))[::-1]
    cols = [GRAY, LBLUE, LBLUE, AQUA, BLUE, BLUE, "#555555"][:len(m)]
    for ax, (col, title, f) in zip(axes, [("expected_match_rate", "Expected match rate", "{:.1%}"),
                                         ("elder_true_utility", "Mean true utility of matched elders", "{:.2f}"),
                                         ("workload_gini", "Caregiver workload Gini (lower = more even)", "{:.3f}")]):
        ax.barh(y, m[col], color=cols, height=0.6, edgecolor="white", linewidth=2)
        for yi, v in zip(y, m[col]):
            ax.text(v, yi, (" " + f.format(v)) if v >= 0 else (f.format(v) + " "), va="center", ha="left" if v >= 0 else "right", fontsize=8)
        if m[col].min() < 0:
            ax.set_xlim(m[col].min() * 1.3, 0)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[0].set_yticks(y); axes[0].set_yticklabels([lab[i] for i in m.index])
    fig.suptitle("Two-sided dispatch (60% of elders request at once, caregiver capacity 1–2, caregivers may decline; mean of 5 rounds)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_dispatch.png")); plt.close(fig)
    m.index = [lab[i] for i in m.index]
    return m, acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs"); a = ap.parse_args()
    out = a.out
    from elastimatch.experiments import BENCH
    rep = ["# ElastiMatch experiment report\n"]
    br = load(os.path.join(out, "bench.jsonl"))
    if br:
        db = flat(br)
        db.to_csv(os.path.join(out, "bench_all_runs.csv"), index=False)
        rep += ["## 1. Main comparison and ablations (base scenario, test set)\n", bench_table(db, BENCH), "\n![](fig_bench.png)\n"]
        fig_bench(db, BENCH, out); fig_training(br, out)
        cs = db[db.cold_seed.notna()].groupby("name")[["cold", "cold_seed", "cold_blend"]].mean().round(4)
        cs.columns = ["inductive", "seed IDW", "blend"]
        rep += ["## 2. Cold-start strategies (Recall@10)\n", cs.to_markdown(), ""]
    sr = load(os.path.join(out, "stress.jsonl"))
    if br and sr:
        gap, raw = stress_tables(db, flat(sr), out)
        rep += ["## 3. Stress tests (model misspecification)\n", "Share of the nearest → oracle gap closed:\n", gap.apply(lambda col: col.map(lambda v: f"{v:.0%}")).to_markdown(),
                "\nRaw Recall@10:\n", raw.round(4).to_markdown(), "\n![](fig_stress.png)\n"]
    try:
        art = model_artifacts(out)
        if "wtt" in art:
            rep += ["## 4. Economic interpretation: willingness to travel in km (median by disability level)\n", art["wtt"].to_markdown(),
                    "\n![](fig_lambda.png)\n![](fig_penalty_shape.png)\n"]
    except Exception as ex:
        print("model analysis skipped:", ex)
    m, acc = dispatch_report(out)
    if m is not None:
        rep += ["## 5. Two-sided dispatch\n", "Acceptance model (test offers):\n", pd.DataFrame(acc).T.round(4).to_markdown(), "\n",
                m.round(4).to_markdown(), "\n![](fig_dispatch.png)\n"]
    yr = load(os.path.join(out, "yelp.jsonl"))
    if yr:
        dy = flat(yr)
        rep += ["## 6. Real-data proxy validation (Yelp health / home services)\n", bench_table(dy, [n for n in BENCH if n in set(dy.name)]), ""]
    open(os.path.join(out, "report.md"), "w").write("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
