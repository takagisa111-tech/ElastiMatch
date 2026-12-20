# ElastiMatch

**Demand-elasticity-aware heterogeneous graph matching for home elderly-care services.**

ElastiMatch matches elders with caregivers on a home-care platform. It filters candidates with hard rules (service radius, certification), encodes elders, caregivers and service categories with an elastic heterogeneous graph attention network, and scores each pair with a discrete-choice utility in which every elder has a learned sensitivity to distance, dialect and skill mismatch. A capacity-constrained assignment stage turns scores into dispatch decisions. Everything is implemented from scratch in pure PyTorch (no DGL / PyG).

On a census-calibrated simulated dataset (5,000 elders, 2,000 caregivers, ~27K orders), ElastiMatch reaches **Recall@10 = 0.547 / NDCG@10 = 0.287**, about **20% / 22% above GNN baselines** (GAT, R-GCN, HGT, SimpleHGN), and the learned sensitivities match the simulator's ground truth (Spearman ρ ≈ 0.85).

---

## 1. Problem

A home elderly-care platform has to assign a caregiver to each elder. Four things make it hard:

1. **Hard constraints.** A caregiver outside their service radius, or without the required certification, can never be assigned.
2. **Person-specific soft preferences (demand elasticity).** A 3 km trip matters a lot to a severely disabled elder and very little to a healthy one; the same holds for dialect and care skills.
3. **Two-sided market.** Caregivers decline offers too (too far, too heavy a workload, too little pay).
4. **Sparse history and cold start.** Most elders have few past hires; new elders have none.

## 2. Pipeline

```
① Hard filter      R1 distance ≤ service radius; R2 rigid care needs → certification level high enough
                   → feasible candidate set (~47 caregivers per elder)
② Graph encoder    heterogeneous graph: elder / caregiver / service category
                   relations: needs, has_skill, reachable (with a mismatch vector), served (past hires)
                   elastic attention: ẽ = e − Σ_k β_{h,k} · λ_k(elder) · d_k   (each head has its own decay strength)
③ Elastic utility  s(e,c) = ⟨ẑ_e, ẑ_c⟩/τ + b(c) − Σ_k λ_k(e) · φ_k(d_k)
                   λ(e) = σ(MLP(age, disability, income))  — sensitivity to distance / dialect / skill mismatch
                   training: choice-set likelihood (multinomial logit) + seed anchors;
                   message and supervision edges are split each epoch to prevent target leakage
④ Dispatch         capacity-constrained global assignment (Hungarian algorithm), acceptance-aware two-sided
                   assignment, Gale–Shapley stable matching, fairness constraint
```

v2 adds a LightGCN collaborative branch, a mixed-logit individual deviation δ, a monotone spline penalty φ and a contrastive regulariser on top of v1; every component is a switch.

## 3. Models (all implemented from scratch in PyTorch)

| Category | Models |
|---|---|
| Rules | Popularity, Nearest, Oracle (simulator's true utility, upper bound) |
| Classic recommenders | MF-BPR, Wide&Deep (with pairwise cross features) |
| Graph collaborative filtering | LightGCN, NGCF |
| Graph / heterogeneous GNNs | GAT, R-GCN, HAN-style HGAT, HGT, SimpleHGN, Elastic-HGAT (λ in attention only) |
| ElastiMatch | v1 (HGAT), -HGT, -SimpleHGN, -LightGCN, v2 (full) and ablations |

## 4. Results (base scenario, test set, seed 0)

| Model | Recall@10 | NDCG@10 | Cold-start Recall@10 | λ recovery ρ |
|---|---|---|---|---|
| Nearest | 0.474 | 0.245 | 0.436 | — |
| MF-BPR | 0.438 | 0.223 | 0.401 | — |
| Wide&Deep | 0.532 | 0.279 | 0.521 | — |
| LightGCN / NGCF | 0.428 / 0.429 | 0.217 / 0.217 | 0.407 / 0.412 | — |
| GAT / R-GCN / HAN-style HGAT | 0.457 / 0.455 / 0.456 | 0.234 / 0.232 / 0.233 | 0.42 | — |
| HGT / SimpleHGN | 0.456 / 0.454 | 0.230 / 0.232 | 0.416 / 0.423 | — |
| Elastic-HGAT (λ in attention only) | 0.468 | 0.235 | 0.422 | 0.41 |
| **ElastiMatch v1 (HGAT)** | **0.547** | **0.287** | **0.521** | **0.85** |
| ElastiMatch-HGT | 0.541 | 0.283 | 0.516 | 0.73 |
| ElastiMatch-SimpleHGN | 0.541 | 0.284 | 0.508 | 0.79 |
| ElastiMatch-LightGCN | 0.495 | 0.261 | 0.483 | 0.85 |
| ElastiMatch v2 (full) | 0.539 | 0.282 | 0.513 | 0.81 |
| Oracle (upper bound) | 0.595 | 0.314 | 0.566 | — |

![](outputs/fig_bench.png)

**Key findings**
- The elastic utility head drives the gain and is encoder-agnostic: added to HGT, SimpleHGN and LightGCN it improves Recall@10 by 18.6%, 19.1% and 15.6%.
- When λ only modulates attention and never enters the score, it does not learn its intended meaning (the distance dimension even correlates negatively with the truth). Inside the utility function, λ matches the ground truth with Spearman ρ ≈ 0.85.
- New elders can be served with no history at all: cold-start Recall@10 is 0.521, about 23% above the best GNN baseline.
- v2's extra components (CF branch, mixed logit, spline) add nothing in the linear base scenario; they target nonlinear and sparse settings, and the stress-test suite is ready (`python run.py stress`).
- Wide&Deep, which uses the pairwise mismatch features directly, is the strongest non-graph baseline (0.532) and comes close to ElastiMatch.

![](outputs/fig_lambda.png)

In the dispatch simulation (60% of elders requesting at once, caregiver capacity 1–2, caregivers may decline), global assignment lifts the expected match rate from 60.9% (top-1, first come first served) to 67.8% and lowers the caregiver workload Gini by 20%.

![](outputs/fig_dispatch.png)

The full report (ablations, cold-start strategies, willingness-to-travel estimates, dispatch metrics) is in [`outputs/report.md`](outputs/report.md).

> These are single-seed results on simulated data (see below). Multi-seed runs and stress tests can be resumed with `run.py`.

## 5. Data and validation

No public order-level home elderly-care dispatch dataset exists, so validation combines a checkable simulator with real-data proxies:

1. **Calibrated simulator** (`elastimatch/simulate.py`): 10 cities, inter-provincial caregiver migration, dialect distributions per province. The age structure follows China's 7th census (ages 60–69 are 55.83% of the 60+ population); disability follows the CHARLS / CLHLS literature (~26%, rising with age), and platform users are sampled with a bias towards disability. Orders come from a discrete-choice model in which every elder has ground-truth sensitivities λ*, so the learned parameters can be checked directly. Caregivers may decline offers.
2. **Misspecification stress tests**: nonlinear penalties, interaction effects, λ independent of the profile, doubled noise, sparse history.
3. **Real-data proxies**: Yelp health-care and home-service businesses with real reviews (adapter in `elastimatch/adapters/yelp.py`; download the data yourself). The Meituan INFORMS TSL real dispatch dataset (offers with accept/decline, courier locations) is planned for validating the two-sided dispatch module; it is CC BY-NC 4.0 and is not redistributed here.

## 6. Usage

```bash
git clone https://github.com/takagisa111-tech/ElastiMatch.git
cd ElastiMatch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py bench --fast --seeds 0      # quick check on small data (~2 min)
python run.py bench                       # main comparison + ablations (3 seeds by default)
python run.py stress                      # misspecification stress tests
python run.py dispatch                    # dispatch experiment (needs seed 0 of bench)
python run.py yelp --yelp-dir ~/Downloads/yelp_dataset
python analyze.py                         # writes outputs/report.md and the figures
```

Jobs run in parallel (`--workers N --threads T`); re-running skips jobs that already finished.

## 7. Layout

```
elastimatch/
  config.py        parameters and scenarios      simulate.py    calibrated two-sided simulator
  data.py          unified data format           graph.py       heterogeneous graph + feasible candidates
  layers.py        all GNN layers                models.py      encoders / λ module / spline / utility head
  train.py         losses and evaluation         coldstart.py   cold-start strategies
  reciprocal.py    caregiver acceptance model    assign.py      dispatch, stability and fairness metrics
  econ.py          willingness to travel (WTT)   experiments.py experiment registry and parallel runner
  dialect.py       dialect intelligibility       adapters/yelp.py  real-data adapter
run.py  analyze.py  outputs/
```

## License

MIT
