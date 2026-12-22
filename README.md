# ElastiMatch

**Demand-elasticity-aware heterogeneous graph matching for home elderly-care services.**

ElastiMatch matches elders with caregivers on a home-care platform. It filters candidates with hard rules (service radius, certification), encodes elders, caregivers and service categories with an elastic heterogeneous graph attention network, and scores each pair with a discrete-choice utility in which every elder has a learned sensitivity to distance, dialect and skill mismatch. A capacity-constrained assignment stage turns scores into dispatch decisions. Everything is implemented from scratch in pure PyTorch (no DGL / PyG).

On a census-calibrated simulated dataset (5,000 elders, 2,000 caregivers, ~27K orders), ElastiMatch reaches **Recall@10 = 0.547 ± 0.000 / NDCG@10 = 0.288** over 3 seeds, about **19% / 23% above the best GNN baseline** (GAT, R-GCN, HAN-style HGAT, HGT, SimpleHGN), stays the best learned model in all six misspecification stress tests, and its learned sensitivities match the simulator's ground truth (Spearman ρ ≈ 0.87).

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

## 4. Results

### 4.1 Main comparison (base scenario, test set, 3 seeds, mean ± std)

| Model | Recall@10 | NDCG@10 | Cold-start Recall@10 | λ recovery ρ |
|---|---|---|---|---|
| Nearest | 0.474 | 0.245 | 0.436 | — |
| Popularity | 0.448 | 0.230 | 0.414 | — |
| MF-BPR | 0.432 ± 0.007 | 0.219 | 0.402 | — |
| Wide&Deep | 0.529 ± 0.003 | 0.278 | 0.511 | — |
| LightGCN | 0.431 ± 0.003 | 0.218 | 0.388 | — |
| NGCF | 0.442 ± 0.013 | 0.223 | 0.413 | — |
| GAT | 0.455 ± 0.002 | 0.232 | 0.423 | — |
| R-GCN | 0.460 ± 0.007 | 0.234 | 0.420 | — |
| HAN-style HGAT | 0.456 ± 0.008 | 0.234 | 0.421 | — |
| HGT | 0.455 ± 0.006 | 0.231 | 0.416 | — |
| SimpleHGN | 0.456 ± 0.002 | 0.233 | 0.422 | — |
| Elastic-HGAT (λ in attention only) | 0.459 ± 0.008 | 0.231 | 0.412 | 0.39 |
| **ElastiMatch v1 (HGAT)** | **0.547 ± 0.000** | **0.288** | **0.525** | **0.87** |
| ElastiMatch-HGT | 0.540 ± 0.002 | 0.284 | 0.513 | 0.79 |
| ElastiMatch-SimpleHGN | 0.537 ± 0.004 | 0.281 | 0.505 | 0.80 |
| ElastiMatch-LightGCN | 0.495 ± 0.002 | 0.259 | 0.493 | 0.88 |
| ElastiMatch v2 (full) | 0.542 ± 0.003 | 0.285 | 0.517 | 0.82 |
| Oracle (upper bound) | 0.595 | 0.314 | 0.566 | — |

![](outputs/fig_bench.png)

### 4.2 Ablations (removing one component from v2)

| Variant | Recall@10 | Change vs v2 |
|---|---|---|
| v2 (full) | 0.542 | — |
| − elastic utility head | 0.456 | **−16.0%** |
| global λ (not personalised) | 0.520 | **−4.2%** |
| choice-set likelihood → BPR | 0.527 | **−2.8%** |
| − seed anchors / − mixed-logit δ / spline → linear / − elastic attention / − LightGCN CF branch | 0.541–0.543 | within ±0.3% |
| − contrastive regulariser | 0.547 | +0.9% |

### 4.3 Stress tests (2 seeds): share of the Nearest → Oracle gap closed

| Model | base | nonlinear | interaction | λ indep. of profile | noisy | sparse |
|---|---|---|---|---|---|---|
| Wide&Deep | 45% | 1% | 22% | 62% | 40% | 27% |
| LightGCN | −36% | −142% | −81% | −42% | −106% | −44% |
| HGT | −16% | −114% | −59% | −24% | −56% | −22% |
| Elastic-HGAT (λ in attention only) | −13% | −103% | −63% | −19% | −70% | −23% |
| **ElastiMatch v1** | **61%** | **15%** | **42%** | **67%** | **79%** | **58%** |
| ElastiMatch v2 | 57% | 3% | 28% | 61% | 53% | 41% |

![](outputs/fig_stress.png)

### 4.4 Key findings
- **The elastic utility head drives the gain and is encoder-agnostic.** Removing it costs 16% Recall; adding it to HGT, SimpleHGN and LightGCN improves them by 18.8%, 17.7% and 14.8%.
- **Personalisation and the choice-set likelihood both matter**: a single global λ loses 4.2%, and replacing the multinomial-logit likelihood with BPR loses 2.8%.
- **λ is only meaningful inside the utility.** When it modulates attention alone it barely tracks the truth (ρ = 0.39, distance dimension negative); inside the utility function ρ ≈ 0.87.
- **Robust to misspecification.** ElastiMatch v1 is the best learned model in all six scenarios, including when the true penalty is nonlinear, when preferences interact, and when λ has nothing to do with the observed profile. The pure GNN baselines fall below the Nearest heuristic in every scenario, because they do not use the pairwise mismatch information directly.
- **Cold start**: new elders with no history reach Recall@10 = 0.525, 24% above the best GNN baseline. The inductive encoder beats seed-based inverse-distance weighting for every heterogeneous model.
- **Honest negatives.** v2's extra components (CF branch, mixed logit, monotone spline, contrastive regulariser) do not beat the simpler v1, even in the nonlinear and sparse scenarios they were designed for. The personalised caregiver-acceptance model (AUC 0.656) does not beat plain logistic regression (0.658). Wide&Deep, which uses the pairwise mismatch features directly, is the strongest non-graph baseline (about 3% below ElastiMatch).

![](outputs/fig_lambda.png)

### 4.5 Dispatch
With 60% of elders requesting at once, caregiver capacity 1–2 and caregivers able to decline, global assignment on ElastiMatch scores lifts the expected match rate from 60.9% (top-1, first come first served) to 67.8% and lowers the caregiver workload Gini from 0.302 to 0.242. Gale–Shapley gives the highest elder utility and the fewest blocking pairs, at a lower match rate (57.0%).

![](outputs/fig_dispatch.png)

The full report (all metrics, cold-start strategies, willingness-to-travel estimates, learned penalty shapes) is in [`outputs/report.md`](outputs/report.md). All results use simulated data (see below).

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
