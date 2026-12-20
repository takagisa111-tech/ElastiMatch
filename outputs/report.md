# ElastiMatch experiment report

## 1. Main comparison and ablations (base scenario, test set)

| Model | Group | Recall@10 | NDCG@10 | MRR | Cold-start Recall@10 | λ recovery ρ | WTT recovery ρ |
|---|---|---|---|---|---|---|---|
| Popularity | Classic baseline | 0.4480 | 0.2299 | 0.1883 | 0.4144 | — | — |
| Nearest | Classic baseline | 0.4742 | 0.2447 | 0.1974 | 0.4360 | — | — |
| Oracle | Upper bound | 0.5947 | 0.3142 | 0.2476 | 0.5660 | — | — |
| MF-BPR | Classic baseline | 0.4382 | 0.2234 | 0.1822 | 0.4007 | — | — |
| Wide&Deep | Classic baseline | 0.5322 | 0.2786 | 0.2224 | 0.5211 | — | — |
| LightGCN | Graph-CF baseline | 0.4282 | 0.2174 | 0.1786 | 0.4072 | — | — |
| NGCF | Graph-CF baseline | 0.4294 | 0.2171 | 0.1774 | 0.4116 | — | — |
| GAT | GNN baseline | 0.4571 | 0.2338 | 0.1902 | 0.4241 | — | — |
| R-GCN | GNN baseline | 0.4547 | 0.2319 | 0.1885 | 0.4176 | — | — |
| HAN-style HGAT | GNN baseline | 0.4564 | 0.2326 | 0.1890 | 0.4230 | — | — |
| HGT | GNN baseline | 0.4559 | 0.2301 | 0.1856 | 0.4159 | — | — |
| SimpleHGN | GNN baseline | 0.4542 | 0.2317 | 0.1886 | 0.4230 | — | — |
| Elastic-HGAT (λ in attention only) | Elastic-attention baseline | 0.4676 | 0.2347 | 0.1873 | 0.4223 | 0.4125 | — |
| ElastiMatch v1 (HGAT) | ElastiMatch | 0.5467 | 0.2865 | 0.2278 | 0.5210 | 0.8512 | 0.4230 |
| ElastiMatch-HGT | ElastiMatch | 0.5410 | 0.2828 | 0.2248 | 0.5156 | 0.7337 | 0.5195 |
| ElastiMatch-SimpleHGN | ElastiMatch | 0.5410 | 0.2842 | 0.2267 | 0.5080 | 0.7883 | 0.4479 |
| ElastiMatch-LightGCN | ElastiMatch | 0.4948 | 0.2607 | 0.2119 | 0.4831 | 0.8494 | -0.0132 |
| **ElastiMatch v2 (full)** | ElastiMatch | 0.5393 | 0.2818 | 0.2242 | 0.5125 | 0.8077 | 0.4387 |
| v2 − LightGCN CF branch | v2 ablation | 0.5379 | 0.2813 | 0.2240 | 0.5183 | 0.8070 | 0.4591 |
| v2 − mixed-logit δ | v2 ablation | 0.5384 | 0.2814 | 0.2240 | 0.5124 | 0.7897 | 0.4339 |
| v2 − spline → linear | v2 ablation | 0.5396 | 0.2821 | 0.2245 | 0.5123 | 0.8075 | 0.4391 |

![](fig_bench.png)

## 2. Cold-start strategies (Recall@10)

| name                               |   inductive |   seed IDW |   blend |
|:-----------------------------------|------------:|-----------:|--------:|
| ElastiMatch v1 (HGAT)              |      0.521  |     0.4979 |  0.5147 |
| ElastiMatch v2 (full)              |      0.5125 |     0.4758 |  0.4898 |
| ElastiMatch-HGT                    |      0.5156 |     0.4654 |  0.4856 |
| ElastiMatch-LightGCN               |      0.4831 |     0.5021 |  0.5102 |
| ElastiMatch-SimpleHGN              |      0.508  |     0.476  |  0.4999 |
| Elastic-HGAT (λ in attention only) |      0.4223 |     0.388  |  0.433  |
| GAT                                |      0.4241 |     0.3822 |  0.4152 |
| HAN-style HGAT                     |      0.423  |     0.3766 |  0.4121 |
| HGT                                |      0.4159 |     0.3763 |  0.4085 |
| LightGCN                           |      0.4072 |     0.4151 |  0.4299 |
| MF-BPR                             |      0.4007 |     0.3826 |  0.4105 |
| NGCF                               |      0.4116 |     0.3852 |  0.4031 |
| R-GCN                              |      0.4176 |     0.3762 |  0.405  |
| SimpleHGN                          |      0.423  |     0.3749 |  0.4149 |
| Wide&Deep                          |      0.5211 |     0.4837 |  0.4948 |
| v2 − LightGCN CF branch            |      0.5183 |     0.469  |  0.4883 |
| v2 − mixed-logit δ                 |      0.5124 |     0.4766 |  0.4902 |
| v2 − spline → linear               |      0.5123 |     0.4763 |  0.4898 |

## 4. Economic interpretation: willingness to travel in km (median by disability level)

|   disability |   wtt_dialect_km |   wtt_service_km |   true_wtt_dialect_km |   true_wtt_service_km |
|-------------:|-----------------:|-----------------:|----------------------:|----------------------:|
|            0 |             5.56 |             2.93 |                 12.23 |                  2.46 |
|            1 |             5.54 |             3.22 |                  8.29 |                  3.1  |
|            2 |             5.52 |             3.57 |                  6.04 |                  3.31 |
|            3 |             5.55 |             3.81 |                  5.1  |                  3.59 |
|            4 |             5.58 |             3.9  |                  4.85 |                  3.8  |
|            5 |             5.59 |             3.92 |                  5.02 |                  3.95 |

![](fig_lambda.png)
![](fig_penalty_shape.png)

## 5. Two-sided dispatch

Acceptance model (test offers):

|          |    auc |   logloss |   n_test_offers |
|:---------|-------:|----------:|----------------:|
| constant | 0.5    |    0.6338 |            9281 |
| logreg   | 0.6577 |    0.6004 |            9281 |
| elastic  | 0.6557 |    0.6024 |            9281 |


|                                                  |   expected_match_rate |   elder_true_utility |   carer_accept_logit |   workload_gini |   carers_used |   blocking_pair_rate |
|:-------------------------------------------------|----------------------:|---------------------:|---------------------:|----------------:|--------------:|---------------------:|
| Nearest, first come first served                 |                0.6211 |              -1.833  |               1.4607 |          0.294  |        0.9029 |               0.8502 |
| ElastiMatch Top-1, first come first served       |                0.6094 |              -1.5703 |               1.3947 |          0.3018 |        0.9019 |               0.8225 |
| ElastiMatch + Hungarian (one-sided)              |                0.6781 |              -1.443  |               1.4264 |          0.2422 |        0.9765 |               0.7524 |
| ElastiMatch + Gale–Shapley                       |                0.5699 |              -1.2415 |               1.5957 |          0.366  |        0.8013 |               0.6212 |
| ElastiMatch + two-sided Hungarian                |                0.691  |              -1.8565 |               1.4428 |          0.236  |        0.9769 |               0.7728 |
| ElastiMatch + two-sided Hungarian + fairness     |                0.6904 |              -1.859  |               1.4413 |          0.2276 |        0.9874 |               0.7726 |
| Upper bound: two-sided Hungarian on ground truth |                0.7456 |              -1.9872 |               1.7477 |          0.2203 |        0.9766 |               0.6718 |

![](fig_dispatch.png)
