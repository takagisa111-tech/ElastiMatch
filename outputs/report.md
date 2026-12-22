# ElastiMatch experiment report

## 1. Main comparison and ablations (base scenario, test set)

| Model | Group | Recall@10 | NDCG@10 | MRR | Cold-start Recall@10 | λ recovery ρ | WTT recovery ρ |
|---|---|---|---|---|---|---|---|
| Popularity | Classic baseline | 0.4480 | 0.2299 | 0.1883 | 0.4144 | — | — |
| Nearest | Classic baseline | 0.4742 | 0.2447 | 0.1974 | 0.4360 | — | — |
| Oracle | Upper bound | 0.5947 | 0.3142 | 0.2476 | 0.5660 | — | — |
| MF-BPR | Classic baseline | 0.4322 ± 0.0068 | 0.2192 ± 0.0046 | 0.1787 ± 0.0037 | 0.4019 ± 0.0013 | — | — |
| Wide&Deep | Classic baseline | 0.5287 ± 0.0033 | 0.2775 ± 0.0024 | 0.2224 ± 0.0022 | 0.5112 ± 0.0164 | — | — |
| LightGCN | Graph-CF baseline | 0.4309 ± 0.0029 | 0.2182 ± 0.0008 | 0.1786 ± 0.0007 | 0.3877 ± 0.0188 | — | — |
| NGCF | Graph-CF baseline | 0.4422 ± 0.0126 | 0.2234 ± 0.0056 | 0.1810 ± 0.0032 | 0.4133 ± 0.0030 | — | — |
| GAT | GNN baseline | 0.4554 ± 0.0018 | 0.2322 ± 0.0020 | 0.1885 ± 0.0019 | 0.4229 ± 0.0080 | — | — |
| R-GCN | GNN baseline | 0.4596 ± 0.0066 | 0.2343 ± 0.0045 | 0.1901 ± 0.0038 | 0.4196 ± 0.0048 | — | — |
| HAN-style HGAT | GNN baseline | 0.4564 ± 0.0081 | 0.2336 ± 0.0046 | 0.1902 ± 0.0030 | 0.4214 ± 0.0079 | — | — |
| HGT | GNN baseline | 0.4546 ± 0.0063 | 0.2307 ± 0.0032 | 0.1868 ± 0.0022 | 0.4159 ± 0.0110 | — | — |
| SimpleHGN | GNN baseline | 0.4560 ± 0.0021 | 0.2328 ± 0.0025 | 0.1894 ± 0.0024 | 0.4223 ± 0.0107 | — | — |
| Elastic-HGAT (λ in attention only) | Elastic-attention baseline | 0.4591 ± 0.0075 | 0.2309 ± 0.0040 | 0.1853 ± 0.0029 | 0.4123 ± 0.0087 | 0.3922 ± 0.1143 | — |
| ElastiMatch v1 (HGAT) | ElastiMatch | 0.5471 ± 0.0004 | 0.2875 ± 0.0010 | 0.2289 ± 0.0011 | 0.5252 ± 0.0046 | 0.8709 ± 0.0175 | 0.4324 ± 0.0283 |
| ElastiMatch-HGT | ElastiMatch | 0.5401 ± 0.0021 | 0.2838 ± 0.0011 | 0.2264 ± 0.0013 | 0.5129 ± 0.0082 | 0.7927 ± 0.0548 | 0.4708 ± 0.2032 |
| ElastiMatch-SimpleHGN | ElastiMatch | 0.5367 ± 0.0042 | 0.2812 ± 0.0028 | 0.2244 ± 0.0021 | 0.5051 ± 0.0037 | 0.8007 ± 0.0673 | 0.4884 ± 0.1555 |
| ElastiMatch-LightGCN | ElastiMatch | 0.4945 ± 0.0016 | 0.2585 ± 0.0020 | 0.2091 ± 0.0024 | 0.4928 ± 0.0090 | 0.8772 ± 0.0252 | -0.0120 ± 0.0058 |
| **ElastiMatch v2 (full)** | ElastiMatch | 0.5423 ± 0.0034 | 0.2848 ± 0.0032 | 0.2269 ± 0.0029 | 0.5170 ± 0.0044 | 0.8209 ± 0.0419 | 0.4018 ± 0.0710 |
| v2 − LightGCN CF branch | v2 ablation | 0.5416 ± 0.0061 | 0.2835 ± 0.0043 | 0.2257 ± 0.0033 | 0.5170 ± 0.0055 | 0.8287 ± 0.0562 | 0.4225 ± 0.0877 |
| v2 − mixed-logit δ | v2 ablation | 0.5424 ± 0.0041 | 0.2849 ± 0.0034 | 0.2269 ± 0.0029 | 0.5168 ± 0.0044 | 0.8088 ± 0.0435 | 0.3773 ± 0.0700 |
| v2 − spline → linear | v2 ablation | 0.5423 ± 0.0033 | 0.2849 ± 0.0030 | 0.2270 ± 0.0027 | 0.5167 ± 0.0043 | 0.8209 ± 0.0420 | 0.4022 ± 0.0714 |
| v2 − contrastive reg. | v2 ablation | 0.5470 ± 0.0013 | 0.2864 ± 0.0006 | 0.2273 ± 0.0003 | 0.5223 ± 0.0043 | 0.7945 ± 0.1360 | 0.4510 ± 0.0856 |
| v2 − seed anchors | v2 ablation | 0.5429 ± 0.0021 | 0.2845 ± 0.0019 | 0.2263 ± 0.0017 | 0.5171 ± 0.0021 | 0.8243 ± 0.0412 | 0.4017 ± 0.0699 |
| v2 − elastic attention | v2 ablation | 0.5414 ± 0.0045 | 0.2842 ± 0.0035 | 0.2264 ± 0.0030 | 0.5156 ± 0.0069 | 0.8229 ± 0.0399 | 0.4266 ± 0.0566 |
| v2 − elastic utility head | v2 ablation | 0.4557 ± 0.0025 | 0.2312 ± 0.0003 | 0.1871 ± 0.0011 | 0.4207 ± 0.0030 | 0.5159 ± 0.0778 | — |
| v2 global λ | v2 ablation | 0.5196 ± 0.0100 | 0.2712 ± 0.0065 | 0.2171 ± 0.0048 | 0.4927 ± 0.0017 | — | — |
| v2 − choice loss (→ BPR) | v2 ablation | 0.5271 ± 0.0024 | 0.2766 ± 0.0019 | 0.2219 ± 0.0023 | 0.5024 ± 0.0003 | 0.8406 ± 0.0553 | 0.4515 ± 0.0887 |

![](fig_bench.png)

## 2. Cold-start strategies (Recall@10)

| name                               |   inductive |   seed IDW |   blend |
|:-----------------------------------|------------:|-----------:|--------:|
| ElastiMatch v1 (HGAT)              |      0.5252 |     0.4963 |  0.5127 |
| ElastiMatch v2 (full)              |      0.517  |     0.4744 |  0.4925 |
| ElastiMatch-HGT                    |      0.5129 |     0.4551 |  0.4799 |
| ElastiMatch-LightGCN               |      0.4928 |     0.4986 |  0.5104 |
| ElastiMatch-SimpleHGN              |      0.5051 |     0.4741 |  0.4987 |
| Elastic-HGAT (λ in attention only) |      0.4123 |     0.3841 |  0.4193 |
| GAT                                |      0.4229 |     0.3826 |  0.4137 |
| HAN-style HGAT                     |      0.4214 |     0.3766 |  0.4153 |
| HGT                                |      0.4159 |     0.3813 |  0.4053 |
| LightGCN                           |      0.3877 |     0.41   |  0.4112 |
| MF-BPR                             |      0.4019 |     0.3872 |  0.41   |
| NGCF                               |      0.4133 |     0.385  |  0.3989 |
| R-GCN                              |      0.4196 |     0.3778 |  0.4122 |
| SimpleHGN                          |      0.4223 |     0.3799 |  0.416  |
| Wide&Deep                          |      0.5112 |     0.4756 |  0.4914 |
| v2 global λ                        |      0.4927 |     0.4548 |  0.4782 |
| v2 − LightGCN CF branch            |      0.517  |     0.465  |  0.489  |
| v2 − choice loss (→ BPR)           |      0.5024 |     0.4401 |  0.4619 |
| v2 − contrastive reg.              |      0.5223 |     0.4941 |  0.5099 |
| v2 − elastic attention             |      0.5156 |     0.474  |  0.4936 |
| v2 − elastic utility head          |      0.4207 |     0.3855 |  0.4131 |
| v2 − mixed-logit δ                 |      0.5168 |     0.4744 |  0.4931 |
| v2 − seed anchors                  |      0.5171 |     0.4664 |  0.4923 |
| v2 − spline → linear               |      0.5167 |     0.4747 |  0.4925 |

## 3. Stress tests (model misspecification)

Share of the nearest → oracle gap closed:

| name                               | base   | nonlinear   | interaction   | hidden_lambda   | noisy   | sparse   |
|:-----------------------------------|:-------|:------------|:--------------|:----------------|:--------|:---------|
| Wide&Deep                          | 45%    | 1%          | 22%           | 62%             | 40%     | 27%      |
| LightGCN                           | -36%   | -142%       | -81%          | -42%            | -106%   | -44%     |
| HGT                                | -16%   | -114%       | -59%          | -24%            | -56%    | -22%     |
| Elastic-HGAT (λ in attention only) | -13%   | -103%       | -63%          | -19%            | -70%    | -23%     |
| ElastiMatch v1 (HGAT)              | 61%    | 15%         | 42%           | 67%             | 79%     | 58%      |
| ElastiMatch v2 (full)              | 57%    | 3%          | 28%           | 61%             | 53%     | 41%      |

Raw Recall@10:

| name                               |   base |   nonlinear |   interaction |   hidden_lambda |   noisy |   sparse |
|:-----------------------------------|-------:|------------:|--------------:|----------------:|--------:|---------:|
| Nearest                            | 0.4742 |      0.5601 |        0.5006 |          0.5027 |  0.441  |   0.4682 |
| Wide&Deep                          | 0.5287 |      0.5612 |        0.5241 |          0.6039 |  0.4584 |   0.5034 |
| LightGCN                           | 0.4309 |      0.4133 |        0.4158 |          0.4341 |  0.3947 |   0.4092 |
| HGT                                | 0.4546 |      0.4424 |        0.4394 |          0.4632 |  0.4166 |   0.439  |
| Elastic-HGAT (λ in attention only) | 0.4591 |      0.4537 |        0.4344 |          0.4724 |  0.4103 |   0.4372 |
| ElastiMatch v1 (HGAT)              | 0.5471 |      0.5759 |        0.5447 |          0.6124 |  0.4756 |   0.5458 |
| ElastiMatch v2 (full)              | 0.5423 |      0.5629 |        0.5294 |          0.6027 |  0.4641 |   0.5231 |
| Oracle                             | 0.5947 |      0.6635 |        0.605  |          0.6663 |  0.4847 |   0.6012 |

![](fig_stress.png)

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
