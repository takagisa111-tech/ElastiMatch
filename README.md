# ElastiMatch

**Demand-elasticity-aware heterogeneous graph matching for home elderly-care services.**

ElastiMatch matches elders with caregivers on a home-care platform. It filters candidates with hard rules (service radius, certification), encodes elders, caregivers and service categories with an elastic heterogeneous graph attention network, and scores each pair with a discrete-choice utility in which every elder has a learned sensitivity to distance, dialect and skill mismatch. A capacity-constrained assignment stage turns scores into dispatch decisions. Everything is implemented from scratch in pure PyTorch (no DGL / PyG).

On a census-calibrated simulated dataset (5,000 elders, 2,000 caregivers, ~27K orders), ElastiMatch reaches **Recall@10 = 0.547 / NDCG@10 = 0.287**, about **20% / 22% above GNN baselines** (GAT, R-GCN, HGT, SimpleHGN). The learned sensitivities match the simulator's ground truth (Spearman ρ ≈ 0.85).

---

## 一、要解决的问题

居家养老平台要给每位老人派一名护理员。难点有四个：

1. **刚性底线**：超出服务半径、没有对应资质，就绝不能派。
2. **柔性偏好因人而异（需求弹性）**：同样 3 公里，重度失能老人很在意，健康老人无所谓；方言、技能也一样。
3. **双边**：护理员也会挑单，比如嫌远、嫌工作量大、嫌报酬低。
4. **稀疏与冷启动**：大多数老人历史很少，新老人完全没有。

## 二、算法流水线

```
① 刚性过滤   R1 距离 ≤ 服务半径；R2 刚性服务需求 → 资质等级达标        → 可行候选集（平均约 47 人/老人）
② 图编码     异构图：老人 / 护理员 / 服务类目；关系：需求、技能、地理可达（带失配向量）、历史服务
             弹性异构注意力：ẽ = e − Σ_k β_{h,k}·λ_k(老人)·d_k    （每个注意力头有自己的衰减强度）
③ 弹性效用   s(e,c) = ⟨ẑ_e, ẑ_c⟩/τ + b(c) − Σ_k λ_k(e)·φ_k(d_k)
             λ(e) = σ(MLP(年龄, 失能, 收入))     ——  距离 / 方言 / 技能 三维需求敏感度
             训练：选择集似然（多项 Logit）+ 种子锚点；消息边与监督边不相交切分，防止目标边泄漏
④ 派单       容量约束全局分配（匈牙利算法）、双边接单感知、Gale–Shapley 稳定匹配、公平约束
```

v2 在 v1 之上增加了 LightGCN 协同分支、混合 Logit 个体偏差 δ、单调样条扣分 φ、对比正则，均可通过开关组合。

## 三、实现的模型（全部纯 PyTorch 手写）

| 类别 | 模型 |
|---|---|
| 规则 | Popularity、Nearest（最近距离）、Oracle（模拟器真实效用，上界） |
| 经典推荐 | MF-BPR、Wide&Deep（含配对交叉特征） |
| 图推荐 | LightGCN、NGCF |
| 图 / 异构图 | GAT、R-GCN、HAN-style HGAT、HGT、SimpleHGN、Elastic-HGAT（λ 只进注意力） |
| ElastiMatch | v1（HGAT）、-HGT、-SimpleHGN、-LightGCN、v2 完整版及消融 |

## 四、实验结果（基础场景，测试集，种子 0）

| 模型 | Recall@10 | NDCG@10 | 冷启动 Recall@10 | λ 恢复 ρ |
|---|---|---|---|---|
| Nearest（最近距离） | 0.474 | 0.245 | 0.436 | — |
| MF-BPR | 0.438 | 0.223 | 0.401 | — |
| Wide&Deep | 0.532 | 0.279 | 0.521 | — |
| LightGCN / NGCF | 0.428 / 0.429 | 0.217 / 0.217 | 0.407 / 0.412 | — |
| GAT / R-GCN / HAN-style HGAT | 0.457 / 0.455 / 0.456 | 0.234 / 0.232 / 0.233 | 0.42 | — |
| HGT / SimpleHGN | 0.456 / 0.454 | 0.230 / 0.232 | 0.416 / 0.423 | — |
| Elastic-HGAT（λ 只进注意力） | 0.468 | 0.235 | 0.422 | 0.41 |
| **ElastiMatch v1 (HGAT)** | **0.547** | **0.287** | **0.521** | **0.85** |
| ElastiMatch-HGT | 0.541 | 0.283 | 0.516 | 0.73 |
| ElastiMatch-SimpleHGN | 0.541 | 0.284 | 0.508 | 0.79 |
| ElastiMatch-LightGCN | 0.495 | 0.261 | 0.483 | 0.85 |
| ElastiMatch v2（完整版） | 0.539 | 0.282 | 0.513 | 0.81 |
| Oracle（上界） | 0.595 | 0.314 | 0.566 | — |

![](outputs/fig_bench.png)

**主要发现**
- 弹性效用头是增益的主要来源，而且与编码器无关：接到 HGT、SimpleHGN、LightGCN 上分别提升 18.6%、19.1%、15.6%。
- 只把 λ 放进注意力、不进打分时，λ 学不出正确含义（距离维度与真值负相关）；放进效用函数后，λ 与真值的 Spearman ρ ≈ 0.85。
- 新老人无需任何历史即可推荐，冷启动 Recall@10 为 0.521，比最好的图模型基线高约 23%。
- v2 新增的组件（协同分支、混合 Logit、样条）在线性的基础场景下没有额外收益；它们是为非线性 / 稀疏场景准备的，压力测试代码已写好（`python run.py stress`）。
- Wide&Deep 直接使用配对失配特征，是最强的非图基线（0.532），与 ElastiMatch 的差距较小。

![](outputs/fig_lambda.png)

完整结果见 [`outputs/report.md`](outputs/report.md)（含消融、冷启动策略对比、愿意多走几公里的经济学解释、派单实验）。

> 说明：以上为单个随机种子的结果；数据为模拟数据（见下文）。多种子与压力测试可用 `run.py` 续跑。

## 五、数据与验证

公开的订单级居家养老派单数据目前不存在，因此采用"可检验的模拟器 + 真实数据代理验证"：

1. **校准的模拟器**（`elastimatch/simulate.py`）：10 个城市、跨省流动护工、方言分布；年龄结构按第七次人口普查（60–69 岁占 55.83%），失能率参照 CHARLS / CLHLS 文献（约 26%，随年龄上升），平台用户按失能程度有偏抽样。订单由离散选择模型生成，每位老人有真值敏感度 λ*，可直接检验模型学到的参数。护理员可以拒单（双边）。
2. **设定错误压力测试**：非线性、交互效应、λ 与画像无关、高噪声、数据稀疏五种场景。
3. **真实数据代理验证**：Yelp 健康医疗 / 上门服务类商家与评论（适配器 `elastimatch/adapters/yelp.py`，需自行下载数据）。计划接入美团 INFORMS TSL 真实派单数据，用于验证双边派单模块（数据按其 CC BY-NC 4.0 许可自行下载，本仓库不包含）。

## 六、运行

```bash
git clone https://github.com/takagisa111-tech/ElastiMatch.git
cd ElastiMatch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py bench --fast --seeds 0      # 小数据自检（约 2 分钟）
python run.py bench                       # 主对比 + 消融（默认 3 个种子）
python run.py stress                      # 压力测试
python run.py dispatch                    # 派单实验（需先跑 bench 的种子 0）
python run.py yelp --yelp-dir ~/Downloads/yelp_dataset
python analyze.py                         # 生成 outputs/report.md 与图
```

支持多进程并行（`--workers N --threads T`）；中断后重跑会自动跳过已完成的任务。

## 七、目录

```
elastimatch/
  config.py        参数与场景              simulate.py    校准的双边模拟器
  data.py          统一数据格式            graph.py       异构图 + 刚性候选集
  layers.py        全部 GNN 层             models.py      编码器 / λ 模块 / 样条 / 效用头
  train.py         损失与评估              coldstart.py   冷启动
  reciprocal.py    护理员接单模型          assign.py      派单、稳定性与公平性评估
  econ.py          愿意多走几公里（WTT）    experiments.py 实验注册表与并行运行器
  dialect.py       方言互懂度              adapters/yelp.py  真实数据适配器
run.py  analyze.py  outputs/
```

## License

MIT
