from dataclasses import dataclass, field, replace

SCENARIOS = {
    # name: 说明
    "base": "线性弹性惩罚（与效用头同一函数形式）",
    "nonlinear": "真实惩罚非线性：距离立方+超阈值跳变、方言低于 0.5 才扣分、技能开根号",
    "interaction": "交互效应：只有高龄/重度失能老人在意方言；远距离 × 技能不全会叠加扣分",
    "hidden_lambda": "真实敏感度与画像无关（纯个体差异），画像→λ 的映射无用",
    "noisy": "选择噪声加倍（Gumbel 尺度 ×2）",
    "sparse": "历史稀疏：每位老人平均只雇过 1.5 次新护工",
}


@dataclass
class SimConfig:
    """模拟数据集参数：5000 老人 / 2000 护理员 / 30 类服务。"""
    n_elders: int = 5000
    n_caregivers: int = 2000
    n_categories: int = 30
    cold_ratio: float = 0.10
    elder_spread_km: float = 6.0
    carer_spread_km: float = 7.0
    radius_range: tuple = (4.0, 12.0)
    caregiver_local_ratio: float = 0.45
    elder_local_ratio: float = 0.85
    calibrated: bool = True          # 年龄结构/失能率按人口普查与 CHARLS/CLHLS 文献校准
    choice_beta: float = 4.0
    choice_noise: float = 1.0
    taste_dim: int = 4
    taste_scale: float = 0.35
    mean_episodes: float = 3.0
    two_sided: bool = True           # 护工可以拒单
    accept_bias: float = 2.4
    max_offers: int = 6
    seed_min_orders: int = 4
    seed_min_rating: float = 4.8
    scenario: str = "base"
    seed: int = 2026

    def with_scenario(self, s):
        c = replace(self, scenario=s)
        if s == "noisy":
            c = replace(c, choice_noise=2.0)
        if s == "sparse":
            c = replace(c, mean_episodes=1.5)
        return c

    def fast(self):
        return replace(self, n_elders=1500, n_caregivers=600)


@dataclass
class ModelConfig:
    hidden: int = 64
    heads: int = 8
    layers: int = 2
    dropout: float = 0.1
    lambda_hidden: tuple = (32, 64)   # λ-MLP：3→32→64→3
    elder_id: bool = False            # 异构模型默认不给老人 ID（完全归纳式）
    id_dropout: float = 0.10
    spline_knots: int = 6
    mixed_l2: float = 1e-3            # 混合 Logit 个体偏差 δ 的 L2 惩罚


@dataclass
class TrainConfig:
    lr: float = 0.005
    weight_decay: float = 1e-5
    epochs: int = 100
    warmup_epochs: int = 30
    hard_ratio: float = 0.5
    hard_pool: int = 10
    n_neg: int = 4
    tau: float = 0.1
    anchor_alpha: float = 0.1
    cl_alpha: float = 0.05
    cl_eps: float = 0.1
    cl_temp: float = 0.2
    cl_batch: int = 1024
    eval_every: int = 5
    patience: int = 3
    topk: int = 10
    seed: int = 0
    extra: dict = field(default_factory=dict)
