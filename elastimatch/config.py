from dataclasses import dataclass, field, replace

SCENARIOS = {
    # name: description
    "base": "linear elastic penalty (same functional form as the utility head)",
    "nonlinear": "nonlinear true penalty: cubic distance + jump past a threshold, dialect penalised only below 0.5, square-root skill",
    "interaction": "interaction effects: only old / severely disabled elders care about dialect; distance x missing skills compound",
    "hidden_lambda": "true sensitivities independent of the profile (pure individual heterogeneity); profile -> lambda carries no signal",
    "noisy": "choice noise doubled (Gumbel scale x2)",
    "sparse": "sparse history: each elder hired only 1.5 new caregivers on average",
}


@dataclass
class SimConfig:
    """Simulated dataset: 5000 elders / 2000 caregivers / 30 service categories."""
    n_elders: int = 5000
    n_caregivers: int = 2000
    n_categories: int = 30
    cold_ratio: float = 0.10
    elder_spread_km: float = 6.0
    carer_spread_km: float = 7.0
    radius_range: tuple = (4.0, 12.0)
    caregiver_local_ratio: float = 0.45
    elder_local_ratio: float = 0.85
    calibrated: bool = True          # age structure / disability calibrated to the census and CHARLS/CLHLS literature
    choice_beta: float = 4.0
    choice_noise: float = 1.0
    taste_dim: int = 4
    taste_scale: float = 0.35
    mean_episodes: float = 3.0
    two_sided: bool = True           # caregivers may decline an offer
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
    elder_id: bool = False            # heterogeneous models give elders no ID embedding (fully inductive)
    id_dropout: float = 0.10
    spline_knots: int = 6
    mixed_l2: float = 1e-3            # L2 penalty on the mixed-logit individual deviation delta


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
