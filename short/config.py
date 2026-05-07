from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


M4_HORIZONS = {
    "Yearly": 6,
    "Quarterly": 8,
    "Monthly": 18,
    "Weekly": 13,
    "Daily": 14,
    "Hourly": 48,
}

M4_SEASONALITY = {
    "Yearly": 1,
    "Quarterly": 4,
    "Monthly": 12,
    "Weekly": 1,
    "Daily": 1,
    "Hourly": 24,
}

# 推荐 lookback。也可以命令行覆盖。
M4_LOOKBACK = {
    # M4 short-term series benefit from slightly longer history than the previous version.
    # The statistical anchor still uses the full available insample series.
    "Yearly": 24,
    "Quarterly": 40,
    "Monthly": 60,
    "Weekly": 52,
    "Daily": 70,
    "Hourly": 168,
}


@dataclass
class DataConfig:
    data_root: str
    subset: str = "Yearly"
    lookback: int = 0
    horizon: int = 0
    scale: bool = True
    batch_size: int = 256
    num_workers: int = 4
    drop_last: bool = True
    # 每条序列最多取多少个训练窗口。M4 序列多，全部滑窗会很慢。
    max_windows_per_series: int = 8
    # 至少需要 lookback+horizon；不足时会左侧 padding。
    pad_short_series: bool = True


@dataclass
class CausalConfig:
    # M4 是单变量序列，没有变量间因果图；这里保留同样配置接口，训练时使用 identity hypergraph。
    max_hyperedge_size: int = 2
    tau_candidates: List[float] = field(default_factory=lambda: [0.55, 0.65, 0.75])
    pairwise_l1: float = 5e-5
    pairwise_acyclic: float = 5e-4
    pairwise_epochs: int = 2
    pairwise_lr: float = 1e-3
    candidate_neighbor_limit: int = 1
    scorer_train_fraction: float = 0.30
    masking_fraction: float = 0.18
    base_proxy_batches: int = 1
    hypergraph_refine_every: int = 0
    scorer_epochs: int = 2
    scorer_batch_size: int = 128
    scalable_pairwise_threshold: int = 64
    scalable_pairwise_top_k: int = 1
    scalable_pairwise_samples: int = 2048
    max_hypergraph_candidates: int = 256


@dataclass
class PriorConfig:
    ontology_hidden_dim: int = 64
    ontology_layers: int = 1
    use_frozen_gpt2: bool = True
    use_frozen_bert: bool = False
    bert_model_name: str = "bert-base-uncased"
    gpt2_model_name: str = "gpt2"
    bert_local_path: Optional[str] = None
    gpt2_local_path: Optional[str] = None
    local_files_only: bool = True
    prior_proj_dim: int = 128
    scorer_hidden_dim: int = 64
    semantic_batch_size: int = 64


@dataclass
class ModelConfig:
    d_model: int = 96
    n_heads: int = 4
    ff_dim: int = 192
    num_layers: int = 1
    dropout: float = 0.08
    max_hyper_neighbors: int = 1
    use_history_residual: bool = True
    use_instance_norm: bool = False
    causal_residual_scale: float = 0.015
    forecast_clip_value: float = 6.0
    forecast_delta_clip_value: float = 3.5


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    patience: int = 8
    min_epochs: int = 8
    grad_clip: float = 0.8
    alpha_causal: float = 0.0

    beta_cf: float = 0.0
    cf_start_epoch: int = 80
    cf_ramp_epochs: int = 30
    cf_prob: float = 0.0
    cf_intervention_scale: float = 0.04
    cf_invariance_weight: float = 1.0
    cf_reachable_weight: float = 0.05
    cf_effect_weight: float = 0.01
    cf_max_effect: float = 0.80

    seed: int = 42
    device: str = "cpu"
    mixed_precision: bool = False
    save_dir: str = "./outputs_short"

    use_tps: bool = True
    tps_prob: float = 0.08
    tps_alpha: float = 0.10
    tps_patch_len: int = 8
    tps_stride: int = 4
    tps_start_epoch: int = 0
    tps_end_epoch: int = 10

    # M4 训练主要优化 sMAPE/MASE 对应的稳定目标；评估输出 sMAPE、MASE、OWA。
    mse_weight: float = 0.05
    mae_weight: float = 0.25
    smape_weight: float = 0.45
    mase_like_weight: float = 0.25
    diff_weight: float = 0.02
    pred_bound_weight: float = 0.003
    delta_bound_weight: float = 0.004
    use_val_calibration: bool = True


@dataclass
class ExperimentConfig:
    data: DataConfig
    causal: CausalConfig = field(default_factory=CausalConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    subsets: List[str] = field(default_factory=lambda: ["Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly"])
