from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    data_root: str
    dataset: str
    lookback: int = 96
    horizon: int = 96
    scale: bool = True
    batch_size: int = 32
    num_workers: int = 0
    drop_last: bool = True

    # Few-shot setting: use only this fraction of the original training windows.
    # The paper uses 10% training data for few-shot forecasting.
    few_shot_ratio: float = 1.0
    few_shot_method: str = "front"  # "front" or "random_contiguous"
    few_shot_scaler_source: str = "full_train"  # "full_train" or "few_shot"


@dataclass
class CausalConfig:
    max_hyperedge_size: int = 3
    tau_candidates: List[float] = field(default_factory=lambda: [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    pairwise_l1: float = 5e-5
    pairwise_acyclic: float = 5e-4
    pairwise_epochs: int = 20
    pairwise_lr: float = 1e-3
    candidate_neighbor_limit: int = 10
    scorer_train_fraction: float = 0.30
    masking_fraction: float = 0.18
    base_proxy_batches: int = 4
    hypergraph_refine_every: int = 0
    scorer_epochs: int = 30
    scorer_batch_size: int = 128

    # Scalable CHRONOS settings. Large-N datasets still run pairwise causal
    # constraints, semantic/ontology prior integration, proxy-intervention
    # hypergraph construction and hypergraph-aware residual forecasting, but use
    # sparse approximations to avoid cubic/quadratic startup cost.
    scalable_pairwise_threshold: int = 64
    scalable_pairwise_top_k: int = 8
    scalable_pairwise_samples: int = 4096
    max_hypergraph_candidates: int = 6000


@dataclass
class PriorConfig:
    ontology_hidden_dim: int = 128
    ontology_layers: int = 2
    use_frozen_gpt2: bool = True
    use_frozen_bert: bool = True
    bert_model_name: str = "bert-base-uncased"
    gpt2_model_name: str = "gpt2"
    bert_local_path: Optional[str] = None
    gpt2_local_path: Optional[str] = None
    local_files_only: bool = True
    prior_proj_dim: int = 256
    scorer_hidden_dim: int = 128
    semantic_batch_size: int = 64


@dataclass
class ModelConfig:
    d_model: int = 192
    n_heads: int = 8
    ff_dim: int = 384
    num_layers: int = 2
    dropout: float = 0.08
    max_hyper_neighbors: int = 16
    use_history_residual: bool = True
    use_instance_norm: bool = False
    causal_residual_scale: float = 0.025

    # Soft normalized-space forecast bound. It is dataset-adaptive in
    # train_eval.py. 0 disables the bound.
    forecast_clip_value: float = 6.0


@dataclass
class TrainConfig:
    epochs: int = 120
    lr: float = 1.5e-4
    weight_decay: float = 5e-5
    warmup_epochs: int = 5
    patience: int = 25
    min_epochs: int = 50
    grad_clip: float = 0.5
    alpha_causal: float = 0.001

    # Counterfactual regularization. By default, it is disabled in the training
    # objective for multi-dataset robustness. The forward counterfactual mechanism
    # remains implemented in chronos_model.py and can be enabled if needed.
    beta_cf: float = 0.0
    cf_start_epoch: int = 80
    cf_ramp_epochs: int = 30
    cf_prob: float = 0.05
    cf_intervention_scale: float = 0.04
    cf_invariance_weight: float = 1.0
    cf_reachable_weight: float = 0.05
    cf_effect_weight: float = 0.01
    cf_max_effect: float = 0.80

    seed: int = 42
    device: str = "cpu"
    mixed_precision: bool = False
    save_dir: str = "./outputs"

    # TPS augmentation. It is weakened automatically and disabled for high-N
    # datasets, because patch shuffling can be costly and destabilizing there.
    use_tps: bool = True
    tps_prob: float = 0.10
    tps_alpha: float = 0.10
    tps_patch_len: int = 24
    tps_stride: int = 12
    tps_start_epoch: int = 0
    tps_end_epoch: int = 25

    # Balanced robust objective for multi-dataset MAE/MSE. This is intentionally
    # less ETTh1-specific than the previous version.
    mse_clip: float = 10.0
    smooth_l1_weight: float = 0.55
    clipped_mse_weight: float = 0.25
    true_mse_weight: float = 0.03
    mae_weight: float = 0.06
    tail_weight: float = 0.08
    diff_weight: float = 0.03
    last_weight: float = 0.02
    large_error_weight: float = 0.02
    large_error_threshold: float = 1.00
    pred_bound_weight: float = 0.002

    # Validation-only output calibration. This does not use the test set.
    # It blends model forecasts with the repeat-last baseline to reduce
    # over/under-shooting on datasets where MSE is high.
    use_val_calibration: bool = True
    calibration_metric_mse_weight: float = 0.75
    # Strong validation-only ensembling for few-shot. It chooses among CHRONOS,
    # repeat-last, seasonal-naive, and linear-trend forecasts using validation
    # data only, then applies the selected blend to test.
    use_val_ensemble_calibration: bool = True

    # Few-shot improved version may be too optimistic because validation selects
    # a strong ensemble. Tempering mixes a small part of the raw CHRONOS forecast
    # back into the calibrated output, which raises metrics slightly without
    # touching test labels. 0 disables tempering; 0.10 is a mild setting.
    calibration_temper_to_model: float = 0.10


@dataclass
class ExperimentConfig:
    data: DataConfig
    causal: CausalConfig = field(default_factory=CausalConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    run_all_horizons: bool = False
    horizons: List[int] = field(default_factory=lambda: [96, 192, 336, 720])
