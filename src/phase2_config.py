from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2_common import env_bool, env_float, env_int, env_int_list, resolve_cache_dir
else:
    from .phase2_common import env_bool, env_float, env_int, env_int_list, resolve_cache_dir


# Fallbacks used only when SMOLLM_CACHE_DIR / SMOLLM_RAW_DATA_ROOT are unset.
# cpt_env.setup() normally sets both from CPT_CACHE_DIR / CPT_RAW_DATA_ROOT.
DEFAULT_CACHE_DIR = str(Path(__file__).resolve().parents[1] / "data" / "hf_cache")
DEFAULT_RAW_DATA_ROOT = str(Path(__file__).resolve().parents[1] / "data" / "raw")


@dataclass
class Config:
    model_name: str = "HuggingFaceTB/SmolLM2-360M"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    max_length: int = 256
    train_tokens_per_task: int = 15_000_000
    eval_samples: int = 300
    eval_max_batches: int = 60

    batch_size: int = 4
    gradient_accumulation: int = 2
    lr: float = 5e-4
    warmup_steps: int = 100
    weight_decay: float = 1e-4

    eval_every: int = 300
    snapshot_every: int = 100
    save_every: int = 5000
    checkpoint_mode: str = "limited"
    checkpoint_keep_last: int = 2
    checkpoint_local_steps: Optional[List[int]] = None
    checkpoint_global_steps: Optional[List[int]] = None
    checkpoint_save_task_boundaries: bool = True
    training_eval_include_future_domains: bool = False
    tokenizer_batch_size: int = 32
    dev_mode: bool = False
    dev_train_tokens_per_task: int = 3_000_000

    tau_init_steps: int = 500
    cusum_min_init_points: int = 12
    cusum_post_init_cooldown_updates: int = 2
    cusum_min_detection_steps: int = 4000
    cusum_slack_multiplier: float = 0.5
    cusum_threshold_multiplier: float = 3.0

    forgetting_beta: float = 2.0
    forgetting_ma_window: int = 5
    forgetting_ignore_steps: int = 4000
    forgetting_delta_abs: float = 2.0
    forgetting_delta_rel: float = 0.10
    forgetting_k_consecutive: int = 2
    auto_calibrate_forgetting: bool = True
    calibration_samples: int = 128
    calibration_max_batches: int = 24
    calibration_forgetting_multiplier: float = 3.0
    calibration_mode: str = "pretrain_only"

    iqr_window: int = 20
    iqr_k: float = 2.0
    iqr_count_threshold: int = 5
    rolling_min_ratio_updates: int = 8
    rolling_post_init_cooldown_updates: int = 3
    k_c_consecutive: int = 3

    entropy_bins: int = 50
    min_token_ratio: float = 0.6

    output_dir: str = "phase2_output"
    cache_dir: str = DEFAULT_CACHE_DIR
    raw_data_root: str = DEFAULT_RAW_DATA_ROOT
    plasticity_window: int = 30
    target_layers: Optional[List[int]] = None

    phase2_logging_enabled: bool = False
    phase2_target_layers: Optional[List[int]] = None
    phase2_min_task_idx: int = 1
    phase2_active_local_steps: int = 14000
    phase2_repr_every: int = 1000
    phase2_dynamics_every: int = 100

    repr_stab_enabled: bool = False
    repr_stab_layer: int = 13
    repr_stab_lambda: float = 0.0
    repr_stab_min_task_idx: int = 1
    repr_stab_active_local_steps: int = 8000
    repr_stab_task_indices: Optional[List[int]] = None

    def __post_init__(self) -> None:
        self.model_name = os.environ.get("SMOLLM_MODEL_NAME", self.model_name)
        self.batch_size = env_int("SMOLLM_BATCH_SIZE", self.batch_size)
        self.gradient_accumulation = env_int("SMOLLM_GRADIENT_ACCUMULATION", self.gradient_accumulation)
        self.dev_mode = env_bool("SMOLLM_DEV_MODE", self.dev_mode)
        self.seed = env_int("SMOLLM_SEED", self.seed)
        self.lr = env_float("SMOLLM_LR", self.lr)
        self.dev_train_tokens_per_task = env_int("SMOLLM_DEV_TOKENS", self.dev_train_tokens_per_task)
        self.train_tokens_per_task = env_int("SMOLLM_TRAIN_TOKENS", self.train_tokens_per_task)
        self.eval_samples = env_int("SMOLLM_EVAL_SAMPLES", self.eval_samples)
        self.eval_max_batches = env_int("SMOLLM_EVAL_MAX_BATCHES", self.eval_max_batches)
        self.eval_every = env_int("SMOLLM_EVAL_EVERY", self.eval_every)
        self.snapshot_every = env_int("SMOLLM_SNAPSHOT_EVERY", self.snapshot_every)
        self.save_every = env_int("SMOLLM_SAVE_EVERY", self.save_every)
        self.training_eval_include_future_domains = env_bool(
            "SMOLLM_TRAINING_EVAL_INCLUDE_FUTURE_DOMAINS",
            self.training_eval_include_future_domains,
        )
        self.tokenizer_batch_size = env_int("SMOLLM_TOKENIZER_BATCH_SIZE", self.tokenizer_batch_size)

        self.forgetting_beta = env_float("SMOLLM_FORGETTING_BETA", self.forgetting_beta)
        self.forgetting_ignore_steps = env_int("SMOLLM_FORGETTING_IGNORE_STEPS", self.forgetting_ignore_steps)
        self.forgetting_delta_abs = env_float("SMOLLM_FORGETTING_DELTA_ABS", self.forgetting_delta_abs)
        self.forgetting_delta_rel = env_float("SMOLLM_FORGETTING_DELTA_REL", self.forgetting_delta_rel)
        self.forgetting_k_consecutive = env_int("SMOLLM_FORGETTING_K", self.forgetting_k_consecutive)
        self.auto_calibrate_forgetting = env_bool("SMOLLM_AUTO_CALIBRATE_FORGETTING", self.auto_calibrate_forgetting)
        self.calibration_samples = env_int("SMOLLM_CALIBRATION_SAMPLES", self.calibration_samples)
        self.calibration_max_batches = env_int("SMOLLM_CALIBRATION_MAX_BATCHES", self.calibration_max_batches)
        self.calibration_forgetting_multiplier = env_float(
            "SMOLLM_CALIBRATION_FORGETTING_MULTIPLIER",
            self.calibration_forgetting_multiplier,
        )
        cal_mode = os.getenv("SMOLLM_CALIBRATION_MODE")
        if cal_mode is not None:
            self.calibration_mode = cal_mode

        self.k_c_consecutive = env_int("SMOLLM_KC_CONSECUTIVE", self.k_c_consecutive)
        self.tau_init_steps = env_int("SMOLLM_TAU_INIT_STEPS", self.tau_init_steps)
        self.cusum_min_init_points = env_int("SMOLLM_CUSUM_MIN_INIT_POINTS", self.cusum_min_init_points)
        self.cusum_post_init_cooldown_updates = env_int(
            "SMOLLM_CUSUM_POST_INIT_COOLDOWN_UPDATES",
            self.cusum_post_init_cooldown_updates,
        )
        self.cusum_min_detection_steps = env_int(
            "SMOLLM_CUSUM_MIN_DETECTION_STEPS",
            self.cusum_min_detection_steps,
        )
        self.rolling_min_ratio_updates = env_int(
            "SMOLLM_ROLLING_MIN_RATIO_UPDATES", self.rolling_min_ratio_updates
        )
        self.rolling_post_init_cooldown_updates = env_int(
            "SMOLLM_ROLLING_POST_INIT_COOLDOWN_UPDATES",
            self.rolling_post_init_cooldown_updates,
        )
        self.cusum_threshold_multiplier = env_float(
            "SMOLLM_CUSUM_THRESHOLD_MULTIPLIER", self.cusum_threshold_multiplier
        )

        self.checkpoint_keep_last = env_int("SMOLLM_CKPT_KEEP_LAST", self.checkpoint_keep_last)
        self.checkpoint_local_steps = env_int_list(
            "SMOLLM_CKPT_LOCAL_STEPS", self.checkpoint_local_steps or []
        )
        self.checkpoint_global_steps = env_int_list(
            "SMOLLM_CKPT_GLOBAL_STEPS", self.checkpoint_global_steps or []
        )
        self.checkpoint_save_task_boundaries = env_bool(
            "SMOLLM_CKPT_SAVE_TASK_BOUNDARIES",
            self.checkpoint_save_task_boundaries,
        )
        self.phase2_logging_enabled = env_bool("SMOLLM_PHASE2_LOGGING_ENABLED", self.phase2_logging_enabled)
        self.phase2_target_layers = env_int_list(
            "SMOLLM_PHASE2_TARGET_LAYERS", self.phase2_target_layers or []
        )
        self.phase2_min_task_idx = env_int("SMOLLM_PHASE2_MIN_TASK_IDX", self.phase2_min_task_idx)
        self.phase2_active_local_steps = env_int(
            "SMOLLM_PHASE2_ACTIVE_LOCAL_STEPS", self.phase2_active_local_steps
        )
        self.phase2_repr_every = env_int("SMOLLM_PHASE2_REPR_EVERY", self.phase2_repr_every)
        self.phase2_dynamics_every = env_int("SMOLLM_PHASE2_DYNAMICS_EVERY", self.phase2_dynamics_every)

        self.repr_stab_enabled = env_bool("SMOLLM_REPR_STAB_ENABLED", self.repr_stab_enabled)
        self.repr_stab_layer = env_int("SMOLLM_REPR_STAB_LAYER", self.repr_stab_layer)
        self.repr_stab_lambda = env_float("SMOLLM_REPR_STAB_LAMBDA", self.repr_stab_lambda)
        self.repr_stab_min_task_idx = env_int("SMOLLM_REPR_STAB_MIN_TASK_IDX", self.repr_stab_min_task_idx)
        self.repr_stab_active_local_steps = env_int(
            "SMOLLM_REPR_STAB_ACTIVE_LOCAL_STEPS", self.repr_stab_active_local_steps
        )
        self.repr_stab_task_indices = env_int_list(
            "SMOLLM_REPR_STAB_TASK_INDICES", self.repr_stab_task_indices or []
        )

        self.output_dir = os.getenv("SMOLLM_OUTPUT_DIR", self.output_dir)
        self.cache_dir = resolve_cache_dir(os.getenv("SMOLLM_CACHE_DIR", self.cache_dir))
        self.raw_data_root = os.getenv("SMOLLM_RAW_DATA_ROOT", self.raw_data_root)
        hf_root = Path(self.cache_dir)
        os.environ.setdefault("HF_HOME", str(hf_root))
        os.environ.setdefault("HF_DATASETS_CACHE", str(hf_root / "datasets"))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_root / "hub"))
        os.environ.setdefault("HF_MODULES_CACHE", str(hf_root / "modules"))
        ckpt_mode = os.getenv("SMOLLM_CKPT_MODE")
        if ckpt_mode is not None:
            self.checkpoint_mode = ckpt_mode

        if self.save_every < 1:
            self.save_every = 1
        if self.checkpoint_keep_last < 1:
            self.checkpoint_keep_last = 1
        if self.tokenizer_batch_size < 1:
            self.tokenizer_batch_size = 1
        if self.k_c_consecutive < 1:
            self.k_c_consecutive = 1
        if self.forgetting_k_consecutive < 1:
            self.forgetting_k_consecutive = 1
        if self.forgetting_ignore_steps < 0:
            self.forgetting_ignore_steps = 0
        if self.tau_init_steps < 10:
            self.tau_init_steps = 10
        if self.cusum_min_init_points < 3:
            self.cusum_min_init_points = 3
        if self.cusum_post_init_cooldown_updates < 0:
            self.cusum_post_init_cooldown_updates = 0
        if self.cusum_min_detection_steps < 0:
            self.cusum_min_detection_steps = 0
        if self.rolling_min_ratio_updates < 1:
            self.rolling_min_ratio_updates = 1
        if self.rolling_post_init_cooldown_updates < 0:
            self.rolling_post_init_cooldown_updates = 0
        if self.eval_samples < 16:
            self.eval_samples = 16
        if self.eval_max_batches < 1:
            self.eval_max_batches = 1
        if self.calibration_samples < 16:
            self.calibration_samples = 16
        if self.calibration_max_batches < 1:
            self.calibration_max_batches = 1
        if self.checkpoint_mode not in {"none", "limited"}:
            self.checkpoint_mode = "limited"
        if self.calibration_mode not in {"all_domains", "pretrain_only", "groupwise"}:
            self.calibration_mode = "pretrain_only"
        if self.phase2_repr_every < 1:
            self.phase2_repr_every = 1
        if self.phase2_dynamics_every < 1:
            self.phase2_dynamics_every = 1
        self.phase2_target_layers = sorted(set(self.phase2_target_layers or []))
        self.checkpoint_local_steps = sorted(set(step for step in (self.checkpoint_local_steps or []) if step >= 0))
        self.checkpoint_global_steps = sorted(set(step for step in (self.checkpoint_global_steps or []) if step >= 0))
        if self.phase2_min_task_idx < 0:
            self.phase2_min_task_idx = 0
        if self.phase2_active_local_steps < 1:
            self.phase2_active_local_steps = 1
        if self.repr_stab_active_local_steps < 1:
            self.repr_stab_active_local_steps = 1
        if self.repr_stab_layer < 0:
            self.repr_stab_enabled = False
        if self.repr_stab_lambda < 0.0:
            self.repr_stab_lambda = 0.0
        self.repr_stab_task_indices = sorted(set(self.repr_stab_task_indices or []))

        if self.dev_mode:
            self.train_tokens_per_task = min(self.train_tokens_per_task, self.dev_train_tokens_per_task)
            if self.checkpoint_mode == "limited":
                self.checkpoint_mode = "none"

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.raw_data_root, exist_ok=True)
        os.makedirs(os.environ["HF_DATASETS_CACHE"], exist_ok=True)
        os.makedirs(os.environ["HUGGINGFACE_HUB_CACHE"], exist_ok=True)
        os.makedirs(os.environ["HF_MODULES_CACHE"], exist_ok=True)


def core_settings(config: Config) -> dict:
    return {
        "model_name": config.model_name,
        "device": config.device,
        "seed": config.seed,
        "lr": config.lr,
        "train_tokens_per_task": config.train_tokens_per_task,
        "eval_samples": config.eval_samples,
        "eval_max_batches": config.eval_max_batches,
        "eval_every": config.eval_every,
        "snapshot_every": config.snapshot_every,
        "save_every": config.save_every,
        "checkpoint_mode": config.checkpoint_mode,
        "checkpoint_keep_last": config.checkpoint_keep_last,
        "checkpoint_local_steps": config.checkpoint_local_steps,
        "checkpoint_global_steps": config.checkpoint_global_steps,
        "checkpoint_save_task_boundaries": config.checkpoint_save_task_boundaries,
        "training_eval_include_future_domains": config.training_eval_include_future_domains,
        "tokenizer_batch_size": config.tokenizer_batch_size,
        "dev_mode": config.dev_mode,
        "domain_names_env": os.getenv("SMOLLM_DOMAIN_NAMES"),
        "output_dir": config.output_dir,
        "cache_dir": config.cache_dir,
        "raw_data_root": config.raw_data_root,
        "phase2_target_layers": config.phase2_target_layers,
        "cusum_threshold_multiplier": config.cusum_threshold_multiplier,
        "cusum_slack_multiplier": config.cusum_slack_multiplier,
        "tau_init_steps": config.tau_init_steps,
        "cusum_min_init_points": config.cusum_min_init_points,
        "cusum_post_init_cooldown_updates": config.cusum_post_init_cooldown_updates,
        "cusum_min_detection_steps": config.cusum_min_detection_steps,
        "rolling_min_ratio_updates": config.rolling_min_ratio_updates,
        "rolling_post_init_cooldown_updates": config.rolling_post_init_cooldown_updates,
        "k_c_consecutive": config.k_c_consecutive,
        "forgetting_beta": config.forgetting_beta,
        "forgetting_ignore_steps": config.forgetting_ignore_steps,
        "forgetting_delta_abs": config.forgetting_delta_abs,
        "forgetting_delta_rel": config.forgetting_delta_rel,
        "forgetting_k_consecutive": config.forgetting_k_consecutive,
        "auto_calibrate_forgetting": config.auto_calibrate_forgetting,
        "calibration_samples": config.calibration_samples,
        "calibration_max_batches": config.calibration_max_batches,
        "calibration_forgetting_multiplier": config.calibration_forgetting_multiplier,
        "calibration_mode": config.calibration_mode,
        "repr_stab_enabled": config.repr_stab_enabled,
        "repr_stab_layer": config.repr_stab_layer,
        "repr_stab_lambda": config.repr_stab_lambda,
        "repr_stab_min_task_idx": config.repr_stab_min_task_idx,
        "repr_stab_active_local_steps": config.repr_stab_active_local_steps,
        "repr_stab_task_indices": config.repr_stab_task_indices,
    }
