"""phase2 execution entry point."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2_common import base_transformer, now_iso, save_json_atomic, set_global_seed
    from phase2_config import Config, core_settings
    from phase2_data import load_calibration_set, load_eval_set
    from phase2_domains import DOMAIN_CONFIGS, select_domain_configs
    from phase2_eval import calibrate_forgetting_thresholds, eval_all_domains
    from phase2_logging import Phase2Logger
    from phase2_plots import save_plots
    from phase2_results import (
        build_task_snapshot,
        save_results,
        save_task_snapshot,
        write_run_status,
    )
    from phase2_tracking import ActivationCapture, DynamicsTracker
    from phase2_train import save_checkpoint, train_one_task
else:
    from .phase2_common import base_transformer, now_iso, save_json_atomic, set_global_seed
    from .phase2_config import Config, core_settings
    from .phase2_data import load_calibration_set, load_eval_set
    from .phase2_domains import DOMAIN_CONFIGS, select_domain_configs
    from .phase2_eval import calibrate_forgetting_thresholds, eval_all_domains
    from .phase2_logging import Phase2Logger
    from .phase2_plots import save_plots
    from .phase2_results import (
        build_task_snapshot,
        save_results,
        save_task_snapshot,
        write_run_status,
    )
    from .phase2_tracking import ActivationCapture, DynamicsTracker
    from .phase2_train import save_checkpoint, train_one_task


@dataclass
class Phase2Workspace:
    root: Path
    src: Path
    notes: Path
    reports: Path
    analysis: Path
    experiments: Path
    configs: Path

    @classmethod
    def from_here(cls) -> "Phase2Workspace":
        root = Path(__file__).resolve().parents[1]
        return cls(
            root=root,
            src=root / "src",
            notes=root / "notes",
            reports=root / "reports",
            analysis=root / "analysis",
            experiments=root / "experiments",
            configs=root / "configs",
        )


def bootstrap_run(config: Config) -> dict:
    active_domains = select_domain_configs(DOMAIN_CONFIGS)
    steps_per_task = config.train_tokens_per_task // (config.batch_size * config.max_length)
    summary = {
        "timestamp": now_iso(),
        "core_settings": core_settings(config),
        "active_domain_order": [d["name"] for d in active_domains],
        "steps_per_task": int(steps_per_task),
        "n_tasks": int(len(active_domains)),
    }
    meta_path = Path(config.output_dir) / "run_meta.json"
    status_path = Path(config.output_dir) / "run_status.json"
    save_json_atomic(str(meta_path), summary)
    save_json_atomic(
        str(status_path),
        {
            "timestamp": now_iso(),
            "status": "bootstrapped",
            "core_settings": core_settings(config),
            "active_domain_order": [d["name"] for d in active_domains],
        },
    )
    return summary


def build_config(ws: Phase2Workspace) -> Config:
    env_output_dir = os.getenv("SMOLLM_OUTPUT_DIR")
    if env_output_dir:
        return Config(output_dir=env_output_dir)
    default_output = ws.experiments / f"run_{now_iso().replace(':', '').replace('+', '_')}"
    return Config(output_dir=str(default_output))


def load_model_and_tokenizer(config: Config):
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        cache_dir=config.cache_dir,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch_dtype,
        cache_dir=config.cache_dir,
    ).to(config.device)

    # === Init from checkpoint state dict (env-gated, default OFF — preserves existing byte-exact behavior) ===
    # SMOLLM_INIT_STATE_DICT: path to a task-boundary ckpt (.pt, {"model": sd}). When set,
    # training starts from those weights (e.g. training only subsequent domains from a Wiki-end anchor).
    init_sd_path = os.getenv("SMOLLM_INIT_STATE_DICT", "").strip()
    if init_sd_path:
        _payload = torch.load(init_sd_path, map_location="cpu")
        _sd = _payload.get("model", _payload) if isinstance(_payload, dict) else _payload
        model.load_state_dict(_sd, strict=True)
        print(f"[init] state dict loaded from {init_sd_path}", flush=True)
        del _payload, _sd

    # === LoRA (peft), env-gated, default OFF — preserves full-regime byte-exact behavior ===
    # If SMOLLM_USE_LORA != "1", peft isn't even imported and existing behavior is unchanged.
    if os.getenv("SMOLLM_USE_LORA", "0") == "1":
        from peft import LoraConfig, TaskType, get_peft_model

        targets = [
            t.strip()
            for t in os.getenv(
                "SMOLLM_LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj"
            ).split(",")
            if t.strip()
        ]
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(os.getenv("SMOLLM_LORA_R", "16")),
            lora_alpha=int(os.getenv("SMOLLM_LORA_ALPHA", "32")),
            lora_dropout=float(os.getenv("SMOLLM_LORA_DROPOUT", "0.0")),
            target_modules=targets,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"[lora] ON  r={lora_cfg.r} alpha={lora_cfg.lora_alpha} "
            f"dropout={lora_cfg.lora_dropout} targets={targets}  "
            f"trainable={n_train:,} / {n_total:,} ({100*n_train/n_total:.3f}%)",
            flush=True,
        )
    return tokenizer, model


def load_eval_and_calibration_loaders(config: Config, tokenizer, active_domains: list[dict]):
    eval_loaders: Dict[str, DataLoader] = {}
    calibration_loaders: Dict[str, DataLoader] = {}

    print("\nLoading eval sets...")
    for dcfg in active_domains:
        print(f"  [{dcfg['name']:10s}] ", end="", flush=True)
        ds = load_eval_set(
            tokenizer,
            dcfg,
            num_samples=config.eval_samples,
            max_length=config.max_length,
            min_token_ratio=config.min_token_ratio,
            cache_dir=config.cache_dir,
            raw_data_root=config.raw_data_root,
            tokenizer_batch_size=config.tokenizer_batch_size,
        )
        if len(ds) == 0:
            print("0 samples — skipping")
            continue

        eval_loaders[dcfg["name"]] = DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"{len(ds)} samples loaded")

        cal_ds = load_calibration_set(
            tokenizer,
            dcfg,
            num_samples=config.calibration_samples,
            max_length=config.max_length,
            min_token_ratio=config.min_token_ratio,
            cache_dir=config.cache_dir,
            raw_data_root=config.raw_data_root,
            tokenizer_batch_size=config.tokenizer_batch_size,
        )
        if len(cal_ds) > 0:
            calibration_loaders[dcfg["name"]] = DataLoader(
                cal_ds,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            print(f"     calibration: {len(cal_ds)} samples")
        else:
            print("     calibration: 0 samples")

    return eval_loaders, calibration_loaders


def print_run_header(config: Config, active_domains: list[dict]) -> int:
    steps_per_task = config.train_tokens_per_task // (config.batch_size * config.max_length)
    est_hours = steps_per_task * len(active_domains) / (8 * 3600)

    print("=" * 65)
    print("SmolLM2-360M  |  Phase 2 sequential training")
    print("=" * 65)
    print(f"  Device   : {config.device}")
    print(f"  Seed     : {config.seed}")
    print(f"  lr       : {config.lr}  (grad_accum={config.gradient_accumulation})")
    print(
        f"  Tokens   : {config.train_tokens_per_task/1e6:.0f}M / task  "
        f"→ {steps_per_task:,} steps / task"
    )
    print(
        f"  CKPT     : mode={config.checkpoint_mode}, keep_last={config.checkpoint_keep_last}"
    )
    print(f"  Est. total: ~{est_hours:.1f}h")
    print(f"  Tasks    : {' → '.join(d['name'] for d in active_domains)}")
    print(f"  Output   : {config.output_dir}")
    return steps_per_task


def main() -> None:
    ws = Phase2Workspace.from_here()
    config = build_config(ws)
    set_global_seed(config.seed)
    active_domains = select_domain_configs(DOMAIN_CONFIGS)
    summary = bootstrap_run(config)
    run_status_path = str(Path(config.output_dir) / "run_status.json")

    write_run_status(
        run_status_path,
        status="running",
        config=config,
        active_domain_order=summary["active_domain_order"],
    )

    print_run_header(config, active_domains)

    print("\nLoading model...")
    tokenizer, model = load_model_and_tokenizer(config)
    num_layers = len(base_transformer(model).model.layers)
    config.target_layers = list(range(num_layers))
    print(
        f"  → {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters | {num_layers} layers"
    )

    eval_loaders, calibration_loaders = load_eval_and_calibration_loaders(
        config, tokenizer, active_domains
    )
    domain_names = list(eval_loaders.keys())

    print("\nEstimating calibration threshold...")
    print(f"  mode: {config.calibration_mode}")
    calibration_summary = calibrate_forgetting_thresholds(
        model,
        calibration_loaders,
        config,
        config.device,
        domain_configs=active_domains,
    )
    config.calibration_summary = calibration_summary
    save_json_atomic(
        str(Path(config.output_dir) / "run_meta.json"),
        {
            "timestamp": now_iso(),
            "core_settings": core_settings(config),
            "active_domain_order": [d["name"] for d in active_domains],
            "calibration_summary": calibration_summary,
        },
    )
    write_run_status(
        run_status_path,
        status="running",
        config=config,
        active_domain_order=[d["name"] for d in active_domains],
        extra={"calibration_summary": calibration_summary},
    )

    print("\nBaseline PPL (pretrained model):")
    baseline = eval_all_domains(
        model, eval_loaders, config.device, max_batches=config.eval_max_batches
    )
    for name, ppl in baseline.items():
        tag = "pretrain" if any(
            d["name"] == name and d["pretrain_included"] for d in active_domains
        ) else "external domain"
        print(f"  {name:12s}: {ppl:8.2f}  [{tag}]")

    tracker = DynamicsTracker(num_layers, config)
    tracker.domain_to_task_idx = {
        dcfg["name"]: idx for idx, dcfg in enumerate(active_domains)
    }
    act_cap = ActivationCapture(
        model,
        config.target_layers,
        entropy_bins=config.entropy_bins,
        dead_neuron_eps=tracker.dead_neuron_eps,
        compute_entropy=False,
        compute_z_metrics=False,
        track_dead_ratio=False,
        entropy_feature_count=64,
    )
    phase2_logger = Phase2Logger(
        config.output_dir,
        enabled=config.phase2_logging_enabled,
        target_layers=(config.phase2_target_layers or [4, 13]),
        min_task_idx=config.phase2_min_task_idx,
        active_local_steps=config.phase2_active_local_steps,
        repr_every=config.phase2_repr_every,
        dynamics_every=config.phase2_dynamics_every,
    )

    all_logs = []
    global_step = 0
    task_boundaries = []

    for task_idx, dcfg in enumerate(active_domains):
        if dcfg["name"] not in eval_loaders:
            print(f"\n[{dcfg['name']}] no eval set → skipping")
            continue

        log, global_step = train_one_task(
            model,
            dcfg,
            tokenizer,
            eval_loaders,
            config,
            tracker,
            act_cap,
            global_step_offset=global_step,
            task_idx=task_idx,
            phase2_logger=phase2_logger,
        )
        all_logs.append(log)
        task_boundaries.append(global_step)

        snap_ppl = eval_all_domains(
            model, eval_loaders, config.device, max_batches=config.eval_max_batches
        )
        snapshot = build_task_snapshot(
            domain_name=dcfg["name"],
            task_idx=task_idx,
            global_step=global_step,
            ppl=snap_ppl,
            tracker=tracker,
        )
        snap_path = save_task_snapshot(config.output_dir, snapshot)
        tracker.record_task_boundary_ppl(
            dcfg["name"], snapshot["ppl"].get(dcfg["name"], float("nan"))
        )

        if config.checkpoint_mode != "none" and config.checkpoint_save_task_boundaries:
            ckpt = save_checkpoint(
                model,
                output_dir=config.output_dir,
                task_name=dcfg["name"],
                local_step=global_step,
                global_step=global_step,
                reason="task_boundary",
            )
            print(f"     boundary ckpt: {ckpt}")

        print(f"\n  done: {dcfg['name']}  → snapshot saved: {snap_path}")
        print("     PPL: " + "  ".join(f"{k}={v:.1f}" for k, v in snap_ppl.items()))

    print("\nSaving...")
    save_results(config, all_logs, tracker, domain_names, baseline)
    save_plots(all_logs, tracker, domain_names, num_layers, config.output_dir, task_boundaries)
    act_cap.remove()
    write_run_status(
        run_status_path,
        status="completed",
        config=config,
        active_domain_order=[d["name"] for d in active_domains],
        extra={
            "results_path": os.path.join(config.output_dir, "results_multitask.json"),
            "plot_path": os.path.join(config.output_dir, "plasticity_multitask.png"),
        },
    )
    print("\nExperiment complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        output_dir = os.getenv("SMOLLM_OUTPUT_DIR", "phase2_output")
        write_run_status(
            os.path.join(output_dir, "run_status.json"),
            status="failed",
            config=Config(output_dir=output_dir),
            active_domain_order=[d["name"] for d in select_domain_configs(DOMAIN_CONFIGS)],
            extra={"error": f"{type(e).__name__}: {e}"},
        )
        raise
