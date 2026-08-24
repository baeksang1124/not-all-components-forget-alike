"""Phase 1 — EWC Training Entry Point (Wiki-anchored)

Wraps phase2_main.py with EWC environment variables set.
Reuses Phase 0 Fisher matrix (`fisher_wiki_seed42_n457.pt`) and Wiki-end ckpt as anchor.

EWC penalty:
    L_total = L_task + (λ/2) * Σ_i F_i * (θ_i - θ_i*)²

By default EWC is OFF on task_idx=0 (Wiki) so the model trajectory reaches the anchor naturally;
EWC activates from task_idx=1 (Law) onward.

Variants:
- Full EWC:           --target-pattern ""  (default; all named parameters in Fisher matrix)
- V/O-targeted EWC:   --target-pattern 'self_attn\\.(v_proj|o_proj)'
- Q/K-targeted EWC:   --target-pattern 'self_attn\\.(q_proj|k_proj)'
- MLP-targeted EWC:   --target-pattern 'mlp\\.'

Usage:
  CUDA_VISIBLE_DEVICES=1 python phase1_ewc_train.py \
      --lambda-ewc 5000 --seed 42 --variant-tag full_lam5000

Output dir: experiments_360M_ewc/{variant_tag}_seed{seed}_{timestamp}/
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cpt_env

ROOT = cpt_env.REPO_ROOT
PHASE2_MAIN = ROOT / "src" / "phase2_main.py"
RAW_DIR = cpt_env.RAW_DATA_ROOT
HF_CACHE_DIR = cpt_env.CACHE_DIR
PYTHON_BIN = os.environ.get("PYTHON_BIN", "python")

DEFAULT_FISHER = cpt_env.OUTPUT_DIR / "results" / "fisher_wiki_seed42_n457.pt"
DEFAULT_ANCHOR = cpt_env.EXPERIMENTS_DIR / (
    "forgetting_end_pubmed_stress_layers32_seed42_2026-03-31_234721/"
    "ckpt_Wiki_task_boundary_14648.pt"
)

EXP_DIR = cpt_env.EXPERIMENTS_DIR / "experiments_360M_ewc"
LOG_DIR = cpt_env.OUTPUT_DIR / "logs"

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M"
DOMAIN_ORDER = "Wiki,Law,Math,Patent,ArXiv,PubMed"
TARGET_LAYERS_360M = ",".join(str(i) for i in range(32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda-ewc", type=float, required=True, help="EWC strength λ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant-tag", type=str, required=True,
                        help="Tag for output dir (e.g. full_lam5000, vo_lam5000)")
    parser.add_argument("--target-pattern", type=str, default="",
                        help="Regex on parameter names. Empty = all params in Fisher matrix.")
    parser.add_argument("--fisher-path", type=str, default=str(DEFAULT_FISHER))
    parser.add_argument("--anchor-path", type=str, default=str(DEFAULT_ANCHOR))
    parser.add_argument("--min-task-idx", type=int, default=1,
                        help="EWC activates only when task_idx >= this. 1 = skip Wiki(0), activate from Law(1).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--train-tokens", type=int, default=15_000_000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--domain-names", type=str, default=DOMAIN_ORDER,
                        help="Comma-separated domain order (subset to override for sanity runs)")
    parser.add_argument("--cuda", type=str, default="1",
                        help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--save-ckpts", action="store_true",
                        help="Save task-boundary ckpts (~700MB × 6 = 4.2GB per run)")
    parser.add_argument("--freeze-pattern", type=str, default="",
                        help="Regex on param names to freeze (e.g. 'self_attn\\.(v_proj|o_proj)' for V/O freeze). "
                             "Combine with --target-pattern for hybrid: e.g. Q/K EWC + V/O freeze.")
    parser.add_argument("--freeze-after-step", type=int, default=0,
                        help="Freeze takes effect after this global step (default 0 = from task_idx=1 start).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print command and env without launching")
    args = parser.parse_args()

    if not Path(args.fisher_path).exists():
        sys.exit(f"[ewc] Fisher matrix not found: {args.fisher_path}")
    if not Path(args.anchor_path).exists():
        sys.exit(f"[ewc] Anchor ckpt not found: {args.anchor_path}")

    timestamp = time.strftime("%Y-%m-%d_%H%M%S")
    run_tag = f"ewc_{args.variant_tag}_seed{args.seed}_{timestamp}"
    output_dir = EXP_DIR / run_tag
    log_path = LOG_DIR / f"{run_tag}.log"
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": args.cuda,
        # Model / training
        "SMOLLM_MODEL_NAME": MODEL_NAME,
        "SMOLLM_OUTPUT_DIR": str(output_dir),
        "SMOLLM_DOMAIN_NAMES": args.domain_names,
        "SMOLLM_CACHE_DIR": str(HF_CACHE_DIR),
        "SMOLLM_RAW_DATA_ROOT": str(RAW_DIR),
        "SMOLLM_SEED": str(args.seed),
        "SMOLLM_LR": str(args.lr),
        "SMOLLM_TRAIN_TOKENS": str(args.train_tokens),
        "SMOLLM_EVAL_SAMPLES": "300",
        "SMOLLM_EVAL_MAX_BATCHES": "60",
        "SMOLLM_EVAL_EVERY": "300",
        "SMOLLM_SNAPSHOT_EVERY": "100",
        "SMOLLM_SAVE_EVERY": "999999999",
        "SMOLLM_BATCH_SIZE": str(args.batch_size),
        "SMOLLM_GRADIENT_ACCUMULATION": str(args.gradient_accumulation),
        # Freeze (optional, e.g. hybrid Q/K EWC + V/O freeze)
        "SMOLLM_FREEZE_PATTERN": args.freeze_pattern,
        "SMOLLM_FREEZE_AFTER_STEP": str(args.freeze_after_step),
        # Checkpoint saving
        "SMOLLM_CKPT_MODE": "limited",
        "SMOLLM_CKPT_KEEP_LAST": "0",
        "SMOLLM_CKPT_GLOBAL_STEPS": "",
        "SMOLLM_CKPT_LOCAL_STEPS": "",
        "SMOLLM_CKPT_SAVE_TASK_BOUNDARIES": "1" if args.save_ckpts else "0",
        # Phase2 logging
        "SMOLLM_TOKENIZER_BATCH_SIZE": "32",
        "SMOLLM_PHASE2_LOGGING_ENABLED": "1",
        "SMOLLM_PHASE2_TARGET_LAYERS": TARGET_LAYERS_360M,
        # CUSUM / forgetting detector (use defaults from existing scripts)
        "SMOLLM_CUSUM_THRESHOLD_MULTIPLIER": "3.0",
        "SMOLLM_CUSUM_SLACK_MULTIPLIER": "0.5",
        "SMOLLM_TAU_INIT_STEPS": "500",
        "SMOLLM_CUSUM_MIN_INIT_POINTS": "12",
        "SMOLLM_CUSUM_POST_INIT_COOLDOWN_UPDATES": "2",
        "SMOLLM_CUSUM_MIN_DETECTION_STEPS": "4000",
        "SMOLLM_ROLLING_MIN_RATIO_UPDATES": "8",
        "SMOLLM_ROLLING_POST_INIT_COOLDOWN_UPDATES": "3",
        "SMOLLM_KC_CONSECUTIVE": "3",
        "SMOLLM_FORGETTING_BETA": "2.0",
        "SMOLLM_FORGETTING_IGNORE_STEPS": "4000",
        "SMOLLM_FORGETTING_DELTA_ABS": "9.0434295",
        "SMOLLM_FORGETTING_DELTA_REL": "0.7508429999999999",
        "SMOLLM_FORGETTING_K": "2",
        "SMOLLM_AUTO_CALIBRATE_FORGETTING": "1",
        "SMOLLM_CALIBRATION_SAMPLES": "128",
        "SMOLLM_CALIBRATION_MAX_BATCHES": "24",
        "SMOLLM_CALIBRATION_FORGETTING_MULTIPLIER": "3.0",
        "SMOLLM_CALIBRATION_MODE": "pretrain_only",
        "SMOLLM_REPR_STAB_ENABLED": "0",
        # ============================================================
        # EWC (Wiki-anchored)
        # ============================================================
        "SMOLLM_EWC_LAMBDA": str(args.lambda_ewc),
        "SMOLLM_EWC_FISHER_PATH": str(args.fisher_path),
        "SMOLLM_EWC_ANCHOR_PATH": str(args.anchor_path),
        "SMOLLM_EWC_TARGET_PATTERN": args.target_pattern,
        "SMOLLM_EWC_MIN_TASK_IDX": str(args.min_task_idx),
    })

    print(f"[Phase 1 EWC] run_tag = {run_tag}")
    print(f"[Phase 1 EWC] output_dir = {output_dir}")
    print(f"[Phase 1 EWC] log_path  = {log_path}")
    print(f"[Phase 1 EWC] λ={args.lambda_ewc}, target_pattern={args.target_pattern!r}, "
          f"min_task_idx={args.min_task_idx}")
    print(f"[Phase 1 EWC] fisher: {args.fisher_path}")
    print(f"[Phase 1 EWC] anchor: {args.anchor_path}")

    if args.dry_run:
        print("\n[DRY RUN] would launch:")
        print(f"  {PYTHON_BIN} -u {PHASE2_MAIN}")
        print(f"  CUDA_VISIBLE_DEVICES={args.cuda}")
        for k in ("SMOLLM_EWC_TARGET_PATTERN", "SMOLLM_EWC_LAMBDA",
                  "SMOLLM_EWC_MIN_TASK_IDX", "SMOLLM_FREEZE_PATTERN",
                  "SMOLLM_FREEZE_AFTER_STEP", "SMOLLM_CKPT_SAVE_TASK_BOUNDARIES"):
            print(f"  env[{k}]={env.get(k, '')!r}")
        return

    cmd = [PYTHON_BIN, "-u", str(PHASE2_MAIN)]
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        print(f"[Phase 1 EWC] pid={proc.pid} (foreground, tail -f {log_path} to watch)")
        rc = proc.wait()
        print(f"[Phase 1 EWC] exit code = {rc}")
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
