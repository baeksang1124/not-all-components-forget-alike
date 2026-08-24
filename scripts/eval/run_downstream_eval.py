"""
Downstream evaluation for continual pretraining checkpoints.
Loads .pt checkpoints into SmolLM2-360M and runs lm-eval-harness.

3 conditions × 3 seeds × stress order:
  - Wiki boundary (before forgetting)
  - Final/PubMed boundary (after forgetting, baseline)
  - Final/PubMed boundary (V/O freeze)
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cpt_env

# ── Config ──────────────────────────────────────────────────────
BASE_MODEL = "HuggingFaceTB/SmolLM2-360M"
EXPERIMENTS_DIR, OUTPUT_DIR = cpt_env.setup()
OUTPUT_DIR = OUTPUT_DIR / "downstream"
TASKS = "arc_easy,hellaswag,piqa,winogrande,sciq"
BATCH_SIZE = 16
NUM_FEWSHOT = 0
DEVICE = "cuda"

SEEDS = [42, 1, 7]

# Checkpoint paths per condition
def get_ckpt_paths():
    """Returns list of (label, ckpt_path) tuples."""
    paths = []
    for seed in SEEDS:
        # Find matching baseline stress run
        baseline_dirs = sorted(EXPERIMENTS_DIR.glob(
            f"forgetting_end_pubmed_stress_layers32_seed{seed}_*"
        ))
        vo_freeze_dirs = sorted(EXPERIMENTS_DIR.glob(
            f"forgetting_end_pubmed_stress_vo_freeze_seed{seed}_*"
        ))

        if not baseline_dirs:
            print(f"[WARN] No baseline dir for seed {seed}")
            continue
        if not vo_freeze_dirs:
            print(f"[WARN] No V/O freeze dir for seed {seed}")
            continue

        bdir = baseline_dirs[0]
        vdir = vo_freeze_dirs[0]

        # Wiki boundary = before forgetting
        wiki_ckpt = bdir / "ckpt_Wiki_task_boundary_14648.pt"
        # PubMed boundary = final, after all 6 domains
        final_ckpt = bdir / "ckpt_PubMed_task_boundary_87888.pt"
        # V/O freeze final
        vo_final_ckpt = vdir / "ckpt_PubMed_task_boundary_87888.pt"

        if wiki_ckpt.exists():
            paths.append((f"seed{seed}_wiki_boundary", str(wiki_ckpt)))
        if final_ckpt.exists():
            paths.append((f"seed{seed}_final_baseline", str(final_ckpt)))
        if vo_final_ckpt.exists():
            paths.append((f"seed{seed}_final_vo_freeze", str(vo_final_ckpt)))

    return paths


def load_model_from_ckpt(ckpt_path):
    """Load base model and apply checkpoint state dict."""
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def run_eval(label, ckpt_path):
    """Save model to temp HF dir and run lm_eval."""
    output_path = OUTPUT_DIR / f"{label}.json"
    if output_path.exists():
        print(f"[SKIP] {label} — already exists")
        return

    print(f"\n{'='*60}")
    print(f"Evaluating: {label}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"{'='*60}")

    model = load_model_from_ckpt(ckpt_path)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)

        import lm_eval
        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={tmpdir}",
            tasks=TASKS.split(","),
            batch_size=BATCH_SIZE,
            num_fewshot=NUM_FEWSHOT,
            device=DEVICE,
        )

    # Extract scores
    summary = {"label": label, "ckpt": ckpt_path, "scores": {}}
    for task_name, task_result in results["results"].items():
        # Get the main accuracy metric
        acc_key = None
        for k in ["acc,none", "acc_norm,none", "acc"]:
            if k in task_result:
                acc_key = k
                break
        if acc_key:
            summary["scores"][task_name] = round(task_result[acc_key] * 100, 2)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults for {label}:")
    for task, score in summary["scores"].items():
        print(f"  {task}: {score}%")
    print(f"Saved to {output_path}")

    # Free GPU memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    paths = get_ckpt_paths()
    print(f"Found {len(paths)} checkpoints to evaluate:")
    for label, path in paths:
        print(f"  {label}: {path}")

    if "--dry-run" in sys.argv:
        return

    for label, path in paths:
        run_eval(label, path)

    # Print summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    all_results = []
    for f in sorted(OUTPUT_DIR.glob("*.json")):
        with open(f) as fh:
            all_results.append(json.load(fh))

    if all_results:
        tasks = list(all_results[0]["scores"].keys())
        header = f"{'Condition':<30}" + "".join(f"{t:>12}" for t in tasks)
        print(header)
        print("-" * len(header))
        for r in all_results:
            row = f"{r['label']:<30}"
            for t in tasks:
                row += f"{r['scores'].get(t, '-'):>12}"
            print(row)


if __name__ == "__main__":
    main()
