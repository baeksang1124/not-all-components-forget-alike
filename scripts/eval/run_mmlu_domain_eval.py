"""MMLU domain evaluation — baseline / V/O freeze × 3 seeds × 12 MMLU subsets.

Addresses paper §4.6 reviewer feedback (lack of domain-specific downstream eval).

Usage:
  CUDA_VISIBLE_DEVICES=0 python run_mmlu_domain_eval.py --seeds 42
  CUDA_VISIBLE_DEVICES=1 python run_mmlu_domain_eval.py --seeds 1,7

MMLU domain subsets:
  Law: mmlu_professional_law, mmlu_jurisprudence, mmlu_international_law
  Math: mmlu_college_mathematics, mmlu_high_school_mathematics, mmlu_abstract_algebra, mmlu_elementary_mathematics
  Medicine: mmlu_clinical_knowledge, mmlu_medical_genetics, mmlu_anatomy, mmlu_professional_medicine, mmlu_college_medicine
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cpt_env

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M"
EXPERIMENTS_DIR, OUTPUT_DIR = cpt_env.setup()
OUTPUT_DIR = OUTPUT_DIR / "mmlu_domain_eval"

MMLU_TASKS = {
    "Law": [
        "mmlu_professional_law",
        "mmlu_jurisprudence",
        "mmlu_international_law",
    ],
    "Math": [
        "mmlu_college_mathematics",
        "mmlu_high_school_mathematics",
        "mmlu_abstract_algebra",
        "mmlu_elementary_mathematics",
    ],
    "Medicine": [
        "mmlu_clinical_knowledge",
        "mmlu_medical_genetics",
        "mmlu_anatomy",
        "mmlu_professional_medicine",
        "mmlu_college_medicine",
    ],
}
ALL_TASKS = sum(MMLU_TASKS.values(), [])

BATCH_SIZE = 16
NUM_FEWSHOT = 0


def get_ckpt_paths(seeds):
    paths = []
    for seed in seeds:
        baseline_dirs = sorted(EXPERIMENTS_DIR.glob(
            f"forgetting_end_pubmed_stress_layers32_seed{seed}_*"
        ))
        vo_freeze_dirs = sorted(EXPERIMENTS_DIR.glob(
            f"forgetting_end_pubmed_stress_vo_freeze_seed{seed}_*"
        ))
        if not baseline_dirs or not vo_freeze_dirs:
            print(f"[WARN] missing dir for seed={seed}")
            continue
        final = baseline_dirs[0] / "ckpt_PubMed_task_boundary_87888.pt"
        vo_final = vo_freeze_dirs[0] / "ckpt_PubMed_task_boundary_87888.pt"
        if final.exists():
            paths.append((f"seed{seed}_final_baseline", str(final)))
        if vo_final.exists():
            paths.append((f"seed{seed}_final_vo_freeze", str(vo_final)))
    return paths


def load_model(ckpt_path):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model


def run_eval(label, ckpt_path):
    out_path = OUTPUT_DIR / f"{label}.json"
    if out_path.exists():
        print(f"[SKIP] {label}")
        return
    print(f"\n{'='*60}\nEvaluating: {label}\n{ckpt_path}\n{'='*60}", flush=True)

    model = load_model(ckpt_path)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)

        import lm_eval
        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={tmp}",
            tasks=ALL_TASKS,
            batch_size=BATCH_SIZE,
            num_fewshot=NUM_FEWSHOT,
            device="cuda",
        )

    summary = {"label": label, "ckpt": ckpt_path, "scores": {}}
    for tname, tres in results["results"].items():
        acc_key = None
        for k in ["acc,none", "acc_norm,none", "acc"]:
            if k in tres:
                acc_key = k
                break
        if acc_key:
            summary["scores"][tname] = round(tres[acc_key] * 100, 2)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nScores ({label}):")
    for t, s in sorted(summary["scores"].items()):
        print(f"  {t}: {s}%")
    print(f"saved → {out_path}", flush=True)

    del model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=str, required=True,
                   help="comma-separated seeds, e.g. '42' or '1,7'")
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    paths = get_ckpt_paths(seeds)
    print(f"Found {len(paths)} ckpts:")
    for label, path in paths:
        print(f"  {label}: {path}")

    for label, path in paths:
        run_eval(label, path)

    print(f"\n{'='*60}\nDONE\n{'='*60}")


if __name__ == "__main__":
    main()
