"""
Per-domain-anchor rollback control.

The paper uses Wiki as its primary prior-domain anchor. This script asks
whether Law, Math, Patent, and ArXiv show the same V/O-selective recovery
profile when each of them is the forgotten prior domain instead.

Design: at the endpoint (PubMed-end), roll back V/O (or Q/K as the selectivity
control) to each domain's own boundary checkpoint, and measure the PPL change
on that anchor domain (and all others). "V/O-selective" = V/O rollback recovers
the anchor domain while Q/K rollback does not.

Protocol identical to compute_vo_rollback_all_domains_v2.py and
compute_vo_rollback_orig_weights.py (same eval sets, checkpoints, compute_ppl).
Reported in Appendix J.1.
Eval-only: no training, no new checkpoints; output = one JSON + log.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import cpt_env
EXPERIMENTS_DIR, OUTPUT_DIR = cpt_env.setup()

import torch, json, numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from phase2_data import load_eval_set
from phase2_eval import compute_ppl
from phase2_config import Config

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M"
OUTPUT_PATH = OUTPUT_DIR / "rollback_all_anchors.json"
DEVICE = "cuda"
SEEDS = [42, 1, 7]
ANCHORS = ["Wiki", "Law", "Math", "Patent", "ArXiv"]  # PubMed = current domain at endpoint

config = Config()

def eval_state(state, eval_loaders):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    ppls = {name: round(compute_ppl(model, loader, DEVICE, max_batches=60), 2)
            for name, loader in eval_loaders.items()}
    model.to("cpu"); del model; torch.cuda.empty_cache()
    return ppls

def main():
    from phase2_domains import DOMAIN_CONFIGS, select_domain_configs
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    domain_cfgs = select_domain_configs(DOMAIN_CONFIGS)

    eval_loaders = {}
    for dcfg in domain_cfgs:
        print(f"Loading eval: {dcfg['name']}...", end=" ", flush=True)
        ds = load_eval_set(
            tokenizer, dcfg,
            num_samples=300, max_length=256, min_token_ratio=0.6,
            cache_dir=config.cache_dir, raw_data_root=config.raw_data_root,
            tokenizer_batch_size=32,
        )
        if len(ds) > 0:
            eval_loaders[dcfg["name"]] = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
            print(f"{len(ds)} samples")
        else:
            print("SKIP")

    results = {}

    for seed in SEEDS:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}", flush=True)
        run_dir = sorted(EXPERIMENTS_DIR.glob(f"forgetting_end_pubmed_stress_layers32_seed{seed}_*"))[0]
        final_ckpt = torch.load(run_dir / "ckpt_PubMed_task_boundary_87888.pt", map_location="cpu")["model"]

        seed_results = {"baseline": eval_state(final_ckpt, eval_loaders)}
        print(f"  baseline: {' '.join(f'{k}={v:.1f}' for k, v in seed_results['baseline'].items())}", flush=True)

        for anchor in ANCHORS:
            ck_path = sorted(run_dir.glob(f"ckpt_{anchor}_task_boundary_*.pt"))[0]
            anchor_ckpt = torch.load(ck_path, map_location="cpu")["model"]

            for tag, keys in [("vo", ("v_proj", "o_proj")), ("qk", ("q_proj", "k_proj"))]:
                state = {**final_ckpt,
                         **{n: anchor_ckpt[n] for n in anchor_ckpt if any(k in n for k in keys)}}
                cond = f"{tag}_rollback_{anchor}"
                seed_results[cond] = eval_state(state, eval_loaders)
                own = seed_results[cond][anchor] - seed_results["baseline"][anchor]
                print(f"  {cond}: own-domain d={own:+.2f} | "
                      f"{' '.join(f'{k}={v:.1f}' for k, v in seed_results[cond].items())}", flush=True)
            del anchor_ckpt

        results[f"seed{seed}"] = seed_results
        del final_ckpt

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY: own-domain PPL diff vs endpoint baseline (neg = recovery)\n{'='*60}")
    print(f"  {'anchor':<8} {'V/O rollback':>16} {'Q/K rollback':>16}")
    for anchor in ANCHORS:
        vo = [results[f"seed{s}"][f"vo_rollback_{anchor}"][anchor] - results[f"seed{s}"]["baseline"][anchor] for s in SEEDS]
        qk = [results[f"seed{s}"][f"qk_rollback_{anchor}"][anchor] - results[f"seed{s}"]["baseline"][anchor] for s in SEEDS]
        print(f"  {anchor:<8} {np.mean(vo):+8.2f}±{np.std(vo):.2f} {np.mean(qk):+8.2f}±{np.std(qk):.2f}")

    print("\n  Cross-domain damage check (V/O rollback, max |diff| on non-anchor domains):")
    for anchor in ANCHORS:
        worst = 0.0
        for s in SEEDS:
            k = f"seed{s}"
            for d in results[k]["baseline"]:
                if d == anchor:
                    continue
                diff = results[k][f"vo_rollback_{anchor}"][d] - results[k]["baseline"][d]
                if abs(diff) > abs(worst):
                    worst = diff
        print(f"  {anchor:<8} worst non-anchor diff: {worst:+.2f}")

if __name__ == "__main__":
    main()
