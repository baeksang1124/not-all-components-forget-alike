"""
R1 follow-up (ARR rebuttal): MLP gate/up/down decomposed rollback.

Question (Reviewer 1): "What is your justification about considering MLP as a
block not separate components?"

Pre-registered decision rule (defense_plan 2026-07-10):
- A: all sub-components entangled (partial Wiki recovery + real new-domain
     damage) -> block treatment justified, add to R1 response.
- B1: down_proj closer to V/O-like but with clear new-domain damage ->
     write-path narrative extension, spinnable.
- B2: down_proj selective recovery with ~0 damage -> hold for revision,
     keep conceptual answer in R1 response.

Conditions per seed: baseline / mlp_full (sanity: paper Wiki -6.29, new domains
+14~+21) / gate_only / up_only / down_only, all rolled back to Wiki-end.
Protocol identical to compute_vo_rollback_all_domains_v2.py. Eval-only.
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
OUTPUT_PATH = OUTPUT_DIR / "mlp_decomposed_rollback.json"
DEVICE = "cuda"
SEEDS = [42, 1, 7]

CONDS = {
    "mlp_full": ("gate_proj", "up_proj", "down_proj"),
    "gate_only": ("gate_proj",),
    "up_only": ("up_proj",),
    "down_only": ("down_proj",),
}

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
        wiki_ckpt = torch.load(run_dir / "ckpt_Wiki_task_boundary_14648.pt", map_location="cpu")["model"]

        seed_results = {"baseline": eval_state(final_ckpt, eval_loaders)}
        print(f"  baseline: {' '.join(f'{k}={v:.1f}' for k, v in seed_results['baseline'].items())}", flush=True)

        for cond, keys in CONDS.items():
            state = {**final_ckpt,
                     **{n: wiki_ckpt[n] for n in wiki_ckpt if any(k in n for k in keys)}}
            seed_results[cond] = eval_state(state, eval_loaders)
            b = seed_results["baseline"]
            p = seed_results[cond]
            wiki_d = p["Wiki"] - b["Wiki"]
            new_ds = {d: p[d] - b[d] for d in p if d != "Wiki"}
            worst_new = max(new_ds.values())
            print(f"  {cond}: Wiki d={wiki_d:+.2f}, worst new-domain d={worst_new:+.2f} | "
                  f"{' '.join(f'{k}={v:.1f}' for k, v in p.items())}", flush=True)

        results[f"seed{seed}"] = seed_results
        del final_ckpt, wiki_ckpt

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY (3-seed mean±std; Wiki recovery vs worst new-domain damage)\n{'='*60}")
    print(f"  {'condition':<10} {'Wiki diff':>16} {'worst new-domain':>18}")
    ref = {"vo_reference": ("Wiki -5.72±0.08", "+0.76 (paper)")}
    for cond in CONDS:
        wiki_d, worst_d = [], []
        for s in SEEDS:
            k = f"seed{s}"
            b = results[k]["baseline"]
            p = results[k][cond]
            wiki_d.append(p["Wiki"] - b["Wiki"])
            worst_d.append(max(p[d] - b[d] for d in p if d != "Wiki"))
        print(f"  {cond:<10} {np.mean(wiki_d):+8.2f}±{np.std(wiki_d):.2f} {np.mean(worst_d):+10.2f}±{np.std(worst_d):.2f}")
    print("  (V/O reference: Wiki -5.72±0.08, worst new-domain +0.76 — from paper)")

if __name__ == "__main__":
    main()
