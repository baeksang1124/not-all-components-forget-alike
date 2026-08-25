"""
V/O rollback to the ORIGINAL pretrained weights, vs. to the Wiki-end checkpoint.

The paper's rollback experiments use the Wiki-end checkpoint as the reference
state. This script asks what happens with the original pretrained weights as
the reference instead, which separates restoration of learned content from
removal of accumulated drift.

H1 (paper claim): recovery = restoration of Wiki-specific content acquired
    during CPT -> orig rollback should recover much less than Wiki-end.
H2 (alternative): recovery = removal of generic drift -> orig ~ Wiki-end.

Protocol identical to compute_vo_rollback_all_domains_v2.py (same eval sets,
same checkpoints, same compute_ppl) with one added condition.
Reported in Appendix J.2.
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
OUTPUT_PATH = OUTPUT_DIR / "vo_rollback_orig_vs_wiki.json"
DEVICE = "cuda"
SEEDS = [42, 1, 7]

config = Config()

def main():
    from phase2_domains import DOMAIN_CONFIGS, select_domain_configs
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    domain_cfgs = select_domain_configs(DOMAIN_CONFIGS)
    domain_names = [d["name"] for d in domain_cfgs]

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

    # Original pretrained V/O weights (shared across seeds)
    orig_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    orig_sd = {n: p.clone() for n, p in orig_model.state_dict().items()
               if "v_proj" in n or "o_proj" in n}
    print(f"Original V/O tensors: {len(orig_sd)}")

    # Context: pretrained model PPL on the same eval sets (once)
    orig_model.to(DEVICE)
    pretrained_ppls = {name: round(compute_ppl(orig_model, loader, DEVICE, max_batches=60), 2)
                       for name, loader in eval_loaders.items()}
    print(f"pretrained_ref: {' '.join(f'{k}={v:.1f}' for k, v in pretrained_ppls.items())}")
    orig_model.to("cpu"); del orig_model; torch.cuda.empty_cache()

    results = {"pretrained_ref": pretrained_ppls}

    for seed in SEEDS:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}", flush=True)
        run_dir = sorted(EXPERIMENTS_DIR.glob(f"forgetting_end_pubmed_stress_layers32_seed{seed}_*"))[0]
        final_ckpt = torch.load(run_dir / "ckpt_PubMed_task_boundary_87888.pt", map_location="cpu")["model"]
        wiki_ckpt = torch.load(run_dir / "ckpt_Wiki_task_boundary_14648.pt", map_location="cpu")["model"]

        conds = {
            "baseline": final_ckpt,
            "vo_rollback_wiki": {**final_ckpt, **{n: wiki_ckpt[n] for n in wiki_ckpt
                                                  if "v_proj" in n or "o_proj" in n}},
            "vo_rollback_orig": {**final_ckpt, **orig_sd},
        }

        seed_results = {}
        for cond_name, state in conds.items():
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
            model.load_state_dict(state, strict=True)
            model.to(DEVICE)
            ppls = {name: round(compute_ppl(model, loader, DEVICE, max_batches=60), 2)
                    for name, loader in eval_loaders.items()}
            seed_results[cond_name] = ppls
            print(f"  {cond_name}: {' '.join(f'{k}={v:.1f}' for k, v in ppls.items())}", flush=True)
            model.to("cpu"); del model; torch.cuda.empty_cache()

        results[f"seed{seed}"] = seed_results
        del final_ckpt, wiki_ckpt

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY (PPL diff vs endpoint baseline; negative = recovery)\n{'='*60}")
    for d in domain_names:
        if d not in results["seed42"]["baseline"]:
            continue
        wiki_d, orig_d = [], []
        for s in SEEDS:
            k = f"seed{s}"
            b = results[k]["baseline"][d]
            wiki_d.append(results[k]["vo_rollback_wiki"][d] - b)
            orig_d.append(results[k]["vo_rollback_orig"][d] - b)
        print(f"  {d:<8} wiki-end: {np.mean(wiki_d):+.2f}±{np.std(wiki_d):.2f}   "
              f"orig: {np.mean(orig_d):+.2f}±{np.std(orig_d):.2f}")
    print(f"\n  (pretrained_ref Wiki PPL = {pretrained_ppls.get('Wiki')})")

if __name__ == "__main__":
    main()
