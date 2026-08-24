"""
Compute per-domain PPL for V+O rollback and MLP rollback.
Uses the training code's domain configs and eval pipeline directly.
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
from phase2_domains import DOMAIN_CONFIGS, select_domain_configs

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M"
OUTPUT_PATH = OUTPUT_DIR / "vo_rollback_all_domains.json"
DEVICE = "cuda"
SEEDS = [42, 1, 7]

config = Config()

def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    domain_cfgs = select_domain_configs(DOMAIN_CONFIGS)
    domain_names = [d["name"] for d in domain_cfgs]

    # Build eval loaders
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
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
        run_dir = sorted(EXPERIMENTS_DIR.glob(f"forgetting_end_pubmed_stress_layers32_seed{seed}_*"))[0]
        final_ckpt = torch.load(run_dir / "ckpt_PubMed_task_boundary_87888.pt", map_location="cpu")["model"]
        wiki_ckpt = torch.load(run_dir / "ckpt_Wiki_task_boundary_14648.pt", map_location="cpu")["model"]

        seed_results = {}
        for cond_name in ["baseline", "vo_rollback", "mlp_rollback"]:
            if cond_name == "baseline":
                state = final_ckpt
            elif cond_name == "vo_rollback":
                state = dict(final_ckpt)
                for n in wiki_ckpt:
                    if "v_proj" in n or "o_proj" in n:
                        state[n] = wiki_ckpt[n]
            else:
                state = dict(final_ckpt)
                for n in wiki_ckpt:
                    if "mlp" in n:
                        state[n] = wiki_ckpt[n]

            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
            model.load_state_dict(state, strict=True)
            model.to(DEVICE)

            ppls = {}
            for name, loader in eval_loaders.items():
                ppls[name] = round(compute_ppl(model, loader, DEVICE, max_batches=60), 2)

            seed_results[cond_name] = ppls
            print(f"  {cond_name}: {' '.join(f'{k}={v:.1f}' for k,v in ppls.items())}")
            del model; torch.cuda.empty_cache()

        results[f"seed{seed}"] = seed_results

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for d in domain_names:
        vo, mlp = [], []
        for s in SEEDS:
            k = f"seed{s}"
            b = results[k]["baseline"].get(d, 0)
            vo.append(results[k]["vo_rollback"].get(d, 0) - b)
            mlp.append(results[k]["mlp_rollback"].get(d, 0) - b)
        print(f"  {d:<8} V+O: {np.mean(vo):+.2f}±{np.std(vo):.2f}   MLP: {np.mean(mlp):+.2f}±{np.std(mlp):.2f}")

if __name__ == "__main__":
    main()
