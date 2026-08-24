"""
Random-subset activation patching control.

For a given POOL of (layer, component) patch points (e.g., 64 V/O tensors),
pick N at random and run paired-forward patching just like activation_patch_vo.py.
Run with multiple seeds to estimate dose-response and assess whether V/O
specificity holds vs. an equally-sized random control from QK.

Pools:
- vo: 32 layers × {v_proj, o_proj} = 64 tensors
- qk: 32 layers × {q_proj, k_proj} = 64 tensors
- vo_qk: 32 × 4 = 128 (for larger experiments)

Usage:
  CUDA_VISIBLE_DEVICES=1 python activation_patch_random_subset.py \
      --seed 42 --direction forward --pool vo --n 32 --rng-seeds 0,1,2 --max-batches 60
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpt_env
EXPERIMENTS_DIR, OUTPUT_DIR = cpt_env.setup()

import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase2_data import load_eval_set
from phase2_eval import compute_ppl
from phase2_config import Config
from phase2_domains import DOMAIN_CONFIGS, select_domain_configs

from activation_patch_vo import (
    BASE_MODEL, EXPERIMENTS_DIR, DEVICE,
    resolve_ckpts, load_model_from_ckpt, get_submodule, run_paired_ppl,
)

RESULTS_DIR = OUTPUT_DIR / "results"
N_LAYERS = 32


def pool_points(pool: str):
    if pool == "vo":
        comps = ["v", "o"]
    elif pool == "qk":
        comps = ["q", "k"]
    elif pool == "vo_qk":
        comps = ["v", "o", "q", "k"]
    else:
        raise ValueError(pool)
    return [(li, c) for li in range(N_LAYERS) for c in comps]


class RandomSubsetRunner:
    def __init__(self, source_model, target_model, selected):
        self.source = source_model
        self.target = target_model
        self.selected = selected  # list of (layer_idx, comp_letter)
        self.cache = {}
        self._handles = []

    def install(self):
        for li, c in self.selected:
            path = ("self_attn", f"{c}_proj")
            s_mod = get_submodule(self.source.model.layers[li], path)
            t_mod = get_submodule(self.target.model.layers[li], path)
            key = (li, c)
            self._handles.append(s_mod.register_forward_hook(self._make_capture(key)))
            self._handles.append(t_mod.register_forward_hook(self._make_replace(key)))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_capture(self, key):
        def hook(_m, _i, output):
            self.cache[key] = output.detach() if isinstance(output, torch.Tensor) else output
        return hook

    def _make_replace(self, key):
        def hook(_m, _i, _o):
            return self.cache[key]
        return hook

    def reset_cache(self):
        self.cache.clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42, help="ckpt seed (run identity)")
    p.add_argument("--direction", choices=["forward", "inverse"], default="forward")
    p.add_argument("--pool", choices=["vo", "qk", "vo_qk"], default="vo")
    p.add_argument("--n", type=int, default=32, help="number of tensors to pick at random")
    p.add_argument("--rng-seeds", type=str, default="0,1,2",
                   help="comma-separated random subset seeds (each gives one trial)")
    p.add_argument("--max-batches", type=int, default=60)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()

    rng_seeds = [int(x) for x in args.rng_seeds.split(",") if x.strip()]
    pool = pool_points(args.pool)
    if args.n > len(pool):
        raise ValueError(f"--n {args.n} > pool size {len(pool)}")

    config = Config()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    domain_cfgs = select_domain_configs(DOMAIN_CONFIGS)
    eval_loaders = {}
    for dcfg in domain_cfgs:
        ds = load_eval_set(
            tokenizer, dcfg,
            num_samples=300, max_length=256, min_token_ratio=0.6,
            cache_dir=config.cache_dir, raw_data_root=config.raw_data_root,
            tokenizer_batch_size=32,
        )
        if len(ds) > 0:
            eval_loaders[dcfg["name"]] = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    src_ckpt, tgt_ckpt, run_dir = resolve_ckpts(args.seed, args.direction)
    print(f"[seed={args.seed}] direction={args.direction}", flush=True)
    print(f"  source = {src_ckpt.name}", flush=True)
    print(f"  target = {tgt_ckpt.name}", flush=True)
    print(f"  pool   = {args.pool} ({len(pool)} candidates), N={args.n}", flush=True)
    print(f"  rng seeds = {rng_seeds}", flush=True)

    # target baseline
    target = load_model_from_ckpt(tgt_ckpt, config.cache_dir)
    baseline = {}
    for name, loader in eval_loaders.items():
        baseline[name] = round(compute_ppl(target, loader, DEVICE, max_batches=args.max_batches), 4)
    print(f"  target_baseline = {baseline}", flush=True)

    # source loaded once and reused across rng seeds
    source = load_model_from_ckpt(src_ckpt, config.cache_dir)

    trials = []
    for rng_seed in rng_seeds:
        rng = random.Random(rng_seed)
        selected = rng.sample(pool, args.n)
        selected_sorted = sorted(selected)  # for readability

        runner = RandomSubsetRunner(source, target, selected)
        runner.install()
        patched = {}
        for name, loader in eval_loaders.items():
            patched[name] = round(run_paired_ppl(source, target, loader, runner,
                                                  max_batches=args.max_batches), 4)
        runner.remove()
        diff = {k: round(patched[k] - baseline[k], 4) for k in patched}
        v_count = sum(1 for _, c in selected if c == "v")
        o_count = sum(1 for _, c in selected if c == "o")
        q_count = sum(1 for _, c in selected if c == "q")
        k_count = sum(1 for _, c in selected if c == "k")
        trials.append({
            "rng_seed": rng_seed,
            "selected": [[li, c] for li, c in selected_sorted],
            "component_counts": {"v": v_count, "o": o_count, "q": q_count, "k": k_count},
            "patched_ppl": patched,
            "ppl_diff_vs_baseline": diff,
        })
        print(f"  rng={rng_seed} counts={trials[-1]['component_counts']} diff={diff}", flush=True)

    # aggregate
    domain_keys = list(baseline.keys())
    mean_diff = {}
    std_diff = {}
    for k in domain_keys:
        vals = [t["ppl_diff_vs_baseline"][k] for t in trials]
        mean_diff[k] = round(float(np.mean(vals)), 4)
        std_diff[k] = round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)
    print(f"  mean_diff = {mean_diff}", flush=True)
    print(f"  std_diff  = {std_diff}", flush=True)

    out = {
        "seed": args.seed,
        "direction": args.direction,
        "pool": args.pool,
        "pool_size": len(pool),
        "n_per_trial": args.n,
        "rng_seeds": rng_seeds,
        "max_batches": args.max_batches,
        "source_ckpt": str(src_ckpt),
        "target_ckpt": str(tgt_ckpt),
        "target_baseline_ppl": baseline,
        "trials": trials,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = RESULTS_DIR / f"random_{args.direction}_{args.pool}_n{args.n}_seed{args.seed}{tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"  saved → {out_path}", flush=True)


if __name__ == "__main__":
    main()
