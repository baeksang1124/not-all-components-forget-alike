"""
Activation patching for V/O (also MLP, Q/K for symmetry).

Setup:
- Source ckpt (e.g. Wiki-end / healthy) feeds activations via forward_hook capture.
- Target ckpt (e.g. PubMed-end / forgotten) injects cached activations via forward_hook replace.
- Both models loaded; same batch is run sequentially through source (cache) then target (inject).
- Weights are NOT modified. Inference only.

Direction:
- "forward" : source=Wiki-end, target=PubMed-end  (cure: does forgetting recover?)
- "inverse" : source=PubMed-end, target=Wiki-end  (induce: does healthy get forgotten?)

Component selection:
- vo / v / o : self_attn.{v,o}_proj
- mlp        : full MLP block output
- qk         : self_attn.{q,k}_proj  (negative control)

Layer range:
- all / front (L0-L15) / back (L16-L30) / l31 / single int

Usage:
  CUDA_VISIBLE_DEVICES=1 conda run -n bsy_fin python activation_patch_vo.py \
      --seed 42 --direction forward --component vo --layers all

Outputs JSON to $CPT_OUTPUT_DIR/results/ (see cpt_env.py).
"""
import argparse
import json
import sys
from pathlib import Path

# Allow repo src/ imports for eval / data pipeline reuse
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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

RESULTS_DIR = OUTPUT_DIR / "results"
DEVICE = "cuda"  # CUDA_VISIBLE_DEVICES=1 → cuda:0 inside process


MODEL_CONFIGS = {
    "360M": {
        "base_model": "HuggingFaceTB/SmolLM2-360M",
        "experiments_dir": EXPERIMENTS_DIR,
        "run_glob": "forgetting_end_pubmed_stress_layers32_seed{seed}_*",
        "ckpt_steps": {"Wiki": 14648, "Law": 29296, "Math": 43944, "Patent": 58592, "ArXiv": 73240, "PubMed": 87888},
        "n_layers": 32,
        "front": (0, 16),     # L0-L15
        "back": (16, 31),     # L16-L30 inclusive
        "top": 31,
    },
    "1.7B": {
        "base_model": "HuggingFaceTB/SmolLM2-1.7B",
        "experiments_dir": EXPERIMENTS_DIR / "1.7B_runs",
        "run_glob": "1.7B_baseline_ckptsave_seed{seed}_*",
        "ckpt_steps": {"Wiki": 29296, "Law": 58592, "Math": 87888, "Patent": 117184, "ArXiv": 146480, "PubMed": 175776},
        "n_layers": 24,
        "front": (0, 12),     # L0-L11
        "back": (12, 23),     # L12-L22 inclusive (upper half minus top)
        "top": 23,
    },
}

# Legacy aliases (backward compat for callers that import these)
BASE_MODEL = MODEL_CONFIGS["360M"]["base_model"]
EXPERIMENTS_DIR = MODEL_CONFIGS["360M"]["experiments_dir"]
DOMAIN_CKPT_STEPS_360M = MODEL_CONFIGS["360M"]["ckpt_steps"]


def parse_layers(spec: str, model_cfg: dict):
    n = model_cfg["n_layers"]
    fr_lo, fr_hi = model_cfg["front"]
    bk_lo, bk_hi = model_cfg["back"]
    top = model_cfg["top"]
    if spec == "all":
        return list(range(n))
    if spec == "front":
        return list(range(fr_lo, fr_hi))
    if spec == "back":
        return list(range(bk_lo, bk_hi))
    if spec in ("l31", "top"):
        return [top]
    try:
        return [int(spec)]
    except ValueError:
        raise ValueError(f"Bad --layers spec: {spec}")


DOMAIN_CKPT_FILES = {  # legacy alias: 360M
    "Wiki":   "ckpt_Wiki_task_boundary_14648.pt",
    "Law":    "ckpt_Law_task_boundary_29296.pt",
    "Math":   "ckpt_Math_task_boundary_43944.pt",
    "Patent": "ckpt_Patent_task_boundary_58592.pt",
    "ArXiv":  "ckpt_ArXiv_task_boundary_73240.pt",
    "PubMed": "ckpt_PubMed_task_boundary_87888.pt",
}


def ckpt_filename(domain: str, model_cfg: dict) -> str:
    step = model_cfg["ckpt_steps"][domain]
    return f"ckpt_{domain}_task_boundary_{step}.pt"


def resolve_ckpts(seed: int, direction: str, model_cfg: dict,
                  src_domain: str = None, tgt_domain: str = None):
    run_glob = model_cfg["run_glob"].format(seed=seed)
    matches = sorted(model_cfg["experiments_dir"].glob(run_glob))
    if not matches:
        raise FileNotFoundError(f"No run dir found for glob: {model_cfg['experiments_dir']}/{run_glob}")
    run_dir = matches[0]
    if src_domain and tgt_domain:
        return run_dir / ckpt_filename(src_domain, model_cfg), run_dir / ckpt_filename(tgt_domain, model_cfg), run_dir
    pubmed_end = run_dir / ckpt_filename("PubMed", model_cfg)
    wiki_end = run_dir / ckpt_filename("Wiki", model_cfg)
    if direction == "forward":
        return wiki_end, pubmed_end, run_dir
    if direction == "inverse":
        return pubmed_end, wiki_end, run_dir
    raise ValueError(direction)


def load_model_from_ckpt(ckpt_path: Path, cache_dir: str, base_model: str = None):
    if base_model is None:
        base_model = BASE_MODEL
    state = torch.load(ckpt_path, map_location="cpu")["model"]
    model = AutoModelForCausalLM.from_pretrained(base_model, cache_dir=cache_dir)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


def module_keys(component: str):
    """Return list of attribute paths (relative to layer) to patch."""
    if component == "vo":
        return [("self_attn", "v_proj"), ("self_attn", "o_proj")]
    if component == "v":
        return [("self_attn", "v_proj")]
    if component == "o":
        return [("self_attn", "o_proj")]
    if component == "qk":
        return [("self_attn", "q_proj"), ("self_attn", "k_proj")]
    if component == "mlp":
        # patch full MLP block output (matches rollback scope)
        return [("mlp",)]
    raise ValueError(component)


def get_submodule(layer, path):
    m = layer
    for p in path:
        m = getattr(m, p)
    return m


class PatchRunner:
    """Register capture hooks on source, replace hooks on target. Run paired forward passes."""

    def __init__(self, source_model, target_model, layer_indices, paths):
        self.source = source_model
        self.target = target_model
        self.layers = layer_indices
        self.paths = paths
        self.cache = {}
        self._handles = []

    def install(self):
        for li in self.layers:
            for path in self.paths:
                key = (li, path)
                s_mod = get_submodule(self.source.model.layers[li], path)
                t_mod = get_submodule(self.target.model.layers[li], path)
                self._handles.append(s_mod.register_forward_hook(self._make_capture(key)))
                self._handles.append(t_mod.register_forward_hook(self._make_replace(key)))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_capture(self, key):
        def hook(_module, _inputs, output):
            self.cache[key] = output.detach() if isinstance(output, torch.Tensor) else output
        return hook

    def _make_replace(self, key):
        def hook(_module, _inputs, _output):
            return self.cache[key]
        return hook

    def reset_cache(self):
        self.cache.clear()


def run_paired_ppl(source_model, target_model, loader, runner, max_batches=60):
    """Compute PPL of TARGET model under activation patching from SOURCE."""
    import torch.nn.functional as F
    total_loss, total_tokens, n_batches = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            if n_batches >= max_batches:
                break
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch.get("labels", input_ids).to(DEVICE)

            runner.reset_cache()
            # Pass 1: source — fills cache
            _ = source_model(input_ids=input_ids, attention_mask=attention_mask)
            # Pass 2: target — replace hooks substitute cached source activations
            out = target_model(input_ids=input_ids, attention_mask=attention_mask)

            shift_logits = out.logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_mask = attention_mask[..., 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.size())

            total_loss += (loss * shift_mask).sum().item()
            total_tokens += shift_mask.sum().item()
            n_batches += 1
    avg = total_loss / total_tokens if total_tokens > 0 else float("inf")
    return float(np.exp(avg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--direction", choices=["forward", "inverse"], default="forward")
    parser.add_argument("--component", choices=["vo", "v", "o", "qk", "mlp"], default="vo")
    parser.add_argument("--layers", type=str, default="all", help="all | front | back | l31 | <int>")
    parser.add_argument("--max-batches", type=int, default=60)
    parser.add_argument("--tag", type=str, default="", help="Optional suffix for output filename")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Skip patching; just report target ckpt PPL (sanity)")
    parser.add_argument("--src-domain", type=str, default=None,
                        choices=list(DOMAIN_CKPT_FILES.keys()),
                        help="Override source ckpt domain (e.g. Math, ArXiv). When set with --tgt-domain, --direction is ignored for ckpt resolution.")
    parser.add_argument("--tgt-domain", type=str, default=None,
                        choices=list(DOMAIN_CKPT_FILES.keys()))
    parser.add_argument("--model-size", type=str, default="360M", choices=list(MODEL_CONFIGS.keys()),
                        help="SmolLM2 model size; selects base model + ckpt directory + n_layers")
    args = parser.parse_args()

    model_cfg = MODEL_CONFIGS[args.model_size]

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
        else:
            print(f"  [WARN] empty eval set for {dcfg['name']}", flush=True)

    src_ckpt, tgt_ckpt, run_dir = resolve_ckpts(args.seed, args.direction, model_cfg,
                                                  src_domain=args.src_domain,
                                                  tgt_domain=args.tgt_domain)
    print(f"[seed={args.seed}] direction={args.direction}", flush=True)
    print(f"  source = {src_ckpt.name}", flush=True)
    print(f"  target = {tgt_ckpt.name}", flush=True)
    print(f"  run_dir = {run_dir}", flush=True)

    layers = parse_layers(args.layers, model_cfg)
    paths = module_keys(args.component)
    print(f"  model={args.model_size} ({model_cfg['base_model']})", flush=True)
    print(f"  patch component={args.component} layers={args.layers} → {layers} ({len(paths)} mods/layer)",
          flush=True)

    # Target alone (baseline)
    target = load_model_from_ckpt(tgt_ckpt, config.cache_dir, base_model=model_cfg["base_model"])
    baseline = {}
    for name, loader in eval_loaders.items():
        baseline[name] = round(compute_ppl(target, loader, DEVICE, max_batches=args.max_batches), 4)
    print(f"  target_baseline = {baseline}", flush=True)

    result = {
        "seed": args.seed,
        "model_size": args.model_size,
        "base_model": model_cfg["base_model"],
        "direction": args.direction,
        "src_domain": args.src_domain,
        "tgt_domain": args.tgt_domain,
        "component": args.component,
        "layers_spec": args.layers,
        "layers": layers,
        "max_batches": args.max_batches,
        "source_ckpt": str(src_ckpt),
        "target_ckpt": str(tgt_ckpt),
        "target_baseline_ppl": baseline,
    }

    if not args.baseline_only:
        source = load_model_from_ckpt(src_ckpt, config.cache_dir, base_model=model_cfg["base_model"])
        runner = PatchRunner(source, target, layers, paths)
        runner.install()
        patched = {}
        for name, loader in eval_loaders.items():
            patched[name] = round(run_paired_ppl(source, target, loader, runner,
                                                  max_batches=args.max_batches), 4)
        runner.remove()
        del source
        torch.cuda.empty_cache()

        diff = {k: round(patched[k] - baseline[k], 4) for k in patched}
        result["patched_ppl"] = patched
        result["ppl_diff_vs_baseline"] = diff
        print(f"  patched         = {patched}", flush=True)
        print(f"  diff_vs_baseline= {diff}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    pair_suffix = f"_{args.src_domain}-{args.tgt_domain}" if (args.src_domain and args.tgt_domain) else ""
    model_prefix = "" if args.model_size == "360M" else f"_{args.model_size}"
    out = RESULTS_DIR / f"patch{model_prefix}_{args.direction}{pair_suffix}_{args.component}_{args.layers}_seed{args.seed}{tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
