"""Phase 0 — Fisher Information distribution analysis at Wiki-end ckpt.

Estimates the diagonal Fisher information used by the EWC variants in
Appendix E, and reports how it is distributed across components and layers.

Steps:
1. Load SmolLM2-360M Wiki-end ckpt (seed=42).
2. Compute diagonal Fisher F_i = E_x[(∂ log p(x|θ)/∂θ_i)²] on Wiki training data.
3. Aggregate by component (Q/K/V/O/MLP/LN/Emb/LMhead) and by (component × layer).
4. Compare with paper §5.2 ΔW (Q 0.0201, K 0.0194, V 0.0182, O 0.0185).
5. Top-K Fisher param ratios (V/O share at top 0.1/1/5/10%).
6. Generate Figures A (component bar), B (component × layer heatmap), C (ΔW vs Fisher scatter).
7. Save phase0_fisher_analysis.json + figures.

Usage:
  CUDA_VISIBLE_DEVICES=1 python phase0_fisher_analysis.py \
      --num-samples 1024 --batch-size 4 [--save-fisher]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cpt_env
EXPERIMENTS_DIR, OUTPUT_DIR = cpt_env.setup()

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase2_config import Config
from phase2_data import load_eval_set
from phase2_domains import DOMAIN_CONFIGS, select_domain_configs
from phase2_eval import compute_ppl

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M"
WIKI_CKPT = EXPERIMENTS_DIR / (
    "forgetting_end_pubmed_stress_layers32_seed42_2026-03-31_234721/"
    "ckpt_Wiki_task_boundary_14648.pt"
)
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
DEVICE = "cuda"
N_LAYERS = 32

# Paper §5.2 ΔW data (3 seed mean ± std)
PAPER_DW = {
    "Q": {"mean": 0.0201, "std": 0.00001, "rollback_diff": +0.12},
    "K": {"mean": 0.0194, "std": 0.00001, "rollback_diff": +0.31},
    "V": {"mean": 0.0182, "std": 0.00003, "rollback_diff": -2.68},
    "O": {"mean": 0.0185, "std": 0.00003, "rollback_diff": -3.08},
}

# Layer bands (paper §4.7 grouping)
LAYER_BAND_FRONT = list(range(0, 16))   # L0-L15
LAYER_BAND_BACK = list(range(16, 31))   # L16-L30
LAYER_BAND_TOP = [31]                   # L31


def categorize_param(name: str):
    """Group parameter name → (component, layer_idx). layer_idx=-1 for non-layer params."""
    if "model.layers." in name:
        parts = name.split(".")
        layer_idx = int(parts[parts.index("layers") + 1])
        if "self_attn.q_proj" in name:
            return "Q", layer_idx
        if "self_attn.k_proj" in name:
            return "K", layer_idx
        if "self_attn.v_proj" in name:
            return "V", layer_idx
        if "self_attn.o_proj" in name:
            return "O", layer_idx
        if "mlp." in name:
            return "MLP", layer_idx
        if "norm" in name.lower() or "layernorm" in name.lower():
            return "LN", layer_idx
        return "other_layer", layer_idx
    if "embed" in name.lower():
        return "Emb", -1
    if "lm_head" in name:
        return "LMhead", -1
    if "norm" in name.lower():
        return "LN", -1
    return "other", -1


def compute_fisher(model, dataloader, num_samples, device):
    """Diagonal Fisher Information Matrix (empirical, supervised loss)."""
    model.eval()  # disables dropout but grads still flow
    fisher = {
        n: torch.zeros_like(p, device=device)
        for n, p in model.named_parameters() if p.requires_grad
    }
    n_seen = 0
    n_batches = 0
    for batch in dataloader:
        if n_seen >= num_samples:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch.get("labels", input_ids).to(device)

        model.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        outputs.loss.backward()

        for n, p in model.named_parameters():
            if p.grad is not None and n in fisher:
                fisher[n] += p.grad.detach() ** 2
        n_seen += input_ids.size(0)
        n_batches += 1
        if n_batches % 8 == 0:
            print(f"  Fisher: {n_seen}/{num_samples} samples ({n_batches} batches)", flush=True)
    for n in fisher:
        fisher[n] /= max(n_batches, 1)
    model.zero_grad()
    return fisher, n_seen, n_batches


def aggregate_by_component(fisher):
    """Per-(component, layer) sum / n_params / mean. + component totals."""
    per_cl = defaultdict(lambda: defaultdict(lambda: {"sum": 0.0, "n_params": 0}))
    for name, F in fisher.items():
        comp, layer = categorize_param(name)
        s = float(F.sum().item())
        n = F.numel()
        per_cl[comp][layer]["sum"] += s
        per_cl[comp][layer]["n_params"] += n

    comp_totals = {}
    for comp, by_layer in per_cl.items():
        total_sum = sum(v["sum"] for v in by_layer.values())
        total_n = sum(v["n_params"] for v in by_layer.values())
        comp_totals[comp] = {
            "sum": total_sum,
            "n_params": total_n,
            "mean": total_sum / max(total_n, 1),
        }
    return per_cl, comp_totals


def layer_band_aggregate(per_cl):
    """Per-(component, band) — front/back/top — mean Fisher."""
    bands = {"front": LAYER_BAND_FRONT, "back": LAYER_BAND_BACK, "top": LAYER_BAND_TOP}
    out = {}
    for comp, by_layer in per_cl.items():
        out[comp] = {}
        for band_name, layers in bands.items():
            s = sum(by_layer.get(l, {"sum": 0})["sum"] for l in layers)
            n = sum(by_layer.get(l, {"n_params": 0})["n_params"] for l in layers)
            out[comp][band_name] = {
                "sum": s, "n_params": n,
                "mean": s / max(n, 1),
            }
    return out


def compute_topk_ratio(fisher, pcts=(0.001, 0.01, 0.05, 0.1)):
    """For each top-K%% of Fisher values, count component shares."""
    all_vals = []
    all_comps = []
    for name, F in fisher.items():
        comp, _ = categorize_param(name)
        flat = F.flatten().cpu().numpy()
        all_vals.append(flat)
        all_comps.extend([comp] * flat.size)
    all_vals = np.concatenate(all_vals)
    all_comps = np.array(all_comps)
    n_total = all_vals.size
    sorted_idx = np.argsort(-all_vals)

    out = {}
    for pct in pcts:
        k = max(int(n_total * pct), 1)
        top_comps = all_comps[sorted_idx[:k]]
        counts = {}
        for comp in sorted(set(all_comps)):
            c = int(np.sum(top_comps == comp))
            counts[comp] = {"count": c, "ratio": c / k}
        out[f"top_{pct*100:.2f}pct"] = {"k": k, "by_component": counts}
    return out


def make_figures(per_cl, comp_totals, by_band, dw_compare, n_samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    suffix = f"_n{n_samples}"

    # ── Figure A (supplementary, all components): 2-panel
    main_comps = ["Q", "K", "V", "O", "MLP"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    band_labels = ["front", "back", "top"]
    x = np.arange(len(main_comps))
    width = 0.25
    band_colors = {"front": "#a6cee3", "back": "#1f78b4", "top": "#08306b"}
    for i, band in enumerate(band_labels):
        vals = [by_band.get(c, {}).get(band, {"mean": 0})["mean"] for c in main_comps]
        axes[0].bar(x + (i - 1) * width, vals, width, label=band, color=band_colors[band])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(main_comps)
    axes[0].set_ylabel("Mean Fisher per parameter")
    axes[0].set_yscale("log")
    axes[0].set_title("Component × Layer-band Fisher mean (log scale)")
    axes[0].legend(title="Layer band")
    axes[0].grid(axis="y", alpha=0.3)

    comp_order = ["Q", "K", "V", "O", "MLP", "LN", "Emb", "LMhead"]
    means = [comp_totals.get(c, {"mean": 0})["mean"] for c in comp_order]
    colors_overall = ["#888", "#888", "tab:blue", "tab:orange", "tab:green", "#bbb", "#bbb", "#bbb"]
    axes[1].bar(comp_order, means, color=colors_overall)
    axes[1].set_ylabel("Mean Fisher per parameter")
    axes[1].set_yscale("log")
    axes[1].set_title("Component overall Fisher mean (log scale, all components)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(f"Figure A (supplementary) — Fisher Information by Component (n={n_samples}, SmolLM2-360M Wiki-end)")
    fig.tight_layout()
    figA_supp = FIGURES_DIR / f"phase0_figA_component_fisher{suffix}.png"
    fig.savefig(figA_supp, dpi=140)
    plt.close(fig)

    # ── Figure A (paper version): Q/K/V/O/MLP only, 2-panel, cleaner
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    paper_comps = ["Q", "K", "V", "O", "MLP"]
    paper_colors = ["#888888", "#aaaaaa", "tab:blue", "tab:orange", "tab:green"]
    paper_means = [comp_totals.get(c, {"mean": 0})["mean"] for c in paper_comps]

    axes[0].bar(paper_comps, paper_means, color=paper_colors, edgecolor="black", linewidth=1)
    axes[0].set_ylabel("Mean Fisher per parameter")
    axes[0].set_yscale("log")
    axes[0].set_title("(a) Component-level Fisher mean")
    axes[0].grid(axis="y", alpha=0.3)
    for i, v in enumerate(paper_means):
        axes[0].text(i, v * 1.1, f"{v:.2e}", ha="center", va="bottom", fontsize=8)

    # Layer band breakdown — Q/K/V/O/MLP
    x = np.arange(len(paper_comps))
    width = 0.25
    for i, band in enumerate(band_labels):
        vals = [by_band.get(c, {}).get(band, {"mean": 0})["mean"] for c in paper_comps]
        axes[1].bar(x + (i - 1) * width, vals, width, label=band, color=band_colors[band], edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(paper_comps)
    axes[1].set_ylabel("Mean Fisher per parameter")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Component × Layer-band")
    axes[1].legend(title="Layer band", loc="upper left")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(f"Figure A (paper) — Fisher Information by Q/K/V/O/MLP (n={n_samples})")
    fig.tight_layout()
    figA_paper = FIGURES_DIR / f"phase0_figA_paper{suffix}.png"
    fig.savefig(figA_paper, dpi=140)
    plt.close(fig)

    # ── Figure B: Layer × Component heatmap (mean per parameter)
    heatmap = np.zeros((len(main_comps), N_LAYERS))
    for i, comp in enumerate(main_comps):
        for layer_idx in range(N_LAYERS):
            d = per_cl.get(comp, {}).get(layer_idx, {"sum": 0, "n_params": 1})
            heatmap[i, layer_idx] = d["sum"] / max(d["n_params"], 1)

    log_heatmap = np.log10(np.clip(heatmap, 1e-30, None))
    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(log_heatmap, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(main_comps)))
    ax.set_yticklabels(main_comps)
    ax.set_xticks(range(0, N_LAYERS, 2))
    ax.set_xlabel("Layer index")
    ax.set_title(f"Figure B — log₁₀(Fisher mean per param) by Component × Layer (n={n_samples})")
    plt.colorbar(im, ax=ax, label="log₁₀ Fisher")
    ax.axvline(15.5, color="white", linestyle="--", linewidth=1, alpha=0.6)
    ax.axvline(30.5, color="white", linestyle="--", linewidth=1, alpha=0.6)
    # Annotate layer band labels
    ax.text(7.5, -0.7, "front", color="black", ha="center", fontsize=9, fontweight="bold")
    ax.text(23, -0.7, "back", color="black", ha="center", fontsize=9, fontweight="bold")
    ax.text(31, -0.7, "top", color="black", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    figB = FIGURES_DIR / f"phase0_figB_layer_component_heatmap{suffix}.png"
    fig.savefig(figB, dpi=140)
    plt.close(fig)

    # ── Figure C: ΔW (paper §5.2) vs Fisher mean scatter — label offset to avoid overlap
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = {"Q": "#666", "K": "#999", "V": "tab:blue", "O": "tab:orange"}
    # Manual offsets per component to avoid overlapping labels (V/O share similar x-axis)
    label_offsets = {
        "Q": (10, 8),    # right-top
        "K": (10, -15),  # right-bottom
        "V": (-10, 12),  # left-top
        "O": (-10, -18), # left-bottom
    }
    label_ha = {"Q": "left", "K": "left", "V": "right", "O": "right"}
    for comp in ["Q", "K", "V", "O"]:
        if comp not in comp_totals:
            continue
        dw = PAPER_DW[comp]["mean"]
        fmean = comp_totals[comp]["mean"]
        rollback = PAPER_DW[comp]["rollback_diff"]
        ax.scatter(dw, fmean, s=260, c=colors[comp], edgecolors="black", linewidth=1.5, zorder=3)
        dx, dy = label_offsets[comp]
        ax.annotate(
            f"{comp}\n(rollback Δ={rollback:+.2f})",
            (dw, fmean),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
            ha=label_ha[comp],
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=colors[comp], alpha=0.9),
        )
    ax.set_xlabel("Normalized ΔW (paper §5.2, 3 seed mean)")
    ax.set_ylabel("Fisher mean per parameter (Phase 0)")
    ax.set_yscale("log")
    ax.set_title(f"Figure C — ΔW vs Fisher (n={n_samples})\n"
                 "Weight variation, Fisher sensitivity, and intervention effect are dissociated")
    ax.grid(True, alpha=0.3)
    # Pad x-axis margin to fit labels
    xlim = ax.get_xlim()
    pad = (xlim[1] - xlim[0]) * 0.1
    ax.set_xlim(xlim[0] - pad, xlim[1] + pad)
    fig.tight_layout()
    figC = FIGURES_DIR / f"phase0_figC_dw_vs_fisher_scatter{suffix}.png"
    fig.savefig(figC, dpi=140)
    plt.close(fig)

    return [figA_supp, figA_paper, figB, figC]


def main():
    global WIKI_CKPT
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=1024,
                        help="Target number of samples for Fisher estimation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--save-fisher", action="store_true",
                        help="Save full Fisher tensor dict to .pt (~1.4GB)")
    parser.add_argument("--ppl-sanity", action="store_true",
                        help="Verify Wiki PPL matches paper baseline (~11.3) before Fisher")
    parser.add_argument("--ckpt-path", type=str, default=str(WIKI_CKPT),
                        help="Override Wiki-end ckpt path (for non-42 seeds).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed label used in output filenames.")
    args = parser.parse_args()

    # Override global ckpt path if provided
    WIKI_CKPT = Path(args.ckpt_path)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 0] Fisher analysis on {WIKI_CKPT.name}", flush=True)
    print(f"[Phase 0] target samples={args.num_samples}  batch={args.batch_size}  max_length={args.max_length}",
          flush=True)

    config = Config()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    domain_cfgs = select_domain_configs(DOMAIN_CONFIGS)
    wiki_cfg = next(d for d in domain_cfgs if d["name"] == "Wiki")
    print(f"[Phase 0] Loading Wiki dataset...", flush=True)
    ds = load_eval_set(
        tokenizer, wiki_cfg,
        num_samples=max(args.num_samples + 256, 1024),
        max_length=args.max_length,
        min_token_ratio=0.6,
        cache_dir=config.cache_dir,
        raw_data_root=config.raw_data_root,
        tokenizer_batch_size=32,
    )
    print(f"[Phase 0] Wiki dataset: {len(ds)} samples", flush=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"[Phase 0] Loading Wiki-end ckpt...", flush=True)
    state = torch.load(WIKI_CKPT, map_location="cpu")["model"]
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=config.cache_dir)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    print(f"[Phase 0] Model loaded: {sum(p.numel() for p in model.parameters()):,} params", flush=True)

    # Optional sanity: Wiki PPL ≈ 11.3 (paper §4.5)
    if args.ppl_sanity:
        from torch.utils.data import DataLoader as _DL
        ppl_loader = _DL(ds, batch_size=4, shuffle=False, num_workers=0)
        ppl = compute_ppl(model, ppl_loader, DEVICE, max_batches=60)
        print(f"[Phase 0] Sanity Wiki PPL = {ppl:.3f} (paper baseline ≈ 11.3)", flush=True)

    # Compute Fisher
    print(f"[Phase 0] Computing Fisher diagonal...", flush=True)
    fisher, n_seen, n_batches = compute_fisher(model, loader, args.num_samples, DEVICE)
    print(f"[Phase 0] Fisher computed: {n_seen} samples ({n_batches} batches)", flush=True)

    # Aggregate
    per_cl, comp_totals = aggregate_by_component(fisher)
    by_band = layer_band_aggregate(per_cl)
    topk = compute_topk_ratio(fisher)

    # Paper §5.2 cross-reference
    dw_compare = {}
    for comp in ["Q", "K", "V", "O"]:
        if comp in comp_totals:
            dw_compare[comp] = {
                "paper_dW_mean": PAPER_DW[comp]["mean"],
                "paper_rollback_diff": PAPER_DW[comp]["rollback_diff"],
                "fisher_mean": comp_totals[comp]["mean"],
                "fisher_sum": comp_totals[comp]["sum"],
                "n_params": comp_totals[comp]["n_params"],
            }

    # Save fisher tensor (optional, ~1.4GB for 360M model)
    if args.save_fisher:
        fisher_cpu = {n: f.cpu() for n, f in fisher.items()}
        out_pt = RESULTS_DIR / f"fisher_wiki_seed{args.seed}_n{n_seen}.pt"
        torch.save({"fisher": fisher_cpu, "n_samples": n_seen, "n_batches": n_batches,
                    "wiki_ckpt": str(WIKI_CKPT), "base_model": BASE_MODEL}, out_pt)
        print(f"[Phase 0] Fisher tensor saved → {out_pt}", flush=True)

    # Save JSON
    output = {
        "config": {
            "base_model": BASE_MODEL,
            "wiki_ckpt": str(WIKI_CKPT),
            "num_samples_seen": n_seen,
            "n_batches": n_batches,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "seed": args.seed,
        },
        "component_totals": comp_totals,
        "per_component_per_layer": {
            comp: {str(l): v for l, v in by_layer.items()}
            for comp, by_layer in per_cl.items()
        },
        "by_layer_band": by_band,
        "dw_compare_paper_5_2": dw_compare,
        "topk_fisher_share": topk,
        "paper_dw_reference": PAPER_DW,
    }
    out_json = RESULTS_DIR / f"phase0_fisher_analysis_n{n_seen}.json"
    out_json.write_text(json.dumps(output, indent=2, default=float))
    print(f"[Phase 0] JSON saved → {out_json}", flush=True)
    # Also overwrite the canonical filename for downstream tooling
    canonical = RESULTS_DIR / "phase0_fisher_analysis.json"
    canonical.write_text(json.dumps(output, indent=2, default=float))

    # Figures
    print(f"[Phase 0] Generating figures...", flush=True)
    fig_paths = make_figures(per_cl, comp_totals, by_band, dw_compare, n_seen)
    for p in fig_paths:
        print(f"[Phase 0]   {p}", flush=True)

    # Summary print
    print("\n" + "=" * 70, flush=True)
    print("=== Component Fisher Totals (mean per param, log10) ===", flush=True)
    for comp in ["Q", "K", "V", "O", "MLP", "LN", "Emb", "LMhead"]:
        if comp in comp_totals:
            t = comp_totals[comp]
            print(f"  {comp:<8} mean={t['mean']:.3e}  sum={t['sum']:.3e}  n_params={t['n_params']:,}",
                  flush=True)

    print("\n=== ΔW vs Fisher (cross-reference with paper §5.2) ===", flush=True)
    print(f"  {'comp':<5} {'ΔW (paper)':>12} {'rollback Δ':>12} {'Fisher mean':>14} {'Fisher/ΔW²':>14}", flush=True)
    for comp in ["Q", "K", "V", "O"]:
        if comp in dw_compare:
            d = dw_compare[comp]
            ratio = d["fisher_mean"] / (d["paper_dW_mean"] ** 2 + 1e-12)
            print(
                f"  {comp:<5} {d['paper_dW_mean']:>12.4f} {d['paper_rollback_diff']:>+12.2f}  "
                f"{d['fisher_mean']:>14.3e} {ratio:>14.3e}",
                flush=True,
            )

    print("\n=== Top-K Fisher param shares (V+O share) ===", flush=True)
    for k, v in topk.items():
        bc = v["by_component"]
        vo = bc.get("V", {}).get("count", 0) + bc.get("O", {}).get("count", 0)
        qk = bc.get("Q", {}).get("count", 0) + bc.get("K", {}).get("count", 0)
        mlp = bc.get("MLP", {}).get("count", 0)
        n = v["k"]
        print(
            f"  {k:<14}  k={n:>10,}   "
            f"V+O={vo:>10,} ({vo/n:>5.1%})   "
            f"Q+K={qk:>10,} ({qk/n:>5.1%})   "
            f"MLP={mlp:>10,} ({mlp/n:>5.1%})",
            flush=True,
        )

    print("\n=== Layer-band Fisher (Q/K/V/O/MLP, mean per param) ===", flush=True)
    for comp in ["Q", "K", "V", "O", "MLP"]:
        if comp in by_band:
            b = by_band[comp]
            print(
                f"  {comp:<5}  front={b['front']['mean']:.3e}  back={b['back']['mean']:.3e}  "
                f"top={b['top']['mean']:.3e}",
                flush=True,
            )

    print("\n[Phase 0] DONE", flush=True)


if __name__ == "__main__":
    main()
