"""Weight diff analysis: Full EWC PubMed-end ckpt vs V/O freeze PubMed-end ckpt.

Plan v2 §A.1 + §12 reference.

Inputs (required):
  --full-ewc <path>   Full EWC λ=1000 seed=42 PubMed-end ckpt
  --vo-freeze <path>  V/O freeze seed=42 PubMed-end ckpt
  --baseline <path>   Baseline (no EWC) seed=42 PubMed-end ckpt
  --wiki-anchor <path>  Baseline Wiki-end (anchor for Fisher)
  --out-dir <path>    output directory

Outputs:
  weight_diff.json     all numbers
  drift_by_layer.png   per-layer V/O drift bar chart
  drift_v_vs_o.png     V proj vs O proj separated scatter
  scenario_judge.txt   G1/G2/G3 scenario judgment

Scenario judgment criteria (plan v2 §A.2):
  G1: Full EWC V/O drift > 80% × baseline V/O drift → Full EWC barely constrains V/O
  G2: 20% < Full EWC V/O drift / baseline V/O drift <= 80% → partially constrains
  G3: Full EWC V/O drift <= 20% × baseline V/O drift → strong anchor
"""
import argparse
import json
import re
import collections
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np


VO_PAT = re.compile(r"layers\.(\d+)\.self_attn\.(v_proj|o_proj)\.weight$")
QK_PAT = re.compile(r"layers\.(\d+)\.self_attn\.(q_proj|k_proj)\.weight$")
MLP_PAT = re.compile(r"layers\.(\d+)\.mlp\..*\.weight$")
LN_PAT = re.compile(r"layernorm|norm.*\.weight$", re.IGNORECASE)


def comp_of(key):
    if VO_PAT.search(key): return "V/O"
    if QK_PAT.search(key): return "Q/K"
    if MLP_PAT.search(key): return "MLP"
    if LN_PAT.search(key): return "LN"
    if "embed" in key.lower() or "lm_head" in key.lower(): return "embed/head"
    return "other"


def vo_subcomp(key):
    m = VO_PAT.search(key)
    if not m: return None, None
    layer = int(m.group(1))
    proj = m.group(2)
    return layer, proj


def layer_band(layer):
    if layer < 16: return "front (L0-L15)"
    if layer < 31: return "back (L16-L30)"
    return "top (L31)"


def diff_per_component(WA, WB):
    """WA, WB: dict[str, Tensor]. Returns per-component aggregated stats."""
    stats = collections.defaultdict(lambda: {"n_tensors": 0, "total_norm_diff": 0.0,
                                              "max_norm_diff": 0.0, "n_zero_diff": 0})
    for k in WA:
        if k not in WB: continue
        d = (WA[k].float() - WB[k].float()).norm().item()
        c = comp_of(k)
        stats[c]["n_tensors"] += 1
        stats[c]["total_norm_diff"] += d
        stats[c]["max_norm_diff"] = max(stats[c]["max_norm_diff"], d)
        if d < 1e-8: stats[c]["n_zero_diff"] += 1
    out = {}
    for c, s in stats.items():
        out[c] = {**s, "mean_norm_diff": s["total_norm_diff"] / s["n_tensors"]}
    return out


def vo_drift_by_layer_and_proj(WA, WB):
    """V/O drift per (layer, proj). Returns dict[layer][proj] = Frobenius norm."""
    out = collections.defaultdict(dict)
    for k in WA:
        if k not in WB: continue
        layer, proj = vo_subcomp(k)
        if layer is None: continue
        d = (WA[k].float() - WB[k].float()).norm().item()
        out[layer][proj] = d
    return dict(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full-ewc", required=True)
    p.add_argument("--vo-freeze", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--wiki-anchor", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading ckpts (CPU)...")
    def load(p):
        c = torch.load(p, map_location="cpu", weights_only=False)
        return c["model"] if "model" in c else c

    W_full = load(args.full_ewc)
    W_freeze = load(args.vo_freeze)
    W_base = load(args.baseline)
    W_anchor = load(args.wiki_anchor)
    print(f"  Keys identical: {set(W_full.keys()) == set(W_freeze.keys()) == set(W_base.keys()) == set(W_anchor.keys())}")

    # === 4 core comparisons (plan v2 §A.1) ===
    print("\nComputing 4 main comparisons...")
    comp_diff = {
        "full_ewc_vs_vo_freeze": diff_per_component(W_full, W_freeze),
        "full_ewc_vs_baseline_wiki_anchor": diff_per_component(W_full, W_anchor),
        "vo_freeze_vs_baseline_wiki_anchor": diff_per_component(W_freeze, W_anchor),
        "baseline_vs_baseline_wiki_anchor": diff_per_component(W_base, W_anchor),
    }
    for label, d in comp_diff.items():
        print(f"\n--- {label} ---")
        print(f"{'comp':<12} | {'#tensor':>7} | {'#zero':>5} | {'mean':>10} | {'max':>10}")
        for c in ["V/O", "Q/K", "MLP", "LN", "embed/head", "other"]:
            if c not in d: continue
            x = d[c]
            print(f"{c:<12} | {x['n_tensors']:>7d} | {x['n_zero_diff']:>5d} | {x['mean_norm_diff']:>10.4f} | {x['max_norm_diff']:>10.4f}")

    # === Per-layer V/O drift (Full EWC vs anchor, V/O freeze vs anchor, baseline vs anchor) ===
    print("\nComputing per-layer V/O drift...")
    vo_full_drift = vo_drift_by_layer_and_proj(W_full, W_anchor)
    vo_freeze_drift = vo_drift_by_layer_and_proj(W_freeze, W_anchor)
    vo_base_drift = vo_drift_by_layer_and_proj(W_base, W_anchor)

    layers = sorted(vo_full_drift.keys())
    full_v = [vo_full_drift[l].get("v_proj", 0) for l in layers]
    full_o = [vo_full_drift[l].get("o_proj", 0) for l in layers]
    freeze_v = [vo_freeze_drift[l].get("v_proj", 0) for l in layers]
    freeze_o = [vo_freeze_drift[l].get("o_proj", 0) for l in layers]
    base_v = [vo_base_drift[l].get("v_proj", 0) for l in layers]
    base_o = [vo_base_drift[l].get("o_proj", 0) for l in layers]

    # === Figure 1: Per-layer V/O drift (V + O combined, 3-condition comparison) ===
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    x = np.array(layers)
    width = 0.27
    for ax, proj, full_d, freeze_d, base_d in [
        (axes[0], "V proj", full_v, freeze_v, base_v),
        (axes[1], "O proj", full_o, freeze_o, base_o),
    ]:
        ax.bar(x - width, base_d, width, label="Baseline (no EWC)", color="#888")
        ax.bar(x, full_d, width, label="Full EWC λ=1000", color="#1f77b4")
        ax.bar(x + width, freeze_d, width, label="V/O freeze", color="#2ca02c")
        ax.set_xlabel("Layer index")
        ax.set_title(f"{proj} drift from Wiki-end anchor")
        ax.axvline(15.5, ls=":", c="black", alpha=0.4)
        ax.axvline(30.5, ls=":", c="black", alpha=0.4)
        if ax is axes[0]: ax.set_ylabel("Frobenius norm diff")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("V/O drift from Wiki-end anchor (3 conditions × 2 projections × 32 layers)")
    fig.tight_layout()
    p_fig1 = out_dir / "drift_by_layer.png"
    fig.savefig(p_fig1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {p_fig1}")

    # === Figure 2: V vs O separated — scatter of V drift vs O drift at each layer ===
    fig, ax = plt.subplots(figsize=(7, 6))
    for label, vs, os_, color, marker in [
        ("Baseline (no EWC)", base_v, base_o, "#888", "o"),
        ("Full EWC λ=1000", full_v, full_o, "#1f77b4", "s"),
        ("V/O freeze", freeze_v, freeze_o, "#2ca02c", "^"),
    ]:
        ax.scatter(vs, os_, label=label, c=color, marker=marker, s=50, alpha=0.7, edgecolor="black", linewidth=0.5)
    # Diagonal
    lim = max(max(base_v + full_v + freeze_v), max(base_o + full_o + freeze_o)) * 1.05
    ax.plot([0, lim], [0, lim], "k:", alpha=0.3, label="V drift = O drift")
    ax.set_xlabel("V proj drift (Frobenius)")
    ax.set_ylabel("O proj drift (Frobenius)")
    ax.set_title("Per-layer V vs O drift from Wiki-end anchor")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    fig.tight_layout()
    p_fig2 = out_dir / "drift_v_vs_o.png"
    fig.savefig(p_fig2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {p_fig2}")

    # === Scenario judgment (G1/G2/G3) ===
    full_vo_mean = comp_diff["full_ewc_vs_baseline_wiki_anchor"]["V/O"]["mean_norm_diff"]
    base_vo_mean = comp_diff["baseline_vs_baseline_wiki_anchor"]["V/O"]["mean_norm_diff"]
    full_drift_ratio = full_vo_mean / base_vo_mean if base_vo_mean > 0 else float("nan")

    if full_drift_ratio > 0.8:
        scenario = "G1"
        scenario_desc = ("Full EWC's V/O drift exceeds 80% of the baseline drift. "
                         "Full EWC barely constrains V/O — recommend proceeding with the V/O freeze + EWC combination experiment (possible additive effect).")
    elif full_drift_ratio > 0.2:
        scenario = "G2"
        scenario_desc = ("Full EWC's V/O drift is 20-80% of the baseline drift. "
                         "Full EWC partially constrains V/O — the V/O freeze + EWC combination experiment is worth running.")
    else:
        scenario = "G3"
        scenario_desc = ("Full EWC's V/O drift is at most 20% of the baseline drift. "
                         "Full EWC strongly constrains V/O — redundant with V/O freeze. Recommend skipping the combination experiment.")

    # === Per-layer-band V/O drift summary ===
    def band_stats(drift_dict):
        bands = collections.defaultdict(list)
        for layer, projs in drift_dict.items():
            band = layer_band(layer)
            for proj, d in projs.items():
                bands[band].append(d)
        return {b: float(np.mean(vs)) for b, vs in bands.items()}

    full_bands = band_stats(vo_full_drift)
    freeze_bands = band_stats(vo_freeze_drift)
    base_bands = band_stats(vo_base_drift)

    # === V vs O separated mean ===
    def vo_split_mean(drift_dict):
        v_drifts = [drift_dict[l].get("v_proj", 0) for l in drift_dict]
        o_drifts = [drift_dict[l].get("o_proj", 0) for l in drift_dict]
        return {"v_proj_mean": float(np.mean(v_drifts)), "o_proj_mean": float(np.mean(o_drifts))}

    full_split = vo_split_mean(vo_full_drift)
    freeze_split = vo_split_mean(vo_freeze_drift)
    base_split = vo_split_mean(vo_base_drift)

    # === Save JSON ===
    summary = {
        "comparisons": comp_diff,
        "scenario": scenario,
        "scenario_desc": scenario_desc,
        "full_ewc_vo_drift_ratio_vs_baseline": full_drift_ratio,
        "layer_band_mean_drift": {
            "full_ewc": full_bands,
            "vo_freeze": freeze_bands,
            "baseline": base_bands,
        },
        "v_vs_o_split_mean_drift": {
            "full_ewc": full_split,
            "vo_freeze": freeze_split,
            "baseline": base_split,
        },
    }
    p_json = out_dir / "weight_diff.json"
    p_json.write_text(json.dumps(summary, indent=2))
    print(f"\nsaved → {p_json}")

    # === Save scenario judgment ===
    p_judge = out_dir / "scenario_judge.txt"
    p_judge.write_text(
        f"Scenario: {scenario}\n"
        f"Full EWC V/O drift / baseline V/O drift = {full_drift_ratio:.4f}\n"
        f"\n{scenario_desc}\n"
        f"\nLayer band mean drift (V+O combined):\n"
        f"  Full EWC:    {full_bands}\n"
        f"  V/O freeze:  {freeze_bands}\n"
        f"  Baseline:    {base_bands}\n"
        f"\nV vs O split mean drift:\n"
        f"  Full EWC:    {full_split}\n"
        f"  V/O freeze:  {freeze_split}\n"
        f"  Baseline:    {base_split}\n"
    )
    print(f"saved → {p_judge}")
    print(f"\n=== {scenario}: {scenario_desc} ===")


if __name__ == "__main__":
    main()
