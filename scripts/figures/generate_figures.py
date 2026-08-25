#!/usr/bin/env python3
"""Generate the main-paper figures.

Reads run outputs from $CPT_EXPERIMENTS_DIR and writes PDFs to
$CPT_OUTPUT_DIR/figures/ (see cpt_env.py). Several panels expect specific runs
to exist -- notably the freeze-timing runs used by Figure A1 -- so run the
training scripts in scripts/train/ first.
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import cpt_env

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

EXPERIMENTS_DIR, OUTPUT_DIR = cpt_env.setup()
FIG_DIR = OUTPUT_DIR / "figures"
PHASE2 = EXPERIMENTS_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SINGLE_COL = 3.3
TWO_COL = 7.0

VO_COLOR = "#1f77b4"
MLP_COLOR = "#d62728"
QK_COLOR = "#7f7f7f"
RAND_COLOR = "#ff7f0e"

# ===== Figure 1 (Panel A from real readout_vs_representation series.json) =====
import json
RVR_BASE = PHASE2
rvr_dirs = [
    "pubmed_front_stress_layers32_seed42_2026-03-27_024655",
    "pubmed_front_swap_stress_layers32_seed42_2026-03-27_024655",
    "pubmed_back_stress_layers32_seed42_2026-03-27_024655",
    "pubmed_back_swap_stress_layers32_seed42_2026-03-27_024655",
]
all_steps = None
all_hidden_L31 = []
all_output = []
for d in rvr_dirs:
    p = RVR_BASE / d / "checkpoint_features/readout_vs_representation/series.json"
    s = json.load(open(p))
    if all_steps is None:
        all_steps = np.array(s["steps"])
    all_hidden_L31.append(np.array(s["hidden_drift_mean_by_layer"]["31"]))
    all_output.append(np.array(s["output_drift_mean"]))
H = np.stack(all_hidden_L31)  # (4 runs, n_steps)
O = np.stack(all_output)
h_mean = H.mean(0); h_std = H.std(0)
o_mean = O.mean(0); o_std = O.std(0)
ratio_final = h_mean[-1] / o_mean[-1] if o_mean[-1] > 0 else 0
ratios = H[:, -1] / O[:, -1]
ratio_mean = ratios.mean()

fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.8))

ax = axes[0]
steps_norm = all_steps / all_steps[-1]
ax.plot(steps_norm, h_mean, color=VO_COLOR, lw=1.8, label="L31 hidden drift")
ax.fill_between(steps_norm, h_mean - h_std, h_mean + h_std, color=VO_COLOR, alpha=0.2)
ax.plot(steps_norm, o_mean, color=MLP_COLOR, lw=1.8, ls="--", label="Output drift")
ax.fill_between(steps_norm, o_mean - o_std, o_mean + o_std, color=MLP_COLOR, alpha=0.2)
# Ratio annotation at end
ax.annotate(
    "", xy=(steps_norm[-1] * 0.95, h_mean[-1]), xytext=(steps_norm[-1] * 0.95, o_mean[-1]),
    arrowprops=dict(arrowstyle="<->", color="black", lw=1.0),
)
ax.text(steps_norm[-1] * 0.88, (h_mean[-1] + o_mean[-1]) / 2, f"{ratio_mean:.2f}x",
        ha="right", va="center", fontsize=9,
        bbox=dict(facecolor="white", edgecolor="gray", lw=0.5, boxstyle="round,pad=0.18"))
ax.set_xlabel("Training progression (normalized)")
ax.set_ylabel("Branching drift (1$-$cos)")
ax.legend(loc="upper left", frameon=False)
ax.set_title("(a) L31 hidden vs output drift (4 runs)", fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1]
domains = ["Wiki", "Law", "Math", "Patent", "ArXiv", "PubMed"]
vo = [-5.72, -0.12, 0.44, 0.76, -1.06, 0.29]
mlp = [-6.29, 20.75, 13.95, 19.56, 19.89, 14.14]
x = np.arange(len(domains))
w = 0.4
ax.bar(x - w / 2, vo, width=w, color=VO_COLOR, label="V+O rollback")
ax.bar(x + w / 2, mlp, width=w, color=MLP_COLOR, label="MLP rollback")
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels(domains, rotation=30, ha="right")
ax.set_ylabel("PPL diff vs baseline")
ax.legend(loc="lower right", frameon=False)
ax.set_title("(b) V/O vs MLP rollback (per domain)", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_rollback_contrast.pdf", bbox_inches="tight")
plt.close()
print("OK fig1_rollback_contrast.pdf")

# ===== Figure 2 =====
fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})

ax = axes[0]
conds = ["Q", "K", "V", "O", "Q+K"]
diffs = [0.12, 0.31, -2.68, -3.08, 0.44]
errors = [0.22, 0.29, 0.05, 0.08, 0.29]
colors = [QK_COLOR, QK_COLOR, VO_COLOR, VO_COLOR, QK_COLOR]
ax.bar(conds, diffs, yerr=errors, color=colors, capsize=4, edgecolor="black", lw=0.4)
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Wiki PPL diff (Wiki-only split)")
ax.set_title("(a) Q/K/V/O rollback", fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
comps = ["Q", "K", "V", "O"]
mags = [0.0201, 0.0194, 0.0182, 0.0185]
colors_mag = [QK_COLOR, QK_COLOR, VO_COLOR, VO_COLOR]
ax.bar(comps, mags, color=colors_mag, edgecolor="black", lw=0.4)
ax.set_ylabel(r"Normalized $\Delta W$")
ax.set_ylim(0.017, 0.021)
ax.set_title("(b) Change magnitude", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_qkvo_decomp.pdf", bbox_inches="tight")
plt.close()
print("OK fig2_qkvo_decomp.pdf")

# ===== Figure 3 =====
fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.6))

ax = axes[0]
ax.bar(["V/O freeze"], [-2.98], yerr=[0.13], color=VO_COLOR, capsize=6,
       edgecolor="black", lw=0.4)
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Wiki PPL diff")
ax.set_ylim(-4.5, 1)
ax.text(0, -3.5, "-2.98\n±0.13", ha="center", va="top", fontsize=8)
ax.set_title("(a) V/O freeze\n(3 seeds, stress)", fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
labels = ["V/O", "Q/K"]
means = [-2.98, 3.17]
errs = [0.13, 2.53]
ax.bar(labels, means, yerr=errs, color=[VO_COLOR, QK_COLOR], capsize=6,
       edgecolor="black", lw=0.4, alpha=0.85)
qk_seeds = [0.26, 4.73, 4.52]
ax.scatter([1] * 3, qk_seeds, color="black", zorder=10, s=22, marker="x", lw=1.2)
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Wiki PPL diff")
ax.set_title("(b) V/O vs Q/K freeze\n(same param count)", fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
labels = ["V/O\n(100%)", "Random\n(56%)", "Q/K\n(0%)"]
means = [-2.98, -2.54, 3.17]
errs = [0.13, 0.10, 2.53]
ax.bar(labels, means, yerr=errs, color=[VO_COLOR, RAND_COLOR, QK_COLOR],
       capsize=6, edgecolor="black", lw=0.4)
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Wiki PPL diff")
ax.set_title("(c) Specificity controls\n(V/O inclusion ratio)", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_vofreeze_controls.pdf", bbox_inches="tight")
plt.close()
print("OK fig3_vofreeze_controls.pdf")

# ===== Figure 4 =====
fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.6))

ax = axes[0]
dirs = ["Forward\n(Wiki$\\rightarrow$PubMed)", "Reverse\n(PubMed$\\rightarrow$Wiki)"]
means = [-6.27, 3.26]
errs = [0.13, 0.09]
ax.bar(dirs, means, yerr=errs, color=[VO_COLOR, MLP_COLOR],
       capsize=6, edgecolor="black", lw=0.4)
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Wiki PPL diff")
ax.set_ylim(-8, 6)
ax.text(0, -6.6, "-6.27\n±0.13", ha="center", va="top", fontsize=8)
ax.text(1, 3.6, "+3.26\n±0.09", ha="center", va="bottom", fontsize=8)
ax.set_title("(a) Bidirectional V/O transplantation", fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
labels = ["V/O all", "O only", "V only"]
vals_360M = [-6.27, -6.27, -2.25]
vals_17B = [-5.90, -5.90, 9.86]
x = np.arange(len(labels))
w = 0.4
ax.bar(x - w / 2, vals_360M, width=w, color=VO_COLOR, label="360M (3 seed)",
       edgecolor="black", lw=0.4)
ax.bar(x + w / 2, vals_17B, width=w, color=MLP_COLOR, label="1.7B (1 seed)",
       edgecolor="black", lw=0.4)
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Wiki PPL diff (forward)")
ax.legend(loc="upper left", frameon=False, fontsize=7)
ax.set_title("(b) Scale: V vs O sign reversal", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_activation_scale.pdf", bbox_inches="tight")
plt.close()
print("OK fig4_activation_scale.pdf")


def draw_heatmap(ax, values, xticklabels, yticklabels, *, cmap, vmin=None, vmax=None,
                 cbar_label="", annot_fmt=".2f", annot_values=None):
    """Small matplotlib-only heatmap helper to avoid a seaborn runtime dependency."""
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    cbar = ax.figure.colorbar(im, ax=ax)
    if cbar_label:
        cbar.ax.set_ylabel(cbar_label)

    ax.set_xticks(np.arange(len(xticklabels)), labels=xticklabels)
    ax.set_yticks(np.arange(len(yticklabels)), labels=yticklabels)
    ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    shown = values if annot_values is None else annot_values
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, format(shown[i, j], annot_fmt), ha="center", va="center", fontsize=7)
    return im

# ===== Figure A1 (5x6 heatmap from real freeze-timing data, seed=42) =====
fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.7, 2.6))

base_p = PHASE2 / "pubmed_front_stress_layers32_seed42_2026-03-27_024655/snapshot_PubMed.json"
base_ppl = json.load(open(base_p))["ppl"]

domains_list = ["Wiki", "Law", "Math", "Patent", "ArXiv", "PubMed"]
tp_tags = ["wiki", "law", "math", "patent", "arxiv"]
tp_labels = ["A\nafter Wiki", "B\nafter Law", "C\nafter Math",
             "D\nafter Patent", "E\nafter ArXiv"]
matrix = np.zeros((5, 6))
for i, tag in enumerate(tp_tags):
    pdir = list(PHASE2.glob(f"vo_freeze_after_{tag}_stress_seed42_*"))[0]
    sd = json.load(open(pdir / "snapshot_PubMed.json"))["ppl"]
    for j, dom in enumerate(domains_list):
        matrix[i, j] = sd[dom] - base_ppl[dom]

# Divergent colormap centered at 0 (negative = improvement, positive = worse)
vmax = max(abs(matrix.min()), abs(matrix.max()))
draw_heatmap(ax, matrix, domains_list, tp_labels, cmap="RdBu_r",
             vmin=-vmax, vmax=vmax, cbar_label="PPL diff vs baseline",
             annot_fmt="+.2f")
ax.set_xlabel("Evaluation domain")
ax.set_ylabel("V/O freeze timepoint")
plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "figA1_freeze_timing.pdf", bbox_inches="tight")
plt.close()
print("OK figA1_freeze_timing.pdf")

# ===== Figure A2 =====
fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.6, 2.6))

components = ["V", "O", "MLP", "K", "Q"]
bands = ["front\n(L0-L15)", "back\n(L16-L30)", "top\n(L31)"]
data = np.array([
    [8.77e-8, 2.68e-8, 2.88e-8],   # V
    [4.83e-9, 2.13e-9, 1.46e-9],   # O
    [1.29e-7, 2.09e-8, 1.40e-6],   # MLP
    [5.00e-9, 6.60e-9, 6.75e-9],   # K
    [2.98e-9, 2.49e-9, 1.62e-9],   # Q
])
log_data = np.log10(data)

draw_heatmap(ax, log_data, bands, components, cmap="viridis",
             cbar_label=r"$\log_{10}$ Fisher", annot_fmt=".2e",
             annot_values=data)
ax.set_xlabel("Layer band")
ax.set_ylabel("Component")
plt.setp(ax.get_xticklabels(), rotation=0)
plt.setp(ax.get_yticklabels(), rotation=0)

plt.tight_layout()
plt.savefig(FIG_DIR / "figA2_fisher_heatmap.pdf", bbox_inches="tight")
plt.close()
print("OK figA2_fisher_heatmap.pdf")

print("\nAll 6 figures generated in", FIG_DIR.relative_to(ROOT))
