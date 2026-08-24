from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def apply_plot_font() -> None:
    for font_name in [
        "NanumGothic",
        "NanumBarunGothic",
        "NanumSquare",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    ]:
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
            plt.rcParams["font.family"] = font_name
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False


def save_plots(
    all_logs: List[dict],
    tracker,
    domain_names: List[str],
    num_layers: int,
    output_dir: str,
    task_boundaries: List[int],
):
    apply_plot_font()

    sample_layers = [int(i) for i in np.linspace(0, num_layers - 1, min(8, num_layers))]
    colors = plt.cm.viridis(np.linspace(0, 1, len(sample_layers)))
    domain_colors = plt.cm.tab10(np.linspace(0, 0.9, len(domain_names)))

    fig, axes = plt.subplots(3, 2, figsize=(20, 16))
    fig.suptitle(
        "Multi-Task Plasticity Loss (SmolLM2-360M, lr=5e-4)\n"
        f"Tasks: {' → '.join(domain_names)}",
        fontsize=13,
        fontweight="bold",
    )

    steps_list = list(tracker.steps)

    def add_task_boundaries(ax):
        task_labels = [lg["domain"] for lg in all_logs]
        for b, lbl in zip(task_boundaries, task_labels):
            ax.axvline(b, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
            ax.text(
                b + 30,
                ax.get_ylim()[1] * 0.95,
                lbl,
                fontsize=7,
                color="gray",
                rotation=90,
                va="top",
            )

    ax = axes[0, 0]
    for ci, li in enumerate(sample_layers):
        vals = list(tracker.history["raw_sparsity"][li])
        ax.plot(
            steps_list[: len(vals)],
            vals,
            label=f"L{li}",
            color=colors[ci],
            alpha=0.85,
            linewidth=1.5,
        )
    ax.set_title("Raw Hoyer Sparsity (per layer)")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Sparsity")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    add_task_boundaries(ax)

    ax = axes[0, 1]
    for ci, li in enumerate(sample_layers):
        raw_vals = list(tracker.history["raw_sparsity"][li])
        vel_vals = []
        for idx, val in enumerate(raw_vals):
            if idx == 0:
                vel_vals.append(0.0)
                continue
            dt = max(steps_list[idx] - steps_list[idx - 1], 1)
            vel_vals.append((val - raw_vals[idx - 1]) / dt)
        ax.plot(
            steps_list[: len(vel_vals)],
            vel_vals,
            label=f"L{li}",
            color=colors[ci],
            alpha=0.85,
            linewidth=1.5,
        )
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5, alpha=0.6)
    ax.set_title("Sparsity Velocity dS/dt (plasticity metric)")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("dS/dt")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    add_task_boundaries(ax)

    ax = axes[1, 0]
    for di, dname in enumerate(domain_names):
        steps_e, ppls_e = [], []
        for lg in all_logs:
            for ev in lg.get("ppl_per_eval", []):
                if dname in ev["ppl"]:
                    steps_e.append(ev["global_step"])
                    ppls_e.append(ev["ppl"][dname])
        if steps_e:
            ax.plot(
                steps_e,
                ppls_e,
                "o-",
                label=dname,
                color=domain_colors[di],
                linewidth=1.8,
                markersize=3,
            )
    for _, tf_map in tracker.t_forgetting.items():
        for _, tf in tf_map.items():
            if tf is not None:
                ax.axvline(tf, color="red", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_title("PPL trend across all domains")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("PPL")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    add_task_boundaries(ax)

    ax = axes[1, 1]
    n_tasks = len(all_logs)
    n_domains = len(domain_names)
    matrix = np.full((n_tasks, n_domains), np.nan)
    for ti, lg in enumerate(all_logs):
        evals = lg.get("ppl_per_eval", [])
        if not evals:
            continue
        first_ppl = evals[0]["ppl"]
        last_ppl = evals[-1]["ppl"]
        for di, dname in enumerate(domain_names):
            if dname in first_ppl and dname in last_ppl:
                matrix[ti, di] = (
                    (last_ppl[dname] - first_ppl[dname]) / (first_ppl[dname] + 1e-6) * 100
                )
    task_labels = [lg["domain"] for lg in all_logs]
    im = ax.imshow(matrix, cmap="RdBu_r", aspect="auto", vmin=-50, vmax=50)
    ax.set_xticks(range(n_domains))
    ax.set_xticklabels(domain_names, rotation=30, fontsize=8)
    ax.set_yticks(range(n_tasks))
    ax.set_yticklabels(task_labels, fontsize=8)
    ax.set_title("Task × Domain PPL change rate (%)\nred=forgetting, blue=improvement")
    plt.colorbar(im, ax=ax)
    for ti in range(n_tasks):
        for di in range(n_domains):
            if not np.isnan(matrix[ti, di]):
                ax.text(
                    di,
                    ti,
                    f"{matrix[ti,di]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(matrix[ti, di]) > 25 else "black",
                )

    ax = axes[2, 0]
    scores = tracker.aggregated_plasticity_score()
    layer_ids = [l for l in range(num_layers) if not np.isnan(scores.get(l, float("nan")))]
    score_vals = [scores[l] for l in layer_ids]
    bar_colors = [
        "tomato" if s < 0.3 else "orange" if s < 0.6 else "steelblue"
        for s in score_vals
    ]
    ax.barh(layer_ids, score_vals, color=bar_colors, alpha=0.85)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.2, alpha=0.6)
    ax.axvline(0.3, color="red", linestyle=":", linewidth=1.5, alpha=0.8, label="collapse <0.3")
    ax.axvline(0.6, color="orange", linestyle=":", linewidth=1.2, alpha=0.6, label="degraded <0.6")
    ax.set_title("Plasticity score per layer (late/early velocity ratio)")
    ax.set_xlabel("Plasticity Score")
    ax.set_ylabel("Layer")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2, 1]
    collapse_steps = [tracker.t_collapse.get(i) or 0 for i in range(num_layers)]
    bar_c = ["tomato" if s > 0 else "lightgray" for s in collapse_steps]
    ax.barh(range(num_layers), collapse_steps, color=bar_c, alpha=0.85)
    ax.set_title("Primary Collapse Onset t_C per Layer")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Layer")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "plasticity_multitask.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → plot saved: {path}")
    return path
