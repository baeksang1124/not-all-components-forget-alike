from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare hidden drift, output drift, and Wiki PPL from checkpoint feature dumps.")
    parser.add_argument("--feature-summary", required=True, help="Path to checkpoint_features/summary.json")
    parser.add_argument("--out-dir", default="", help="Optional output dir")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def aggregate_feature_dump(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu")
    layers = sorted(payload["domains"][next(iter(payload["domains"]))][0]["pooled_hidden"].keys(), key=int)
    domain_names = list(payload["domains"].keys())

    agg_hidden = {}
    agg_output = {}
    for domain_name in domain_names:
        rows = payload["domains"][domain_name]
        if not rows:
            continue
        pooled_logits = []
        pooled_hidden = {layer: [] for layer in layers}
        for row in rows:
            pooled_logits.append(row["pooled_logits"].float().mean(dim=0).numpy())
            for layer in layers:
                pooled_hidden[layer].append(row["pooled_hidden"][layer].float().mean(dim=0).numpy())
        agg_output[domain_name] = np.mean(np.stack(pooled_logits, axis=0), axis=0)
        agg_hidden[domain_name] = {
            layer: np.mean(np.stack(vals, axis=0), axis=0)
            for layer, vals in pooled_hidden.items()
        }

    return {
        "checkpoint_path": payload["checkpoint_path"],
        "checkpoint_meta": payload["checkpoint_meta"],
        "layers": [int(layer) for layer in layers],
        "domains": domain_names,
        "hidden": agg_hidden,
        "output": agg_output,
    }


def build_snapshot_map(run_dir: Path) -> list[dict]:
    results = load_json(run_dir / "results_multitask.json")
    order = results["domain_order"]
    return [load_json(run_dir / f"snapshot_{domain}.json") for domain in order]


def nearest_snapshot_wiki(snapshots: list[dict], global_step: int | None) -> float | None:
    if global_step is None:
        return None
    nearest = None
    for snap in snapshots:
        step = int(snap["global_step"])
        if step <= int(global_step):
            nearest = snap
        else:
            break
    if nearest is None:
        nearest = snapshots[0] if snapshots else None
    return None if nearest is None else float(nearest["ppl"]["Wiki"])


def compute_series(summary: dict) -> tuple[dict, list[dict]]:
    run_dir = Path(summary["run_dir"]).resolve()
    outputs = [Path(p) for p in summary["outputs"]]
    dumps = [aggregate_feature_dump(path) for path in outputs]
    dumps.sort(key=lambda d: (d["checkpoint_meta"].get("global_step") or 0, d["checkpoint_meta"].get("step") or 0))
    ref = dumps[0]
    snapshots = build_snapshot_map(run_dir)

    series = {
        "steps": [],
        "wiki_ppl": [],
        "output_drift_mean": [],
        "output_drift_by_domain": {},
        "hidden_drift_mean_by_layer": {},
        "hidden_drift_by_domain_layer": {},
    }

    for domain_name in ref["domains"]:
        series["output_drift_by_domain"][domain_name] = []
    for layer in ref["layers"]:
        layer_key = str(layer)
        series["hidden_drift_mean_by_layer"][layer_key] = []
        series["hidden_drift_by_domain_layer"][layer_key] = {domain_name: [] for domain_name in ref["domains"]}

    rows = []
    for dump in dumps:
        gstep = dump["checkpoint_meta"].get("global_step") or dump["checkpoint_meta"].get("step") or 0
        series["steps"].append(int(gstep))
        series["wiki_ppl"].append(nearest_snapshot_wiki(snapshots, gstep))

        output_domain_drifts = []
        for domain_name in ref["domains"]:
            drift = 1.0 - cosine(dump["output"][domain_name], ref["output"][domain_name])
            series["output_drift_by_domain"][domain_name].append(drift)
            output_domain_drifts.append(drift)
        series["output_drift_mean"].append(float(np.mean(output_domain_drifts)))

        row = {
            "global_step": int(gstep),
            "reason": dump["checkpoint_meta"].get("reason"),
            "wiki_ppl": nearest_snapshot_wiki(snapshots, gstep),
            "output_drift_mean": float(np.mean(output_domain_drifts)),
            "layers": {},
        }
        for layer in ref["layers"]:
            layer_key = str(layer)
            layer_drifts = []
            for domain_name in ref["domains"]:
                drift = 1.0 - cosine(
                    dump["hidden"][domain_name][layer_key],
                    ref["hidden"][domain_name][layer_key],
                )
                series["hidden_drift_by_domain_layer"][layer_key][domain_name].append(drift)
                layer_drifts.append(drift)
            mean_drift = float(np.mean(layer_drifts))
            series["hidden_drift_mean_by_layer"][layer_key].append(mean_drift)
            row["layers"][layer_key] = {"hidden_drift_mean": mean_drift}
        rows.append(row)

    return series, rows


def write_markdown(out_dir: Path, rows: list[dict], tracked_layers: list[int]) -> None:
    lines = [
        "# Readout vs Representation",
        "",
        "| global_step | reason | wiki_ppl | output_drift_mean | " + " | ".join(f"L{layer}_hidden_drift" for layer in tracked_layers) + " |",
        "|---:|---|---:|---:|" + "|".join(["---:"] * len(tracked_layers)) + "|",
    ]
    for row in rows:
        vals = " | ".join(f"{row['layers'][str(layer)]['hidden_drift_mean']:.4f}" for layer in tracked_layers)
        wiki = "NA" if row["wiki_ppl"] is None else f"{row['wiki_ppl']:.4f}"
        lines.append(
            f"| {row['global_step']} | {row['reason']} | {wiki} | {row['output_drift_mean']:.4f} | {vals} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- hidden drift is the domain-average cosine distance relative to checkpoint 0.",
            "- output drift is the domain-average pooled-logit cosine distance relative to checkpoint 0.",
            "- Wiki PPL is taken from the nearest snapshot at or below the checkpoint's global step.",
        ]
    )
    (out_dir / "readout_vs_representation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_series(out_dir: Path, series: dict, tracked_layers: list[int]) -> None:
    steps = series["steps"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    ax = axes[0]
    ax.plot(steps, series["output_drift_mean"], color="#d55e00", linewidth=2, marker="o", label="output drift mean")
    for layer in tracked_layers:
        ax.plot(
            steps,
            series["hidden_drift_mean_by_layer"][str(layer)],
            linewidth=1.8,
            marker="o",
            label=f"L{layer} hidden drift",
        )
    ax.set_ylabel("Cosine Distance vs Ref")
    ax.set_title("Hidden Drift vs Output Drift")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, ncol=2)

    ax2 = axes[1]
    ax2.plot(steps, series["wiki_ppl"], color="#0072b2", linewidth=2, marker="o", label="Wiki PPL")
    ax2.set_xlabel("Global Step")
    ax2.set_ylabel("Wiki PPL")
    ax2.set_title("Wiki PPL")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "readout_vs_representation.png", dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    feature_summary_path = Path(args.feature_summary).resolve()
    summary = load_json(feature_summary_path)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else feature_summary_path.parent / "readout_vs_representation"
    out_dir.mkdir(parents=True, exist_ok=True)

    series, rows = compute_series(summary)
    tracked_layers = sorted(summary["layers"])
    (out_dir / "series.json").write_text(json.dumps(series, indent=2), encoding="utf-8")
    (out_dir / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_markdown(out_dir, rows, tracked_layers)
    plot_series(out_dir, series, tracked_layers)

    meta = {
        "feature_summary": str(feature_summary_path),
        "outputs": [
            "series.json",
            "rows.json",
            "readout_vs_representation.md",
            "readout_vs_representation.png",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(out_dir)


if __name__ == "__main__":
    main()
