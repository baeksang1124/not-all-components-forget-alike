from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2_common import now_iso, save_json_atomic
    from phase2_config import Config
else:
    from .phase2_common import now_iso, save_json_atomic
    from .phase2_config import Config


def write_run_status(
    path: str,
    *,
    status: str,
    config: Config,
    active_domain_order: List[str],
    extra: dict | None = None,
) -> None:
    payload = {
        "timestamp": now_iso(),
        "status": status,
        "core_settings": {
            "output_dir": config.output_dir,
            "model_name": config.model_name,
            "seed": config.seed,
            "lr": config.lr,
            "train_tokens_per_task": config.train_tokens_per_task,
            "eval_samples": config.eval_samples,
            "eval_max_batches": config.eval_max_batches,
            "checkpoint_mode": config.checkpoint_mode,
            "phase2_logging_enabled": config.phase2_logging_enabled,
            "repr_stab_enabled": config.repr_stab_enabled,
        },
        "active_domain_order": active_domain_order,
    }
    if extra:
        payload.update(extra)
    save_json_atomic(path, payload)


def build_task_snapshot(
    *,
    domain_name: str,
    task_idx: int,
    global_step: int,
    ppl: Dict[str, float],
    tracker,
) -> dict:
    return {
        "domain": domain_name,
        "task_idx": task_idx,
        "global_step": global_step,
        "t_collapse_definition": (
            "primary_t_C=rolling_plasticity_strict_kc; "
            "cusum_saved_as_diagnostics_only"
        ),
        "ppl": ppl,
        "plasticity": {
            str(k): round(v, 4)
            for k, v in tracker.plasticity_score().items()
            if not np.isnan(v)
        },
        "plasticity_per_task": {
            str(ti): {str(k): round(v, 4) for k, v in scores.items() if not np.isnan(v)}
            for ti, scores in tracker.plasticity_per_task.items()
        },
        "t_forgetting": tracker.t_forgetting,
        "t_collapse_cusum_by_task": {
            str(ti): {str(k): v for k, v in vals.items()}
            for ti, vals in tracker.t_collapse_cusum_by_task.items()
        },
        "t_collapse_iqr_by_task": {
            str(ti): {str(k): v for k, v in vals.items()}
            for ti, vals in tracker.t_collapse_iqr_by_task.items()
        },
        "t_collapse_cusum": {str(k): v for k, v in tracker.t_collapse_cusum.items() if v},
        "t_collapse_iqr": {str(k): v for k, v in tracker.t_collapse_iqr.items() if v},
        "t_collapse": {str(k): v for k, v in tracker.t_collapse.items() if v},
        "t_collapse_final": {
            str(k): v for k, v in tracker.t_collapse_final.items() if v is not None
        },
        "t_degrade_final": {
            str(k): v for k, v in tracker.t_degrade_final.items() if v is not None
        },
        "dead_neuron_latest": {
            str(li): round(tracker.dead_neuron_history[li][-1][1], 4)
            for li in range(tracker.num_layers)
            if tracker.dead_neuron_history[li]
        },
        "rolling_plasticity_latest": {
            str(li): (round(float(v), 6) if v is not None else None)
            for li, v in tracker.rolling_plasticity_latest.items()
        },
        "k_c_streak_count_latest": {
            str(li): int(v) for li, v in tracker._kc_streak_count.items()
        },
    }


def save_task_snapshot(output_dir: str, snapshot: dict) -> str:
    snap_path = os.path.join(output_dir, f"snapshot_{snapshot['domain']}.json")
    with open(snap_path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    return snap_path


def save_results(
    config: Config,
    all_logs: List[dict],
    tracker,
    domain_names: List[str],
    baseline_ppl: Dict[str, float],
):
    plasticity = tracker.aggregated_plasticity_score()
    collapsed = [l for l, s in plasticity.items() if not np.isnan(s) and s < 0.3]
    degraded = [l for l, s in plasticity.items() if not np.isnan(s) and 0.3 <= s < 0.6]
    cusum_hist, iqr_hist = tracker.detector_score_histories()

    detector_latest = {}
    for li in range(tracker.num_layers):
        key = str(li)
        c_last = cusum_hist.get(key, [])[-1] if cusum_hist.get(key) else None
        i_last = iqr_hist.get(key, [])[-1] if iqr_hist.get(key) else None
        c_score = c_last["score"] if c_last is not None else None
        c_thr = c_last["threshold"] if c_last is not None else None
        i_score = i_last["score"] if i_last is not None else None
        i_thr = i_last["threshold"] if i_last is not None else None
        detector_latest[key] = {
            "cusum_score": float(c_score) if c_score is not None else None,
            "cusum_threshold": float(c_thr) if c_thr is not None else None,
            "cusum_margin": float(c_score - c_thr) if (c_score is not None and c_thr is not None) else None,
            "iqr_score": float(i_score) if i_score is not None else None,
            "iqr_threshold": float(i_thr) if i_thr is not None else None,
            "iqr_margin": float(i_score - i_thr) if (i_score is not None and i_thr is not None) else None,
        }

    results = {
        "config": {k: str(v) if isinstance(v, list) else v for k, v in config.__dict__.items()},
        "domain_order": domain_names,
        "t_collapse_definition": (
            "primary_t_C=rolling_plasticity_strict_kc; "
            "cusum_saved_as_diagnostics_only"
        ),
        "baseline_ppl": baseline_ppl,
        "calibration_summary": getattr(config, "calibration_summary", None),
        "domain_boundary_ppl": {
            domain: round(val, 4) for domain, val in tracker._domain_boundary_ppl.items()
        },
        "t_forgetting": tracker.t_forgetting,
        "forgetting_baseline_per_task": {
            str(ti): {domain: round(val, 4) for domain, val in vals.items()}
            for ti, vals in tracker.forgetting_baseline_per_task.items()
        },
        "t_collapse_cusum_by_task": {
            str(ti): {str(k): v for k, v in vals.items()}
            for ti, vals in tracker.t_collapse_cusum_by_task.items()
        },
        "t_collapse_iqr_by_task": {
            str(ti): {str(k): v for k, v in vals.items()}
            for ti, vals in tracker.t_collapse_iqr_by_task.items()
        },
        "t_collapse_cusum": {str(k): v for k, v in tracker.t_collapse_cusum.items() if v},
        "t_collapse_iqr": {str(k): v for k, v in tracker.t_collapse_iqr.items() if v},
        "t_collapse": {str(k): v for k, v in tracker.t_collapse.items() if v},
        "plasticity_score_aggregation": "min_over_tasks",
        "plasticity_scores": {
            str(k): round(v, 4) for k, v in plasticity.items() if not np.isnan(v)
        },
        "plasticity_per_task": {
            str(ti): {str(k): round(v, 4) for k, v in scores.items() if not np.isnan(v)}
            for ti, scores in tracker.plasticity_per_task.items()
        },
        "collapsed_layers": collapsed,
        "degraded_layers": degraded,
        "plasticity_loss_rate": round(len(collapsed) / max(len(plasticity), 1), 3),
        "t_collapse_final": {
            str(k): v for k, v in tracker.t_collapse_final.items() if v is not None
        },
        "t_degrade_final": {
            str(k): v for k, v in tracker.t_degrade_final.items() if v is not None
        },
        "detector_diagnostics_per_task": {
            str(ti): {
                str(li): {
                    "n_init": int(diag["n_init"]),
                    "mu": float(diag["mu"]),
                    "std": float(diag["std"]),
                    "slack": float(diag["slack"]),
                    "threshold": float(diag["threshold"]),
                    "init_finalized_step": int(diag["init_finalized_step"]),
                    "iqr_ref_window_size": int(diag.get("iqr_ref_window_size", 0)),
                    "iqr_ref_fallback": bool(diag.get("iqr_ref_fallback", False)),
                }
                for li, diag in layer_map.items()
            }
            for ti, layer_map in tracker.detector_diagnostics_per_task.items()
        },
        "dead_neuron_final": {
            str(li): round(tracker.dead_neuron_history[li][-1][1], 4)
            for li in range(tracker.num_layers)
            if tracker.dead_neuron_history[li]
        },
        "rolling_plasticity_latest": {
            str(li): (round(float(v), 6) if v is not None else None)
            for li, v in tracker.rolling_plasticity_latest.items()
        },
        "k_c_streak_count_latest": {
            str(li): int(v) for li, v in tracker._kc_streak_count.items()
        },
        "cusum_score_history": cusum_hist,
        "iqr_score_history": iqr_hist,
        "detector_latest": detector_latest,
        "task_summaries": [
            {
                "domain": lg["domain"],
                "n_evals": len(lg.get("ppl_per_eval", [])),
                "first_ppl": lg["ppl_per_eval"][0]["ppl"] if lg.get("ppl_per_eval") else {},
                "final_ppl": lg["ppl_per_eval"][-1]["ppl"] if lg.get("ppl_per_eval") else {},
            }
            for lg in all_logs
        ],
    }

    path = os.path.join(config.output_dir, "results_multitask.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  → results saved: {path}")
    return results
