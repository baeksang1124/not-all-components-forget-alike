from __future__ import annotations

import sys
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2_config import Config
else:
    from .phase2_config import Config


def compute_ppl(model, dataloader, device, max_batches: int = 60) -> float:
    model.eval()
    total_loss, total_tok = 0.0, 0
    with torch.no_grad(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_available(),
    ):
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = ids.masked_fill(mask == 0, -100)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            n = mask.sum().item()
            total_loss += out.loss.item() * n
            total_tok += n
    model.train()
    return float(np.exp(total_loss / max(total_tok, 1)))


def collect_batch_ppls(model, dataloader, device, max_batches: int = 24) -> List[float]:
    was_training = model.training
    model.eval()
    batch_ppls: List[float] = []
    with torch.no_grad(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_available(),
    ):
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = ids.masked_fill(mask == 0, -100)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            batch_ppls.append(float(np.exp(out.loss.item())))
    if was_training:
        model.train()
    return batch_ppls


def calibrate_forgetting_thresholds(
    model,
    calibration_loaders: Dict[str, object],
    config: Config,
    device: str,
    domain_configs: Optional[List[dict]] = None,
) -> Dict[str, object]:
    mode = config.calibration_mode
    pretrain_set: set = set()
    if domain_configs:
        for dcfg in domain_configs:
            if dcfg.get("pretrain_included"):
                pretrain_set.add(dcfg["name"])

    summary: Dict[str, object] = {
        "enabled": bool(config.auto_calibrate_forgetting),
        "mode": mode,
        "requested_domains": list(calibration_loaders.keys()),
        "used_domains": [],
        "domains": {},
        "applied": False,
        "previous": {
            "forgetting_delta_abs": float(config.forgetting_delta_abs),
            "forgetting_delta_rel": float(config.forgetting_delta_rel),
        },
    }
    if not config.auto_calibrate_forgetting or not calibration_loaders:
        return summary

    for domain_name, loader in calibration_loaders.items():
        batch_ppls = collect_batch_ppls(
            model, loader, device, max_batches=config.calibration_max_batches
        )
        if len(batch_ppls) < 2:
            continue
        arr = np.asarray(batch_ppls, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        robust_sigma = max(1.4826 * mad, 1e-6)
        robust_rel = robust_sigma / max(med, 1e-6)
        summary["used_domains"].append(domain_name)
        summary["domains"][domain_name] = {
            "median_batch_ppl": round(med, 4),
            "mad_batch_ppl": round(mad, 6),
            "robust_sigma_abs": round(robust_sigma, 6),
            "robust_sigma_rel": round(robust_rel, 6),
            "n_batches": int(len(arr)),
            "pretrain_included": domain_name in pretrain_set,
        }

    if not summary["used_domains"]:
        return summary

    def pool(names):
        abs_vals = [summary["domains"][n]["robust_sigma_abs"] for n in names]
        rel_vals = [summary["domains"][n]["robust_sigma_rel"] for n in names]
        return (
            float(np.median(abs_vals)) if abs_vals else None,
            float(np.median(rel_vals)) if rel_vals else None,
        )

    all_used = summary["used_domains"]
    pretrain_used = [n for n in all_used if n in pretrain_set]
    oop_used = [n for n in all_used if n not in pretrain_set]

    if mode == "pretrain_only":
        source = pretrain_used if pretrain_used else all_used
        med_abs, med_rel = pool(source)
        summary["threshold_source"] = source
    elif mode == "groupwise":
        med_abs, med_rel = pool(pretrain_used) if pretrain_used else pool(all_used)
        oop_abs, oop_rel = pool(oop_used) if oop_used else (None, None)
        summary["threshold_source"] = pretrain_used if pretrain_used else all_used
        summary["groupwise"] = {
            "pretrain": {
                "delta_abs": round(med_abs, 6) if med_abs else None,
                "delta_rel": round(med_rel, 6) if med_rel else None,
                "domains": pretrain_used,
            },
            "out_of_pretrain": {
                "delta_abs": round(oop_abs, 6) if oop_abs else None,
                "delta_rel": round(oop_rel, 6) if oop_rel else None,
                "domains": oop_used,
            },
        }
    else:
        med_abs, med_rel = pool(all_used)
        summary["threshold_source"] = all_used

    if med_abs is not None and med_rel is not None:
        config.forgetting_delta_abs = max(1e-6, med_abs * config.calibration_forgetting_multiplier)
        config.forgetting_delta_rel = max(1e-6, med_rel * config.calibration_forgetting_multiplier)
        summary["applied"] = True
        summary["updated"] = {
            "forgetting_delta_abs": round(float(config.forgetting_delta_abs), 6),
            "forgetting_delta_rel": round(float(config.forgetting_delta_rel), 6),
            "multiplier": float(config.calibration_forgetting_multiplier),
        }
    return summary


def eval_all_domains(model, eval_loaders: Dict[str, object], device: str, max_batches: int = 60) -> Dict[str, float]:
    return {
        name: compute_ppl(model, loader, device, max_batches=max_batches)
        for name, loader in eval_loaders.items()
    }


def select_training_eval_loaders(
    eval_loaders: Dict[str, object],
    tracker,
    task_idx: int,
    include_current: bool = True,
    include_future: bool = False,
) -> Dict[str, object]:
    selected: Dict[str, object] = {}
    for name, loader in eval_loaders.items():
        domain_task_idx = tracker.domain_to_task_idx.get(name)
        if domain_task_idx is None:
            selected[name] = loader
            continue
        if include_future:
            selected[name] = loader
            continue
        if domain_task_idx < task_idx or (include_current and domain_task_idx == task_idx):
            selected[name] = loader
    return selected
