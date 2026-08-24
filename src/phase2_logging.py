from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import torch


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _to_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class Phase2Logger:
    def __init__(
        self,
        run_dir: str,
        *,
        enabled: bool = False,
        target_layers: Optional[List[int]] = None,
        min_task_idx: int = 2,
        active_local_steps: int = 8000,
        repr_every: int = 1000,
        dynamics_every: int = 100,
    ):
        self.enabled = bool(enabled)
        self.run_dir = run_dir
        self.target_layers = list(target_layers or [])
        self.min_task_idx = int(min_task_idx)
        self.active_local_steps = int(active_local_steps)
        self.repr_every = int(repr_every)
        self.dynamics_every = int(dynamics_every)

        self.repr_dir = os.path.join(run_dir, "phase2_repr")
        self.dynamics_path = os.path.join(run_dir, "phase2_dynamics.jsonl")
        self.similarity_path = os.path.join(run_dir, "phase2_similarity.json")

        if self.enabled:
            os.makedirs(self.repr_dir, exist_ok=True)

    def in_active_window(self, *, task_idx: int, local_step: int) -> bool:
        if not self.enabled:
            return False
        if task_idx < self.min_task_idx:
            return False
        if local_step > self.active_local_steps:
            return False
        return True

    def should_log_repr(self, *, task_idx: int, local_step: int) -> bool:
        return self.in_active_window(task_idx=task_idx, local_step=local_step) and (
            local_step % self.repr_every == 0
        )

    def should_log_dynamics(self, *, task_idx: int, local_step: int) -> bool:
        return self.in_active_window(task_idx=task_idx, local_step=local_step) and (
            local_step % self.dynamics_every == 0
        )

    def log_repr(
        self,
        *,
        global_step: int,
        task_idx: int,
        local_step: int,
        layer_states: Dict[int, torch.Tensor],
        tag: str = "periodic",
    ) -> Optional[str]:
        if not self.enabled:
            return None

        payload = {
            "timestamp": _now_iso(),
            "global_step": int(global_step),
            "task_idx": int(task_idx),
            "local_step": int(local_step),
            "tag": tag,
            "target_layers": {},
        }

        for layer_idx in self.target_layers:
            state = layer_states.get(layer_idx)
            if state is None:
                continue
            vec = state.detach().float().cpu()
            if vec.ndim > 1:
                vec = vec.mean(dim=tuple(range(vec.ndim - 1)))
            payload["target_layers"][str(layer_idx)] = {
                "shape": list(vec.shape),
                "mean": float(vec.mean().item()),
                "std": float(vec.std().item()) if vec.numel() > 1 else 0.0,
                "vector": vec.tolist(),
            }

        out_path = os.path.join(self.repr_dir, f"repr_step_{global_step:06d}.json")
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        return out_path

    def log_dynamics(
        self,
        *,
        global_step: int,
        task_idx: int,
        local_step: int,
        grad_norms: Dict[int, Optional[float]],
        update_norms: Dict[int, Optional[float]],
        optimizer_state_norms: Dict[int, Dict[str, Optional[float]]],
        tag: str = "periodic",
    ) -> None:
        if not self.enabled:
            return

        record = {
            "timestamp": _now_iso(),
            "global_step": int(global_step),
            "task_idx": int(task_idx),
            "local_step": int(local_step),
            "tag": tag,
            "target_layers": {},
        }

        for layer_idx in self.target_layers:
            grad_norm = _to_float(grad_norms.get(layer_idx))
            update_norm = _to_float(update_norms.get(layer_idx))
            ratio = None
            if grad_norm is not None and update_norm is not None and grad_norm > 0:
                ratio = update_norm / grad_norm
            record["target_layers"][str(layer_idx)] = {
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "update_over_grad": ratio,
                "optimizer_state": optimizer_state_norms.get(layer_idx, {}),
            }

        with open(self.dynamics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def save_similarity_summary(self, payload: dict) -> str:
        os.makedirs(os.path.dirname(self.similarity_path), exist_ok=True)
        with open(self.similarity_path, "w") as f:
            json.dump(payload, f, indent=2)
        return self.similarity_path
