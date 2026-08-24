from __future__ import annotations

from collections import deque
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2_common import base_transformer
    from phase2_config import Config
else:
    from .phase2_common import base_transformer
    from .phase2_config import Config


class ActivationCapture:
    def __init__(
        self,
        model,
        layer_indices: List[int],
        entropy_bins: int = 50,
        dead_neuron_eps: float = 1e-3,
        compute_entropy: bool = False,
        compute_z_metrics: bool = False,
        track_dead_ratio: bool = False,
        entropy_feature_count: int = 64,
    ):
        self.layer_indices = set(layer_indices)
        self.layer_stats: Dict[int, Dict[str, float]] = {}
        self.layer_repr_vectors: Dict[int, torch.Tensor] = {}
        self._hooks = []
        self._model = model
        self._enabled = False
        self.entropy_bins = entropy_bins
        self.dead_neuron_eps = dead_neuron_eps
        self.compute_entropy = compute_entropy
        self.compute_z_metrics = compute_z_metrics
        self.track_dead_ratio = track_dead_ratio
        self.entropy_feature_count = max(int(entropy_feature_count), 1)

    def _make_hook(self, idx):
        def hook(module, input, output):
            if self._enabled:
                out = output
                if isinstance(out, (tuple, list)):
                    out = out[0] if out else None
                if isinstance(out, torch.Tensor):
                    act = out.detach()
                    pooled = act.float()
                    if pooled.ndim > 1:
                        pooled = pooled.mean(dim=tuple(range(pooled.ndim - 1)))
                    self.layer_repr_vectors[idx] = pooled.cpu()
                    metrics = compute_layer_metrics(
                        act,
                        bins=self.entropy_bins,
                        compute_entropy=self.compute_entropy,
                        compute_z_metrics=self.compute_z_metrics,
                        entropy_feature_count=self.entropy_feature_count,
                    )
                    if self.track_dead_ratio:
                        metrics["dead_ratio"] = float(
                            (act.abs() < self.dead_neuron_eps).float().mean().item()
                        )
                    else:
                        metrics["dead_ratio"] = None
                    self.layer_stats[idx] = metrics

        return hook

    def enable(self):
        if not self._hooks:
            for i, layer in enumerate(base_transformer(self._model).model.layers):
                if i in self.layer_indices:
                    h = layer.mlp.register_forward_hook(self._make_hook(i))
                    self._hooks.append(h)
        self._enabled = True
        self.layer_stats.clear()
        self.layer_repr_vectors.clear()

    def disable(self):
        self._enabled = False
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def get_and_clear(self):
        stats = dict(self.layer_stats)
        self.layer_stats.clear()
        return stats

    def get_repr_vectors_and_clear(self):
        vectors = dict(self.layer_repr_vectors)
        self.layer_repr_vectors.clear()
        return vectors

    def remove(self):
        self.disable()


class SingleLayerReprCapture:
    def __init__(self, model, layer_idx: int):
        self._model = model
        self.layer_idx = int(layer_idx)
        self.current_repr: Optional[torch.Tensor] = None
        self._hook = None

    def _make_hook(self):
        def hook(module, input, output):
            out = output
            if isinstance(out, (tuple, list)):
                out = out[0] if out else None
            if not isinstance(out, torch.Tensor):
                self.current_repr = None
                return
            pooled = out.float()
            if pooled.ndim > 1:
                pooled = pooled.mean(dim=tuple(range(pooled.ndim - 1)))
            self.current_repr = pooled

        return hook

    def enable(self):
        if self._hook is None:
            layer = base_transformer(self._model).model.layers[self.layer_idx].mlp
            self._hook = layer.register_forward_hook(self._make_hook())
        self.current_repr = None

    def clear(self):
        self.current_repr = None

    def get(self) -> Optional[torch.Tensor]:
        return self.current_repr

    def disable(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self.current_repr = None


def hoyer_sparsity(x: torch.Tensor) -> float:
    n = x.numel()
    if n <= 1:
        return 0.0
    l1 = x.abs().sum()
    l2 = x.pow(2).sum().sqrt()
    if l2 < 1e-12:
        return 1.0
    return float((n**0.5 - l1 / l2) / (n**0.5 - 1))


def histogram_entropy(
    x: torch.Tensor,
    bins: int = 50,
    feature_count: int = 64,
) -> float:
    d = x.shape[-1]
    sample_n = min(d, max(int(feature_count), 1))
    indices = torch.linspace(0, d - 1, sample_n, device=x.device).long()
    entropies = []
    for j in indices:
        col = x[:, j].float()
        col_min = float(col.min().item())
        col_max = float(col.max().item())
        if not np.isfinite(col_min) or not np.isfinite(col_max):
            continue
        if abs(col_max - col_min) < 1e-12:
            entropies.append(torch.tensor(0.0, device=x.device))
            continue
        counts = torch.histc(col, bins=bins, min=col_min, max=col_max)
        counts = counts + 1e-12
        p = counts / counts.sum()
        entropies.append(-torch.sum(p * torch.log(p)))
    if not entropies:
        return 0.0
    return float(torch.median(torch.stack(entropies)).item())


def compute_layer_metrics(
    act: torch.Tensor,
    bins: int = 50,
    compute_entropy: bool = False,
    compute_z_metrics: bool = False,
    entropy_feature_count: int = 64,
) -> Dict[str, float]:
    flat = act.reshape(-1, act.shape[-1]).float()
    raw_sparsity = hoyer_sparsity(flat.abs().mean(dim=0))
    act_mean = float(flat.mean().item())
    act_std = float(flat.std().item())
    raw_entropy = (
        histogram_entropy(flat, bins, feature_count=entropy_feature_count)
        if compute_entropy
        else float("nan")
    )
    z_sparsity = float("nan")
    z_entropy = float("nan")
    if compute_z_metrics:
        mu = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True).clamp(min=1e-8)
        flat_z = (flat - mu) / std
        z_sparsity = hoyer_sparsity(flat_z.abs().mean(dim=0))
        if compute_entropy:
            z_entropy = histogram_entropy(
                flat_z, bins, feature_count=entropy_feature_count
            )
        del flat_z, mu, std
    del flat
    return {
        "raw_sparsity": raw_sparsity,
        "raw_entropy": raw_entropy,
        "z_sparsity": z_sparsity,
        "z_entropy": z_entropy,
        "act_mean": act_mean,
        "act_std": act_std,
    }


class DynamicsTracker:
    MAX_HIST = 2000

    def __init__(self, num_layers: int, config: Config):
        self.num_layers = num_layers
        self.cfg = config
        self.layer_indices = list(range(num_layers))

        self.history: Dict[str, Dict[int, deque]] = {
            k: {i: deque(maxlen=self.MAX_HIST) for i in range(num_layers)}
            for k in ("raw_sparsity", "raw_entropy", "z_sparsity", "z_entropy")
        }
        self.vel_history: Dict[str, Dict[int, deque]] = {
            k: {i: deque(maxlen=self.MAX_HIST) for i in range(num_layers)}
            for k in ("raw_sparsity", "raw_entropy", "z_sparsity", "z_entropy")
        }
        self.steps: deque = deque(maxlen=self.MAX_HIST)

        self._cusum_mu: Dict[int, float] = {i: 0.0 for i in range(num_layers)}
        self._cusum_slack: Dict[int, float] = {i: 0.0 for i in range(num_layers)}
        self._cusum_threshold: Dict[int, float] = {i: 0.0 for i in range(num_layers)}
        self._cusum_S: Dict[int, float] = {i: 0.0 for i in range(num_layers)}
        self._cusum_ready: bool = False
        self._tau_init_buf: Dict[int, List[float]] = {i: [] for i in range(num_layers)}
        self._task_snapshot_updates: int = 0
        self._cusum_detection_start_update: int = 0
        self._cusum_candidate: Dict[int, Optional[int]] = {i: None for i in range(num_layers)}
        self._iqr_ref_window: Dict[int, Optional[List[float]]] = {
            i: None for i in range(num_layers)
        }

        self._iqr_score: Dict[int, float] = {i: 0.0 for i in range(num_layers)}
        self._iqr_decay: float = 0.9
        self.cusum_score_history: Dict[int, List[Tuple[int, float, Optional[float]]]] = {
            i: [] for i in range(num_layers)
        }
        self.iqr_score_history: Dict[int, List[Tuple[int, float, float]]] = {
            i: [] for i in range(num_layers)
        }

        self.t_collapse_cusum: Dict[int, Optional[int]] = {i: None for i in range(num_layers)}
        self.t_collapse_iqr: Dict[int, Optional[int]] = {i: None for i in range(num_layers)}
        self.t_collapse_cusum_by_task: Dict[int, Dict[int, int]] = {}
        self.t_collapse_iqr_by_task: Dict[int, Dict[int, int]] = {}
        self._kc_streak_count: Dict[int, int] = {i: 0 for i in range(num_layers)}
        self._kc_streak_start: Dict[int, Optional[int]] = {i: None for i in range(num_layers)}
        self._rolling_detection_start_update: int = 0
        self.rolling_plasticity_latest: Dict[int, Optional[float]] = {
            i: None for i in range(num_layers)
        }
        self.rolling_plasticity_history: Dict[int, deque] = {
            i: deque(maxlen=self.MAX_HIST) for i in range(num_layers)
        }
        self.detector_diagnostics_per_task: Dict[int, Dict[int, Dict[str, float]]] = {}

        self.t_forgetting: Dict[int, Dict[str, int]] = {}
        self.forgetting_baseline_per_task: Dict[int, Dict[str, float]] = {}
        self.domain_to_task_idx: Dict[str, int] = {}
        self._current_task_idx: int = -1
        self._task_start_step: int = 0
        self.ppl_history: List[Tuple[int, Dict[str, float]]] = []
        self._domain_boundary_ppl: Dict[str, float] = {}
        self._forgetting_streak_count: Dict[str, int] = {}
        self._forgetting_streak_start: Dict[str, Optional[int]] = {}

        self.plasticity_per_task: Dict[int, Dict[int, float]] = {}
        self.t_collapse_final: Dict[int, Optional[int]] = {i: None for i in range(num_layers)}
        self.t_degrade_final: Dict[int, Optional[int]] = {i: None for i in range(num_layers)}

        self.dead_neuron_eps: float = 1e-3
        self.dead_neuron_history: Dict[int, List[Tuple[int, float]]] = {
            i: [] for i in range(num_layers)
        }

    def start_task(self, global_step: int, task_idx: int):
        self._task_start_step = global_step
        self._current_task_idx = task_idx
        self.t_forgetting[task_idx] = {}
        self.t_collapse_cusum_by_task[task_idx] = {}
        self.t_collapse_iqr_by_task[task_idx] = {}
        baseline = {
            domain_name: float(ppl)
            for domain_name, ppl in self._domain_boundary_ppl.items()
            if self.domain_to_task_idx.get(domain_name, task_idx) < task_idx
        }
        self.forgetting_baseline_per_task[task_idx] = baseline
        self._forgetting_streak_count = {domain_name: 0 for domain_name in baseline}
        self._forgetting_streak_start = {domain_name: None for domain_name in baseline}

        for key in self.vel_history:
            for i in range(self.num_layers):
                self.vel_history[key][i].clear()
        self._cusum_ready = False
        self._tau_init_buf = {i: [] for i in range(self.num_layers)}
        self._task_snapshot_updates = 0
        self._cusum_detection_start_update = 0
        self._cusum_S = {i: 0.0 for i in range(self.num_layers)}
        self._cusum_candidate = {i: None for i in range(self.num_layers)}
        self._iqr_ref_window = {i: None for i in range(self.num_layers)}
        self._iqr_score = {i: 0.0 for i in range(self.num_layers)}
        self._kc_streak_count = {i: 0 for i in range(self.num_layers)}
        self._kc_streak_start = {i: None for i in range(self.num_layers)}
        self._rolling_detection_start_update = 0
        self.rolling_plasticity_latest = {i: None for i in range(self.num_layers)}

    def record_task_boundary_ppl(self, domain_name: str, ppl: float):
        if np.isfinite(ppl):
            self._domain_boundary_ppl[domain_name] = float(ppl)

    def update(self, layer_stats: Dict[int, Dict[str, float]], step: int, bins: int = 50):
        self.steps.append(step)
        self._task_snapshot_updates += 1
        prev_step = self.steps[-2] if len(self.steps) >= 2 else step
        dt = max(step - prev_step, 1)
        local_step = step - self._task_start_step
        collect_cusum_init = not self._cusum_ready
        cusum_detection_active = (
            self._cusum_ready
            and self._task_snapshot_updates >= self._cusum_detection_start_update
            and local_step >= self.cfg.cusum_min_detection_steps
        )

        for layer_idx, metrics in layer_stats.items():
            for key in self.history:
                val = metrics[key]
                self.history[key][layer_idx].append(val)
                hist = self.history[key][layer_idx]
                vel = (hist[-1] - hist[-2]) / dt if len(hist) >= 2 else 0.0
                self.vel_history[key][layer_idx].append(vel)

            dead_ratio = metrics.get("dead_ratio")
            if dead_ratio is not None and np.isfinite(dead_ratio):
                self.dead_neuron_history[layer_idx].append((step, float(dead_ratio)))

            sv_buf = self.vel_history["raw_sparsity"][layer_idx]
            if not sv_buf:
                continue
            sv = sv_buf[-1]

            w_pl = self.cfg.plasticity_window
            if len(sv_buf) >= w_pl * 2:
                tail = list(sv_buf)[-2 * w_pl:]
                early = float(np.mean(np.abs(tail[:w_pl])))
                late = float(np.mean(np.abs(tail[w_pl:])))
                ratio = late / (early + 1e-10)
                self.rolling_plasticity_latest[layer_idx] = ratio
                self.rolling_plasticity_history[layer_idx].append((step, ratio))
                rolling_ratio_updates = len(self.rolling_plasticity_history[layer_idx])
                rolling_detection_active = (
                    self._task_snapshot_updates >= self._rolling_detection_start_update
                    and rolling_ratio_updates >= self.cfg.rolling_min_ratio_updates
                )

                if not rolling_detection_active:
                    self._kc_streak_count[layer_idx] = 0
                    self._kc_streak_start[layer_idx] = None
                elif ratio < 0.3:
                    if self._kc_streak_count[layer_idx] == 0:
                        self._kc_streak_start[layer_idx] = step
                    self._kc_streak_count[layer_idx] += 1
                    if (
                        self._kc_streak_count[layer_idx] >= self.cfg.k_c_consecutive
                        and self.t_collapse_iqr[layer_idx] is None
                    ):
                        onset = self._kc_streak_start[layer_idx]
                        self.t_collapse_iqr[layer_idx] = int(onset) if onset is not None else int(step)
                    if self._kc_streak_count[layer_idx] >= self.cfg.k_c_consecutive:
                        onset = self._kc_streak_start[layer_idx]
                        task_idx = self._current_task_idx
                        if task_idx >= 0 and layer_idx not in self.t_collapse_iqr_by_task[task_idx]:
                            self.t_collapse_iqr_by_task[task_idx][layer_idx] = (
                                int(onset) if onset is not None else int(step)
                            )
                else:
                    self._kc_streak_count[layer_idx] = 0
                    self._kc_streak_start[layer_idx] = None

            if collect_cusum_init:
                self._tau_init_buf[layer_idx].append(sv)

            if cusum_detection_active and self.t_collapse_cusum[layer_idx] is None:
                mu = self._cusum_mu[layer_idx]
                slk = self._cusum_slack[layer_idx]
                thr = self._cusum_threshold[layer_idx]
                self._cusum_S[layer_idx] = max(0.0, self._cusum_S[layer_idx] + (mu - sv) - slk)
                if self._cusum_S[layer_idx] >= thr:
                    if self._cusum_candidate[layer_idx] is None:
                        self._cusum_candidate[layer_idx] = step
                        w = self.cfg.iqr_window
                        pre_candidate = list(sv_buf)[:-1]
                        self._iqr_ref_window[layer_idx] = pre_candidate[-w:]
                        task_idx = self._current_task_idx
                        self.detector_diagnostics_per_task.setdefault(task_idx, {})
                        self.detector_diagnostics_per_task[task_idx].setdefault(layer_idx, {})
                        self.detector_diagnostics_per_task[task_idx][layer_idx]["iqr_ref_window_size"] = int(
                            len(self._iqr_ref_window[layer_idx])
                        )

            if self._cusum_candidate[layer_idx] is not None and self.t_collapse_cusum[layer_idx] is None:
                ref_vels = self._iqr_ref_window.get(layer_idx) or []
                if len(ref_vels) < 5:
                    task_idx = self._current_task_idx
                    self.detector_diagnostics_per_task.setdefault(task_idx, {})
                    self.detector_diagnostics_per_task[task_idx].setdefault(layer_idx, {})
                    self.detector_diagnostics_per_task[task_idx][layer_idx]["iqr_ref_fallback"] = True
                    ref_vels = list(sv_buf)[:-1]
                if len(ref_vels) >= 5:
                    med = float(np.median(ref_vels))
                    q75 = float(np.percentile(ref_vels, 75))
                    q25 = float(np.percentile(ref_vels, 25))
                    iqr_val = q75 - q25
                    lower = med - self.cfg.iqr_k * iqr_val
                    if sv < lower:
                        self._iqr_score[layer_idx] += 1.0
                    else:
                        self._iqr_score[layer_idx] *= self._iqr_decay

                    if self._iqr_score[layer_idx] >= self.cfg.iqr_count_threshold:
                        self.t_collapse_cusum[layer_idx] = self._cusum_candidate[layer_idx]
                        task_idx = self._current_task_idx
                        if task_idx >= 0 and layer_idx not in self.t_collapse_cusum_by_task[task_idx]:
                            self.t_collapse_cusum_by_task[task_idx][layer_idx] = int(
                                self._cusum_candidate[layer_idx]
                            )

            cusum_thr = float(self._cusum_threshold[layer_idx]) if self._cusum_ready else None
            self.cusum_score_history[layer_idx].append((int(step), float(self._cusum_S[layer_idx]), cusum_thr))
            self.iqr_score_history[layer_idx].append(
                (int(step), float(self._iqr_score[layer_idx]), float(self.cfg.iqr_count_threshold))
            )

        if collect_cusum_init and local_step > self.cfg.tau_init_steps:
            min_init_count = min(len(buf) for buf in self._tau_init_buf.values())
            if min_init_count >= self.cfg.cusum_min_init_points:
                task_idx = self._current_task_idx
                self.detector_diagnostics_per_task.setdefault(task_idx, {})
                for li in range(self.num_layers):
                    buf = self._tau_init_buf[li]
                    if len(buf) < 3:
                        mu, std = 0.0, 1e-6
                    else:
                        mu = float(np.mean(buf))
                        std = float(np.std(buf))
                    n_init = int(len(buf))
                    slack = max(std * self.cfg.cusum_slack_multiplier, 1e-8)
                    thresh = max(std * self.cfg.cusum_threshold_multiplier, 1e-6)
                    self._cusum_mu[li] = mu
                    self._cusum_slack[li] = slack
                    self._cusum_threshold[li] = thresh
                    self.detector_diagnostics_per_task[task_idx][li] = {
                        "n_init": n_init,
                        "mu": mu,
                        "std": std,
                        "slack": slack,
                        "threshold": thresh,
                        "init_finalized_step": int(step),
                        "iqr_ref_window_size": 0,
                        "iqr_ref_fallback": False,
                    }
                self._cusum_ready = True
                self._cusum_detection_start_update = (
                    self._task_snapshot_updates + self.cfg.cusum_post_init_cooldown_updates
                )
                self._rolling_detection_start_update = max(
                    self._task_snapshot_updates + self.cfg.rolling_post_init_cooldown_updates,
                    (self.cfg.plasticity_window * 2) + self.cfg.rolling_post_init_cooldown_updates,
                )

    def update_ppl(self, step: int, ppl_dict: Dict[str, float]):
        self.ppl_history.append((step, ppl_dict))
        local_step = step - self._task_start_step
        task_idx = self._current_task_idx

        if local_step < self.cfg.forgetting_ignore_steps:
            return

        for domain_name in ppl_dict:
            domain_task_idx = self.domain_to_task_idx.get(domain_name)
            if domain_task_idx is None or domain_task_idx >= task_idx:
                continue
            if domain_name in self.t_forgetting.get(task_idx, {}):
                continue
            baseline = self.forgetting_baseline_per_task.get(task_idx, {}).get(domain_name)
            current = ppl_dict.get(domain_name)
            if baseline is None or current is None or not np.isfinite(current):
                continue
            abs_delta = float(current - baseline)
            rel_delta = float(abs_delta / max(abs(baseline), 1e-6))
            exceeds = (
                abs_delta >= self.cfg.forgetting_delta_abs
                and rel_delta >= self.cfg.forgetting_delta_rel
            )
            if exceeds:
                if self._forgetting_streak_count.get(domain_name, 0) == 0:
                    self._forgetting_streak_start[domain_name] = int(step)
                self._forgetting_streak_count[domain_name] = self._forgetting_streak_count.get(domain_name, 0) + 1
                if self._forgetting_streak_count[domain_name] >= self.cfg.forgetting_k_consecutive:
                    onset = self._forgetting_streak_start.get(domain_name)
                    self.t_forgetting[task_idx][domain_name] = int(onset) if onset is not None else int(step)
            else:
                self._forgetting_streak_count[domain_name] = 0
                self._forgetting_streak_start[domain_name] = None

    @property
    def t_collapse(self) -> Dict[int, Optional[int]]:
        return {li: self.t_collapse_iqr[li] for li in range(self.num_layers)}

    def plasticity_score(self) -> Dict[int, float]:
        w = self.cfg.plasticity_window
        scores = {}
        for li in range(self.num_layers):
            vels = list(self.vel_history["raw_sparsity"][li])
            if len(vels) < w * 2:
                scores[li] = float("nan")
                continue
            early = float(np.mean(np.abs(vels[:w])))
            late = float(np.mean(np.abs(vels[-w:])))
            scores[li] = late / (early + 1e-10)
        return scores

    def aggregated_plasticity_score(self) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        for li in range(self.num_layers):
            layer_scores = []
            for task_scores in self.plasticity_per_task.values():
                score = task_scores.get(li)
                if score is not None and not np.isnan(score):
                    layer_scores.append(float(score))
            scores[li] = min(layer_scores) if layer_scores else float("nan")
        return scores

    def detector_score_histories(self):
        cusum_hist = {
            str(li): [
                {
                    "step": int(step),
                    "score": float(score),
                    "threshold": (float(thr) if thr is not None else None),
                }
                for step, score, thr in self.cusum_score_history[li]
            ]
            for li in range(self.num_layers)
            if self.cusum_score_history[li]
        }
        iqr_hist = {
            str(li): [
                {
                    "step": int(step),
                    "score": float(score),
                    "threshold": float(thr),
                }
                for step, score, thr in self.iqr_score_history[li]
            ]
            for li in range(self.num_layers)
            if self.iqr_score_history[li]
        }
        return cusum_hist, iqr_hist

    def snapshot_plasticity(self, task_idx: int):
        scores = self.plasticity_score()
        self.plasticity_per_task[task_idx] = scores

        collapse_thr = 0.3
        degrade_thr = 0.6
        cur_step = int(self.steps[-1]) if self.steps else 0

        for li, score in scores.items():
            if np.isnan(score):
                continue
            if score < collapse_thr and self.t_collapse_final[li] is None:
                self.t_collapse_final[li] = cur_step
            if score < degrade_thr and self.t_degrade_final[li] is None:
                self.t_degrade_final[li] = cur_step
