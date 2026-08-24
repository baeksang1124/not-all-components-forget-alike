from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2_common import base_transformer
    from phase2_config import Config
    from phase2_data import StreamingDomainDataset, WikiTextConcatDataset
    from phase2_eval import eval_all_domains, select_training_eval_loaders
    from phase2_tracking import ActivationCapture, DynamicsTracker, SingleLayerReprCapture
else:
    from .phase2_common import base_transformer
    from .phase2_config import Config
    from .phase2_data import StreamingDomainDataset, WikiTextConcatDataset
    from .phase2_eval import eval_all_domains, select_training_eval_loaders
    from .phase2_tracking import ActivationCapture, DynamicsTracker, SingleLayerReprCapture


def cosine_distance(vec_a: torch.Tensor, vec_b: torch.Tensor) -> torch.Tensor:
    vec_a = vec_a.float()
    vec_b = vec_b.float().to(vec_a.device)
    return 1.0 - torch.nn.functional.cosine_similarity(
        vec_a.unsqueeze(0), vec_b.unsqueeze(0), dim=1, eps=1e-8
    ).squeeze(0)


def prune_checkpoints(output_dir: str, task_name: str, keep_last: int = 2) -> None:
    pattern = os.path.join(output_dir, f"ckpt_{task_name}_*.pt")
    paths = sorted(
        glob.glob(pattern),
        key=lambda path: (
            int(os.path.splitext(path)[0].split("_")[-1]),
            os.path.basename(path),
        ),
    )
    for old_path in paths[:-keep_last]:
        try:
            os.remove(old_path)
        except OSError:
            pass


def save_checkpoint(
    model,
    output_dir: str,
    task_name: str,
    local_step: int,
    global_step: int,
    reason: str,
) -> str:
    safe_reason = reason.replace(" ", "_")
    ckpt = os.path.join(output_dir, f"ckpt_{task_name}_{safe_reason}_{local_step}.pt")
    torch.save(
        {
            "step": local_step,
            "global_step": global_step,
            "task_name": task_name,
            "reason": reason,
            "model": model.state_dict(),
        },
        ckpt,
    )
    return ckpt


def layer_mlp_parameters(model, layer_idx: int) -> List[torch.nn.Parameter]:
    return [
        p for p in base_transformer(model).model.layers[layer_idx].mlp.parameters()
        if p.requires_grad
    ]


def collect_layer_dynamics(model, optimizer, layer_indices: List[int]):
    grad_norms: Dict[int, Optional[float]] = {}
    update_norms: Dict[int, Optional[float]] = {}
    optimizer_state_norms: Dict[int, Dict[str, Optional[float]]] = {}
    lr = None
    for group in optimizer.param_groups:
        if "lr" in group:
            lr = float(group["lr"])
            break
    for layer_idx in layer_indices:
        params = layer_mlp_parameters(model, layer_idx)
        grad_sq = 0.0
        update_sq = 0.0
        exp_avg_sq = 0.0
        exp_avg2_sq = 0.0
        touched = 0
        for param in params:
            if param.grad is not None:
                grad_sq += float(param.grad.detach().float().norm().item()) ** 2
            state = optimizer.state.get(param)
            if state:
                touched += 1
                if "exp_avg" in state and torch.is_tensor(state["exp_avg"]):
                    exp_avg_tensor = state["exp_avg"].detach().float()
                    exp_avg_sq += float(exp_avg_tensor.norm().item()) ** 2
                    if lr is not None:
                        update_sq += float((lr * exp_avg_tensor).norm().item()) ** 2
                if "exp_avg_sq" in state and torch.is_tensor(state["exp_avg_sq"]):
                    exp_avg2_sq += float(state["exp_avg_sq"].detach().float().norm().item()) ** 2
        grad_norm = grad_sq ** 0.5 if grad_sq > 0.0 else 0.0
        grad_norms[layer_idx] = grad_norm
        update_norms[layer_idx] = update_sq ** 0.5 if update_sq > 0.0 else 0.0
        optimizer_state_norms[layer_idx] = {
            "touched_param_count": touched,
            "exp_avg_norm": exp_avg_sq ** 0.5 if exp_avg_sq > 0.0 else 0.0,
            "exp_avg_sq_norm": exp_avg2_sq ** 0.5 if exp_avg2_sq > 0.0 else 0.0,
        }
    return grad_norms, update_norms, optimizer_state_norms


def train_one_task(
    model,
    domain_cfg: dict,
    tokenizer,
    eval_loaders: Dict[str, DataLoader],
    config: Config,
    tracker: DynamicsTracker,
    act_cap: ActivationCapture,
    global_step_offset: int = 0,
    task_idx: int = 0,
    phase2_logger=None,
) -> Tuple[dict, int]:
    steps = config.train_tokens_per_task // (config.batch_size * config.max_length)
    optimizer_steps = (steps + config.gradient_accumulation - 1) // config.gradient_accumulation

    if domain_cfg.get("concat_lines"):
        dataset = WikiTextConcatDataset(
            tokenizer,
            domain_cfg["split"],
            config.max_length,
            config.train_tokens_per_task,
            config.cache_dir,
            raw_data_root=config.raw_data_root,
            tokenizer_batch_size=config.tokenizer_batch_size,
        )
    else:
        dataset = StreamingDomainDataset(
            tokenizer,
            domain_cfg,
            config.max_length,
            config.train_tokens_per_task,
            config.min_token_ratio,
            config.cache_dir,
            raw_data_root=config.raw_data_root,
            partition_role="train",
            tokenizer_batch_size=config.tokenizer_batch_size,
        )
    # Option A fix (2026-05-21): added seed-dependent generator (addresses 1.7B determinism issue)
    _loader_gen = torch.Generator()
    _loader_gen.manual_seed(int(config.seed) * 1000 + int(task_idx))
    loader = DataLoader(
        dataset, batch_size=config.batch_size, num_workers=0, generator=_loader_gen
    )

    freeze_pattern = os.environ.get("SMOLLM_FREEZE_PATTERN", "")
    freeze_after_step = int(os.environ.get("SMOLLM_FREEZE_AFTER_STEP", "0"))

    # === EWC (Wiki-anchored, gated by env vars) ===
    # Activation condition: SMOLLM_EWC_LAMBDA > 0 AND both fisher/anchor paths set AND task_idx >= SMOLLM_EWC_MIN_TASK_IDX
    # default: all env vars unset → EWC OFF, existing behavior preserved.
    ewc_lambda = float(os.environ.get("SMOLLM_EWC_LAMBDA", "0.0"))
    ewc_fisher_path = os.environ.get("SMOLLM_EWC_FISHER_PATH", "").strip()
    ewc_anchor_path = os.environ.get("SMOLLM_EWC_ANCHOR_PATH", "").strip()
    ewc_target_pattern = os.environ.get("SMOLLM_EWC_TARGET_PATTERN", "").strip()
    ewc_min_task_idx = int(os.environ.get("SMOLLM_EWC_MIN_TASK_IDX", "1"))

    ewc_active = (
        ewc_lambda > 0.0
        and ewc_fisher_path
        and ewc_anchor_path
        and task_idx >= ewc_min_task_idx
    )
    ewc_targets: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
    if ewc_active:
        import re as _ewc_re
        print(f"[ewc] loading anchor: {ewc_anchor_path}", flush=True)
        anchor_payload = torch.load(ewc_anchor_path, map_location=config.device)
        anchor_dict = anchor_payload.get("model", anchor_payload) if isinstance(anchor_payload, dict) else anchor_payload
        print(f"[ewc] loading fisher: {ewc_fisher_path}", flush=True)
        fisher_payload = torch.load(ewc_fisher_path, map_location=config.device)
        fisher_dict = fisher_payload.get("fisher", fisher_payload) if isinstance(fisher_payload, dict) else fisher_payload

        if ewc_target_pattern:
            _ewc_pat = _ewc_re.compile(ewc_target_pattern)
            match_names = [n for n in fisher_dict if _ewc_pat.search(n)]
        else:
            match_names = list(fisher_dict.keys())

        ewc_targets = {}
        n_target_params = 0
        for _name in match_names:
            if _name in anchor_dict:
                ewc_targets[_name] = (
                    fisher_dict[_name].to(config.device),
                    anchor_dict[_name].to(config.device),
                )
                n_target_params += fisher_dict[_name].numel()
        print(
            f"[ewc] λ={ewc_lambda}  tensors={len(ewc_targets)}  params={n_target_params:,}  "
            f"target_pattern={ewc_target_pattern!r}  task_idx={task_idx} >= min_task_idx={ewc_min_task_idx}",
            flush=True,
        )
        del anchor_payload, fisher_payload, anchor_dict, fisher_dict
        torch.cuda.empty_cache()
    elif ewc_lambda > 0.0 and task_idx < ewc_min_task_idx:
        print(
            f"[ewc] λ={ewc_lambda} configured but task_idx={task_idx} < min_task_idx={ewc_min_task_idx} → EWC OFF for this task",
            flush=True,
        )

    if freeze_pattern:
        import re
        pat = re.compile(freeze_pattern)
        should_freeze = (freeze_after_step <= 0 or global_step_offset >= freeze_after_step)

        frozen_count = 0
        unfrozen_count = 0
        for name, param in model.named_parameters():
            if pat.search(name):
                if should_freeze and param.requires_grad:
                    param.requires_grad = False
                    frozen_count += 1
                elif not should_freeze and not param.requires_grad:
                    param.requires_grad = True
                    unfrozen_count += 1
        if frozen_count > 0:
            print(f"[freeze] pattern={freeze_pattern!r} frozen={frozen_count} params (global_step_offset={global_step_offset} >= {freeze_after_step})")
        elif unfrozen_count > 0:
            print(f"[freeze] pattern={freeze_pattern!r} unfrozen={unfrozen_count} params (global_step_offset={global_step_offset} < {freeze_after_step})")
        elif should_freeze:
            print(f"[freeze] pattern={freeze_pattern!r} already frozen (global_step_offset={global_step_offset})")
        else:
            print(f"[freeze] pattern={freeze_pattern!r} V/O trainable (global_step_offset={global_step_offset} < {freeze_after_step})")

    # === Per-parameter gradient mask (env-gated, default OFF — preserves existing byte-exact behavior) ===
    # SMOLLM_GRAD_MASK_PATH: {param_name: bool tensor} .pt (True=update allowed, False=frozen).
    # Dowser-style sparse finetuning: θ* = θ − λ(M ⊙ ∂L/∂θ) — implemented via a per-param hook.
    # NB: AdamW weight_decay(1e-4) is applied regardless of the mask (same condition across all arms, fair comparison).
    grad_mask_path = os.environ.get("SMOLLM_GRAD_MASK_PATH", "").strip()
    if grad_mask_path and not getattr(model, "_grad_mask_registered", False):
        _masks = torch.load(grad_mask_path, map_location="cpu")
        _n_frozen = 0
        _n_tensors = 0
        for _name, _param in model.named_parameters():
            if _name in _masks:
                _m = _masks[_name].to(device=_param.device)
                _param.register_hook(lambda g, m=_m: g * m)
                _n_frozen += int((~_m).sum())
                _n_tensors += 1
        model._grad_mask_registered = True
        print(f"[gradmask] {grad_mask_path}  tensors={_n_tensors}  frozen_params={_n_frozen:,}", flush=True)
        del _masks

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(config.warmup_steps, optimizer_steps),
        num_training_steps=max(optimizer_steps, 1),
    )

    tracker.start_task(global_step_offset, task_idx)
    model.train()
    log = {"loss": [], "ppl_per_eval": [], "domain": domain_cfg["name"]}

    name = domain_cfg["name"]
    label = domain_cfg["label"]
    print(f"\n{'='*65}")
    print(f"  Task: {label}  ({steps} steps)")
    print(f"{'='*65}")

    pbar = tqdm(total=steps, desc=name, disable=not sys.stderr.isatty())
    local_step = 0
    accum_loss = 0.0
    accum_count = 0
    repr_capture: Optional[SingleLayerReprCapture] = None
    repr_reference: Optional[torch.Tensor] = None
    repr_task_match = (
        not config.repr_stab_task_indices
        or task_idx in config.repr_stab_task_indices
    )
    if config.repr_stab_enabled:
        repr_capture = SingleLayerReprCapture(model, config.repr_stab_layer)
        repr_capture.enable()
        if task_idx >= config.repr_stab_min_task_idx and repr_task_match:
            print(
                f"  [repr-stab] layer=L{config.repr_stab_layer} "
                f"lambda={config.repr_stab_lambda} "
                f"active_local_steps={config.repr_stab_active_local_steps}"
            )

    for batch in loader:
        if local_step >= steps:
            break

        ids = batch["input_ids"].to(config.device)
        mask = batch["attention_mask"].to(config.device)
        labels = ids.masked_fill(mask == 0, -100)

        if repr_capture is not None:
            repr_capture.clear()
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_available(),
        ):
            out = model(input_ids=ids, attention_mask=mask, labels=labels)

        loss_value = out.loss
        repr_stab_active = (
            repr_capture is not None
            and task_idx >= config.repr_stab_min_task_idx
            and repr_task_match
            and local_step <= config.repr_stab_active_local_steps
            and config.repr_stab_lambda > 0.0
        )
        if repr_stab_active:
            current_repr = repr_capture.get()
            if current_repr is not None:
                if repr_reference is None and local_step == 0:
                    repr_reference = current_repr.detach().cpu()
                if repr_reference is not None:
                    repr_penalty = cosine_distance(current_repr, repr_reference)
                    loss_value = loss_value + (config.repr_stab_lambda * repr_penalty)

        if ewc_active and ewc_targets:
            ewc_penalty_value = torch.zeros((), device=config.device, dtype=torch.float32)
            for _n, _p in model.named_parameters():
                if _n in ewc_targets:
                    _f, _a = ewc_targets[_n]
                    ewc_penalty_value = ewc_penalty_value + (_f * (_p - _a) ** 2).sum()
            loss_value = loss_value + (ewc_lambda / 2.0) * ewc_penalty_value

        loss = loss_value / config.gradient_accumulation
        loss.backward()
        accum_loss += loss.item() * config.gradient_accumulation
        accum_count += 1

        should_step = (
            (local_step + 1) % config.gradient_accumulation == 0
            or (local_step + 1) == steps
        )
        if should_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            log["loss"].append(accum_loss / max(accum_count, 1))
            accum_loss = 0.0
            accum_count = 0

        if local_step % config.snapshot_every == 0:
            act_cap.enable()
            with torch.no_grad():
                _ = model(input_ids=ids[:1], attention_mask=mask[:1])
            act_cap.disable()
            acts = act_cap.get_and_clear()
            repr_vectors = act_cap.get_repr_vectors_and_clear()
            tracker.update(acts, global_step_offset + local_step, bins=config.entropy_bins)
            if phase2_logger is not None:
                if phase2_logger.should_log_repr(task_idx=task_idx, local_step=local_step):
                    phase2_logger.log_repr(
                        global_step=global_step_offset + local_step,
                        task_idx=task_idx,
                        local_step=local_step,
                        layer_states=repr_vectors,
                    )
                if phase2_logger.should_log_dynamics(task_idx=task_idx, local_step=local_step):
                    grad_norms, update_norms, optimizer_state_norms = collect_layer_dynamics(
                        model, optimizer, phase2_logger.target_layers
                    )
                    phase2_logger.log_dynamics(
                        global_step=global_step_offset + local_step,
                        task_idx=task_idx,
                        local_step=local_step,
                        grad_norms=grad_norms,
                        update_norms=update_norms,
                        optimizer_state_norms=optimizer_state_norms,
                    )

        if local_step % config.eval_every == 0 and local_step > 0:
            train_eval_loaders = select_training_eval_loaders(
                eval_loaders,
                tracker,
                task_idx,
                include_current=True,
                include_future=config.training_eval_include_future_domains,
            )
            ppl_dict = eval_all_domains(
                model,
                train_eval_loaders,
                config.device,
                max_batches=config.eval_max_batches,
            )
            log["ppl_per_eval"].append(
                {
                    "local_step": local_step,
                    "global_step": global_step_offset + local_step,
                    "ppl": ppl_dict,
                }
            )
            tracker.update_ppl(global_step_offset + local_step, ppl_dict)

            loss_val = log["loss"][-1] if log["loss"] else float("nan")
            ppl_str = "  ".join(f"{k}={v:.1f}" for k, v in ppl_dict.items())
            cur_tf = tracker.t_forgetting.get(task_idx, {})
            t_f_flag = "  ←t_F" if any(
                cur_tf.get(d) == global_step_offset + local_step for d in ppl_dict
            ) else ""
            pbar.set_postfix_str(f"loss={loss_val:.3f}  {ppl_str}")
            print(
                f"\n  [g={global_step_offset+local_step:5d}] "
                f"loss={loss_val:.4f}  {ppl_str}{t_f_flag}"
            )

        if (
            config.checkpoint_mode != "none"
            and local_step % config.save_every == 0
            and local_step > 0
        ):
            ckpt = save_checkpoint(
                model,
                output_dir=config.output_dir,
                task_name=name,
                local_step=local_step,
                global_step=global_step_offset + local_step,
                reason="periodic",
            )
            print(f"  💾 {ckpt}")
            if config.checkpoint_mode == "limited":
                prune_checkpoints(config.output_dir, name, keep_last=config.checkpoint_keep_last)

        if config.checkpoint_mode != "none":
            should_save_selected = (
                local_step in (config.checkpoint_local_steps or [])
                or (global_step_offset + local_step) in (config.checkpoint_global_steps or [])
            )
            if should_save_selected and not (
                config.save_every > 0 and local_step % config.save_every == 0 and local_step > 0
            ):
                ckpt = save_checkpoint(
                    model,
                    output_dir=config.output_dir,
                    task_name=name,
                    local_step=local_step,
                    global_step=global_step_offset + local_step,
                    reason="selected_step",
                )
                print(f"  💾 {ckpt}  [selected]")
                if config.checkpoint_mode == "limited":
                    prune_checkpoints(config.output_dir, name, keep_last=config.checkpoint_keep_last)

        local_step += 1
        pbar.update(1)

    if accum_count > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        log["loss"].append(accum_loss / max(accum_count, 1))

    if repr_capture is not None:
        repr_capture.disable()

    pbar.close()
    tracker.snapshot_plasticity(task_idx)
    return log, global_step_offset + local_step
