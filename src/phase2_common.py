from __future__ import annotations

import json
import os
import random
import tempfile
from datetime import datetime
from typing import List, Optional

import numpy as np
import torch


def base_transformer(model):
    """Transparently strip LoRA(peft) wrapping and return the base transformer.

    Non-LoRA (plain HF) models are returned as-is, so structural access like
    `model.model.layers` behaves byte-exact identically to before. Only for a
    PeftModel do we call get_base_model() to return the inner transformers
    model (e.g. LlamaForCausalLM).
    """
    if hasattr(model, "peft_config") and hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_int_list(name: str, default: Optional[List[int]] = None) -> List[int]:
    raw = os.getenv(name)
    if raw is None:
        return list(default or [])
    values: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError:
            continue
    return values


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def resolve_cache_dir(preferred: str) -> str:
    candidate = os.path.abspath(os.path.expanduser(preferred))
    try:
        os.makedirs(candidate, exist_ok=True)
        probe_path = os.path.join(candidate, ".write_probe")
        with open(probe_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe_path)
        return candidate
    except OSError:
        pass

    fallback = os.path.join(
        tempfile.gettempdir(),
        f"{os.getenv('USER', 'user')}_smollm_hf_cache",
    )
    os.makedirs(fallback, exist_ok=True)
    print(f"[cache] fallback: {fallback}")
    return fallback


def save_json_atomic(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_", suffix=".json", dir=os.path.dirname(path)
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

