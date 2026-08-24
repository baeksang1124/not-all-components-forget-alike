from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from phase2_data import load_calibration_set, load_eval_set
    from phase2_domains import DOMAIN_CONFIGS
else:
    raise RuntimeError("Run this script as a file, not as a package module.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract pooled hidden/output features from saved checkpoints.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--checkpoint-glob", default="")
    parser.add_argument("--domains", default="Wiki,Law,Math,Patent,ArXiv,PubMed")
    parser.add_argument("--layers", default="13,14,29,30,31")
    parser.add_argument("--split", choices=["eval", "calibration"], default="eval")
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=4)
    parser.add_argument("--out-dir", default="")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def resolve_checkpoints(run_dir: Path, args: argparse.Namespace) -> List[Path]:
    checkpoints = [Path(p) for p in args.checkpoint]
    if args.checkpoint_glob:
        checkpoints.extend(sorted(run_dir.glob(args.checkpoint_glob)))
    uniq = []
    seen = set()
    for path in checkpoints:
        path = path if path.is_absolute() else (run_dir / path)
        path = path.resolve()
        if path.exists() and path not in seen:
            uniq.append(path)
            seen.add(path)
    if not uniq:
        raise FileNotFoundError("No checkpoints resolved.")
    return uniq


def build_domain_map(names: List[str]) -> Dict[str, dict]:
    by_name = {cfg["name"]: cfg for cfg in DOMAIN_CONFIGS}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise KeyError(f"Unknown domains: {missing}")
    return {name: by_name[name] for name in names}


def mean_pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (hidden * mask).sum(dim=1) / denom


def mean_pool_logits(logits: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(logits.dtype)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (logits * mask).sum(dim=1) / denom


def load_model_and_tokenizer(model_name: str, cache_dir: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        cache_dir=cache_dir,
    ).to(device)
    return tokenizer, model


def load_fixed_loader(
    tokenizer,
    domain_cfg: dict,
    split: str,
    *,
    num_samples: int,
    max_length: int,
    min_token_ratio: float,
    cache_dir: str,
    raw_data_root: str,
    tokenizer_batch_size: int,
    batch_size: int,
) -> DataLoader:
    ds = (
        load_eval_set(
            tokenizer,
            domain_cfg,
            num_samples=num_samples,
            max_length=max_length,
            min_token_ratio=min_token_ratio,
            cache_dir=cache_dir,
            raw_data_root=raw_data_root,
            tokenizer_batch_size=tokenizer_batch_size,
        )
        if split == "eval"
        else load_calibration_set(
            tokenizer,
            domain_cfg,
            num_samples=num_samples,
            max_length=max_length,
            min_token_ratio=min_token_ratio,
            cache_dir=cache_dir,
            raw_data_root=raw_data_root,
            tokenizer_batch_size=tokenizer_batch_size,
        )
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def extract_for_checkpoint(
    *,
    checkpoint_path: Path,
    model,
    device: str,
    loaders: Dict[str, DataLoader],
    layers: List[int],
    max_batches: int,
) -> dict:
    payload = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()

    out = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_meta": {
            "step": payload.get("step"),
            "global_step": payload.get("global_step"),
            "task_name": payload.get("task_name"),
            "reason": payload.get("reason"),
        },
        "domains": {},
    }

    with torch.no_grad(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_available(),
    ):
        for domain_name, loader in loaders.items():
            domain_rows = []
            for batch_idx, batch in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                pooled_logits = mean_pool_logits(outputs.logits.float(), mask).cpu()
                row = {
                    "batch_idx": batch_idx,
                    "batch_size": int(ids.size(0)),
                    "pooled_logits": pooled_logits,
                    "pooled_hidden": {},
                }
                for layer in layers:
                    pooled = mean_pool_hidden(hidden_states[layer + 1].float(), mask).cpu()
                    row["pooled_hidden"][str(layer)] = pooled
                domain_rows.append(row)
            out["domains"][domain_name] = domain_rows
    model.train()
    return out


def save_payload(out_dir: Path, ckpt_data: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = ckpt_data["checkpoint_meta"]
    step = meta.get("global_step") or meta.get("step") or 0
    reason = meta.get("reason") or "unknown"
    out_path = out_dir / f"features_g{int(step):06d}_{reason}.pt"
    torch.save(ckpt_data, out_path)
    return out_path


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    results = load_json(run_dir / "results_multitask.json")
    cfg = results["config"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    domain_names = [part.strip() for part in args.domains.split(",") if part.strip()]
    layers = [int(part.strip()) for part in args.layers.split(",") if part.strip()]
    domain_map = build_domain_map(domain_names)
    checkpoints = resolve_checkpoints(run_dir, args)

    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_dir / "checkpoint_features"
    tokenizer, model = load_model_and_tokenizer(
        model_name=cfg["model_name"],
        cache_dir=cfg["cache_dir"],
        device=device,
    )

    loaders = {
        name: load_fixed_loader(
            tokenizer,
            domain_map[name],
            args.split,
            num_samples=args.num_samples,
            max_length=cfg["max_length"],
            min_token_ratio=cfg.get("min_token_ratio", 0.6),
            cache_dir=cfg["cache_dir"],
            raw_data_root=cfg["raw_data_root"],
            tokenizer_batch_size=cfg.get("tokenizer_batch_size", 32),
            batch_size=args.batch_size,
        )
        for name in domain_names
    }

    summary = {
        "run_dir": str(run_dir),
        "checkpoints": [],
        "domains": domain_names,
        "layers": layers,
        "split": args.split,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "outputs": [],
    }

    for checkpoint_path in checkpoints:
        ckpt_data = extract_for_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            device=device,
            loaders=loaders,
            layers=layers,
            max_batches=args.max_batches,
        )
        out_path = save_payload(out_dir, ckpt_data)
        summary["checkpoints"].append(ckpt_data["checkpoint_meta"])
        summary["outputs"].append(str(out_path))
        print(out_path)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_dir / "summary.json")


if __name__ == "__main__":
    main()
