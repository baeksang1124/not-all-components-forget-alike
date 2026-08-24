from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset


def _maybe_shuffle_streaming(dataset):
    """Applies reservoir shuffle to the streaming dataset when the SMOLLM_HF_SHUFFLE_SEED
    env var is set. For diagnosing 1.7B multi-seed determinism. No behavior change when
    unset (preserves existing results byte-exact)."""
    seed_env = os.environ.get("SMOLLM_HF_SHUFFLE_SEED", "").strip()
    if not seed_env:
        return dataset
    buf = int(os.environ.get("SMOLLM_HF_SHUFFLE_BUFFER", "10000"))
    return dataset.shuffle(seed=int(seed_env), buffer_size=buf)


def extract_text(example: dict, cfg: dict) -> str:
    raw = example.get(cfg["text_key"], "")
    if not raw and cfg.get("text_key") == "abstract":
        raw = example.get("abstract_text", "")
    if not raw and cfg.get("text_key") == "article":
        raw = example.get("article_text", "")
    raw = raw or ""
    if isinstance(raw, list):
        raw = " ".join(str(x) for x in raw if x)
    return str(raw).strip()


def partition_bucket(text: str, num_buckets: int = 100) -> int:
    digest = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()
    return int(digest[:8], 16) % num_buckets


def matches_partition(text: str, role: str) -> bool:
    bucket = partition_bucket(text)
    if role == "train":
        return bucket < 90
    if role == "calibration":
        return 90 <= bucket < 95
    if role == "heldout":
        return bucket >= 95
    return True


def _resolve_local_files(domain_cfg: dict, split_name: str, raw_data_root: str | None) -> list[str]:
    if not raw_data_root:
        return []
    split_globs = (domain_cfg.get("local_raw_globs") or {}).get(split_name, [])
    if not split_globs:
        return []
    root = Path(raw_data_root)
    matched: list[str] = []
    for pattern in split_globs:
        matched.extend(str(path) for path in sorted(root.glob(pattern)) if path.is_file())
    return matched


def _local_loader_name(domain_cfg: dict, files: list[str]) -> str | None:
    if not files:
        return None
    loader = domain_cfg.get("local_loader", "auto")
    if loader != "auto":
        return loader
    suffixes = "".join(Path(files[0]).suffixes)
    if ".parquet" in suffixes:
        return "parquet"
    if ".json" in suffixes or ".jsonl" in suffixes:
        return "json"
    return None


def _load_local_dataset(
    domain_cfg: dict,
    *,
    split_name: str,
    raw_data_root: str | None,
    streaming: bool,
    cache_dir: str,
):
    files = _resolve_local_files(domain_cfg, split_name, raw_data_root)
    loader_name = _local_loader_name(domain_cfg, files)
    if not files or loader_name is None:
        return None
    return load_dataset(
        loader_name,
        data_files=files,
        split="train",
        streaming=streaming,
        cache_dir=cache_dir,
    )


def tokenize_text_batch(
    tokenizer,
    texts: List[str],
    max_length: int,
    min_token_ratio: float,
) -> List[Tuple[Dict[str, torch.Tensor], int]]:
    if not texts:
        return []
    enc = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    min_tokens = max_length * min_token_ratio
    token_counts = enc["attention_mask"].sum(dim=1)
    out: List[Tuple[Dict[str, torch.Tensor], int]] = []
    for idx in range(enc["input_ids"].size(0)):
        actual = int(token_counts[idx].item())
        if actual < min_tokens:
            continue
        out.append(
            (
                {
                    "input_ids": enc["input_ids"][idx].clone(),
                    "attention_mask": enc["attention_mask"][idx].clone(),
                },
                actual,
            )
        )
    return out


class WikiTextConcatDataset(IterableDataset):
    def __init__(
        self,
        tokenizer,
        split: str = "train",
        max_length: int = 256,
        max_tokens: int = 5_000_000,
        cache_dir: str = "./hf_cache",
        raw_data_root: str | None = None,
        tokenizer_batch_size: int = 32,
    ):
        self.tokenizer = tokenizer
        self.split = split
        self.max_length = max_length
        self.max_tokens = max_tokens
        self.cache_dir = cache_dir
        self.raw_data_root = raw_data_root
        self.tokenizer_batch_size = max(int(tokenizer_batch_size), 1)

    def __iter__(self):
        local_cfg = {
            "local_raw_globs": {
                "train": ["Wiki/wikitext-103-raw-v1/train-*.parquet"],
                "validation": ["Wiki/wikitext-103-raw-v1/validation-*.parquet"],
                "test": ["Wiki/wikitext-103-raw-v1/test-*.parquet"],
            },
            "local_loader": "parquet",
        }
        dataset = _load_local_dataset(
            local_cfg,
            split_name=self.split,
            raw_data_root=self.raw_data_root,
            streaming=True,
            cache_dir=self.cache_dir,
        )
        if dataset is None:
            dataset = load_dataset(
                "Salesforce/wikitext",
                "wikitext-103-raw-v1",
                split=self.split,
                streaming=True,
                cache_dir=self.cache_dir,
            )
        dataset = _maybe_shuffle_streaming(dataset)
        tokens_seen = 0
        buffer = ""
        pending_texts: List[str] = []

        def flush_pending():
            nonlocal tokens_seen, pending_texts
            for sample, actual in tokenize_text_batch(
                self.tokenizer,
                pending_texts,
                self.max_length,
                0.6,
            ):
                if tokens_seen >= self.max_tokens:
                    return
                tokens_seen += actual
                yield sample
            pending_texts = []

        for example in dataset:
            if tokens_seen >= self.max_tokens:
                break
            line = example.get("text", "").strip()
            if not line:
                if len(buffer) >= 200:
                    pending_texts.append(buffer)
                    if len(pending_texts) >= self.tokenizer_batch_size:
                        yield from flush_pending()
                buffer = ""
            else:
                buffer = (buffer + " " + line).strip()

        if buffer and len(buffer) >= 200 and tokens_seen < self.max_tokens:
            pending_texts.append(buffer)
        if pending_texts and tokens_seen < self.max_tokens:
            yield from flush_pending()


class StreamingDomainDataset(IterableDataset):
    def __init__(
        self,
        tokenizer,
        domain_cfg: dict,
        max_length: int = 256,
        max_tokens: int = 5_000_000,
        min_token_ratio: float = 0.6,
        cache_dir: str = "./hf_cache",
        raw_data_root: str | None = None,
        partition_role: str = "train",
        tokenizer_batch_size: int = 32,
    ):
        self.tokenizer = tokenizer
        self.cfg = domain_cfg
        self.max_length = max_length
        self.max_tokens = max_tokens
        self.min_token_ratio = min_token_ratio
        self.cache_dir = cache_dir
        self.raw_data_root = raw_data_root
        self.partition_role = partition_role
        self.tokenizer_batch_size = max(int(tokenizer_batch_size), 1)

    def __iter__(self):
        cfg = self.cfg
        if cfg.get("concat_lines"):
            yield from WikiTextConcatDataset(
                self.tokenizer,
                cfg["split"],
                self.max_length,
                self.max_tokens,
                self.cache_dir,
                raw_data_root=self.raw_data_root,
                tokenizer_batch_size=self.tokenizer_batch_size,
            )
            return

        tokens_seen = 0
        passes = 0
        max_passes = 5

        while tokens_seen < self.max_tokens and passes < max_passes:
            dataset = _load_local_dataset(
                cfg,
                split_name=cfg["split"],
                raw_data_root=self.raw_data_root,
                streaming=True,
                cache_dir=self.cache_dir,
            )
            if dataset is None:
                kwargs = dict(
                    split=cfg["split"],
                    streaming=True,
                    trust_remote_code=True,
                    cache_dir=self.cache_dir,
                )
                if cfg["hf_name"]:
                    kwargs["name"] = cfg["hf_name"]
                dataset = load_dataset(cfg["hf_path"], **kwargs)
            dataset = _maybe_shuffle_streaming(dataset)
            passes += 1
            local_yielded = 0
            had_iter_error = False
            dataset_iter = iter(dataset)
            pending_texts: List[str] = []

            def flush_pending():
                nonlocal tokens_seen, local_yielded, pending_texts
                for sample, actual in tokenize_text_batch(
                    self.tokenizer,
                    pending_texts,
                    self.max_length,
                    self.min_token_ratio,
                ):
                    if tokens_seen >= self.max_tokens:
                        return
                    tokens_seen += actual
                    local_yielded += 1
                    yield sample
                pending_texts = []

            while True:
                try:
                    example = next(dataset_iter)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"[StreamingDomainDataset] iterator error: {e}")
                    had_iter_error = True
                    break
                if tokens_seen >= self.max_tokens:
                    return
                try:
                    text = extract_text(example, cfg)
                except Exception:
                    continue
                if len(text) < cfg["min_len"]:
                    continue
                if not matches_partition(text, self.partition_role):
                    continue
                pending_texts.append(text)
                if len(pending_texts) >= self.tokenizer_batch_size:
                    yield from flush_pending()
            if pending_texts and tokens_seen < self.max_tokens:
                yield from flush_pending()
            if local_yielded == 0 and not had_iter_error:
                break


class PreloadedDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def load_partition_set(
    tokenizer,
    domain_cfg: dict,
    role: str,
    num_samples: int = 300,
    max_length: int = 256,
    min_token_ratio: float = 0.6,
    cache_dir: str = "./hf_cache",
    raw_data_root: str | None = None,
    tokenizer_batch_size: int = 32,
) -> PreloadedDataset:
    cfg = domain_cfg
    samples = []
    split_key = "eval_split" if role == "heldout" else "calibration_split"

    if cfg.get("concat_lines"):
        split_name = cfg.get(split_key, cfg.get("eval_split", "validation"))
        ds = WikiTextConcatDataset(
            tokenizer,
            split_name,
            max_length,
            max_tokens=num_samples * max_length * 2,
            cache_dir=cache_dir,
            raw_data_root=raw_data_root,
            tokenizer_batch_size=tokenizer_batch_size,
        )
        for item in ds:
            if len(samples) >= num_samples:
                break
            samples.append(item)
        return PreloadedDataset(samples)

    requested_split = cfg.get(split_key, cfg.get("eval_split", "train"))
    effective_split = requested_split
    dataset = _load_local_dataset(
        cfg,
        split_name=requested_split,
        raw_data_root=raw_data_root,
        streaming=True,
        cache_dir=cache_dir,
    )
    if dataset is None:
        kwargs = dict(
            split=requested_split,
            streaming=True,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )
        if cfg["hf_name"]:
            kwargs["name"] = cfg["hf_name"]

        try:
            dataset = load_dataset(cfg["hf_path"], **kwargs)
        except Exception:
            kwargs["split"] = "train"
            effective_split = "train"
            dataset = load_dataset(cfg["hf_path"], **kwargs)

    pending_texts: List[str] = []

    def flush_pending():
        nonlocal pending_texts, samples
        for sample, _ in tokenize_text_batch(
            tokenizer,
            pending_texts,
            max_length,
            min_token_ratio,
        ):
            if len(samples) >= num_samples:
                return
            samples.append(sample)
        pending_texts = []

    for example in dataset:
        if len(samples) >= num_samples:
            break
        text = extract_text(example, cfg)
        if len(text) < cfg["min_len"]:
            continue
        if effective_split == "train" and not matches_partition(text, role):
            continue
        pending_texts.append(text)
        if len(pending_texts) >= tokenizer_batch_size:
            flush_pending()

    if pending_texts and len(samples) < num_samples:
        flush_pending()

    return PreloadedDataset(samples)


def load_eval_set(
    tokenizer,
    domain_cfg: dict,
    num_samples: int = 300,
    max_length: int = 256,
    min_token_ratio: float = 0.6,
    cache_dir: str = "./hf_cache",
    raw_data_root: str | None = None,
    tokenizer_batch_size: int = 32,
) -> PreloadedDataset:
    return load_partition_set(
        tokenizer,
        domain_cfg,
        role="heldout",
        num_samples=num_samples,
        max_length=max_length,
        min_token_ratio=min_token_ratio,
        cache_dir=cache_dir,
        raw_data_root=raw_data_root,
        tokenizer_batch_size=tokenizer_batch_size,
    )


def load_calibration_set(
    tokenizer,
    domain_cfg: dict,
    num_samples: int = 128,
    max_length: int = 256,
    min_token_ratio: float = 0.6,
    cache_dir: str = "./hf_cache",
    raw_data_root: str | None = None,
    tokenizer_batch_size: int = 32,
) -> PreloadedDataset:
    return load_partition_set(
        tokenizer,
        domain_cfg,
        role="calibration",
        num_samples=num_samples,
        max_length=max_length,
        min_token_ratio=min_token_ratio,
        cache_dir=cache_dir,
        raw_data_root=raw_data_root,
        tokenizer_batch_size=tokenizer_batch_size,
    )
