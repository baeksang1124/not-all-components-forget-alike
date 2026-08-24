from __future__ import annotations

import os
from typing import List


DOMAIN_CONFIGS = [
    {
        "name": "Wiki",
        "label": "General English (WikiText-103)",
        "hf_path": "Salesforce/wikitext",
        "hf_name": "wikitext-103-raw-v1",
        "split": "train",
        "text_key": "text",
        "min_len": 200,
        "pretrain_included": True,
        "calibration_split": "validation",
        "eval_split": "validation",
        "heldout_split": "test",
        "concat_lines": True,
        "local_raw_globs": {
            "train": ["Wiki/wikitext-103-raw-v1/train-*.parquet"],
            "validation": ["Wiki/wikitext-103-raw-v1/validation-*.parquet"],
            "test": ["Wiki/wikitext-103-raw-v1/test-*.parquet"],
        },
        "local_loader": "parquet",
    },
    {
        "name": "Math",
        "label": "Math (OpenWebMath)",
        "hf_path": "open-web-math/open-web-math",
        "hf_name": None,
        "split": "train",
        "text_key": "text",
        "min_len": 150,
        "pretrain_included": True,
        "calibration_split": "train",
        "eval_split": "train",
        "concat_lines": False,
        "local_raw_globs": {
            "train": ["Math/data/train-*.parquet"],
        },
        "local_loader": "parquet",
    },
    {
        "name": "ArXiv",
        "label": "Scientific papers (ArXiv)",
        "hf_path": "scientific_papers",
        "hf_name": "arxiv",
        "split": "train",
        "text_key": "abstract",
        "min_len": 200,
        "pretrain_included": False,
        "calibration_split": "validation",
        "eval_split": "validation",
        "heldout_split": "test",
        "concat_lines": False,
        "local_raw_globs": {
            "train": ["ArXiv/extracted/arxiv-dataset/train.txt"],
            "validation": ["ArXiv/extracted/arxiv-dataset/val.txt"],
            "test": ["ArXiv/extracted/arxiv-dataset/test.txt"],
        },
        "local_loader": "json",
    },
    {
        "name": "Patent",
        "label": "Patent examination (USPTO Office Actions)",
        "hf_path": "pile-of-law/pile-of-law",
        "hf_name": "uspto_office_actions",
        "split": "train",
        "text_key": "text",
        "min_len": 200,
        "pretrain_included": False,
        "calibration_split": "train",
        "eval_split": "train",
        "concat_lines": False,
        "local_raw_globs": {
            "train": ["Patent/data/train.uspto_oab.jsonl.xz"],
            "validation": ["Patent/data/validation.uspto_oab.jsonl.xz"],
        },
        "local_loader": "json",
    },
    {
        "name": "PubMed",
        "label": "Biomedical abstracts (PubMed)",
        "hf_path": "uiyunkim-hub/pubmed-abstract",
        "hf_name": None,
        "split": "train",
        "text_key": "abstract",
        "min_len": 200,
        "pretrain_included": False,
        "calibration_split": "train",
        "eval_split": "train",
        "concat_lines": False,
        "local_raw_globs": {
            "train": ["PubMed/**/*.parquet"],
        },
        "local_loader": "parquet",
    },
    {
        "name": "Law",
        "label": "Case law (CourtListener Opinions)",
        "hf_path": "pile-of-law/pile-of-law",
        "hf_name": "courtlistener_opinions",
        "split": "train",
        "text_key": "text",
        "min_len": 200,
        "pretrain_included": False,
        "calibration_split": "train",
        "eval_split": "train",
        "concat_lines": False,
        "local_raw_globs": {
            "train": ["Law/data/train.courtlisteneropinions.*.jsonl.xz"],
            "validation": ["Law/data/validation.courtlisteneropinions.*.jsonl.xz"],
        },
        "local_loader": "json",
    },
]


def select_domain_configs(all_domains: List[dict]) -> List[dict]:
    raw = os.getenv("SMOLLM_DOMAIN_NAMES")
    if not raw:
        return list(all_domains)
    wanted = [part.strip() for part in raw.split(",") if part.strip()]
    by_name = {cfg["name"]: cfg for cfg in all_domains}
    selected = [by_name[name] for name in wanted if name in by_name]
    return selected or list(all_domains)
