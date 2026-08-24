"""Shared path and environment setup for the reproduction scripts.

All scripts in ``scripts/`` import this module instead of hard-coding paths, so
the code runs unmodified on any machine. Override any location with an
environment variable:

    CPT_EXPERIMENTS_DIR   where continual-pretraining runs are written/read
                          (checkpoints, phase2_dynamics.jsonl, results JSON)
    CPT_OUTPUT_DIR        where analysis scripts write their JSON output
    CPT_CACHE_DIR         HuggingFace datasets cache
    CPT_RAW_DATA_ROOT     raw per-domain corpora (see README, "Data")

Defaults place everything under the repository root, which is convenient for a
single-machine run but is usually worth overriding for the checkpoint-heavy
``CPT_EXPERIMENTS_DIR`` (a full 6-domain 360M run with boundary checkpoints is
roughly 10 GB).
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DEFAULT_DOMAINS = "Wiki,Law,Math,Patent,ArXiv,PubMed"


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


EXPERIMENTS_DIR = _env_path("CPT_EXPERIMENTS_DIR", REPO_ROOT / "experiments")
OUTPUT_DIR = _env_path("CPT_OUTPUT_DIR", REPO_ROOT / "outputs")
CACHE_DIR = _env_path("CPT_CACHE_DIR", REPO_ROOT / "data" / "hf_cache")
RAW_DATA_ROOT = _env_path("CPT_RAW_DATA_ROOT", REPO_ROOT / "data" / "raw")


def setup(domains: str = DEFAULT_DOMAINS):
    """Put ``src/`` on ``sys.path`` and populate the ``SMOLLM_*`` variables that
    the training/eval code reads. Returns ``(EXPERIMENTS_DIR, OUTPUT_DIR)``.

    Call this at the top of a script, before importing ``phase2_*`` modules.
    """
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    os.environ.setdefault("SMOLLM_DOMAIN_NAMES", domains)
    os.environ.setdefault("SMOLLM_CACHE_DIR", str(CACHE_DIR))
    os.environ.setdefault("SMOLLM_RAW_DATA_ROOT", str(RAW_DATA_ROOT))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return EXPERIMENTS_DIR, OUTPUT_DIR


def run_dir(pattern: str) -> Path:
    """Resolve a single run directory under ``CPT_EXPERIMENTS_DIR`` by glob.

    Raises a clear error rather than an IndexError when a run is missing, which
    is the common failure mode when the checkpoints have not been produced yet.
    """
    matches = sorted(EXPERIMENTS_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No run matching {pattern!r} under {EXPERIMENTS_DIR}. "
            "Set CPT_EXPERIMENTS_DIR, or run the corresponding script in "
            "scripts/train/ first."
        )
    return matches[0]
