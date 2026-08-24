#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="$REPO_ROOT/src/phase2_main.py"
CACHE_DIR="${CPT_CACHE_DIR:-$REPO_ROOT/data/hf_cache}"
RAW_DIR="${CPT_RAW_DATA_ROOT:-$REPO_ROOT/data/raw}"
LOG_DIR="$REPO_ROOT/logs"
EXP_DIR="${CPT_EXPERIMENTS_DIR:-$REPO_ROOT/experiments}"

ORDER="${1:-Wiki,ECHR,ArXiv,Patent,Math,Law}"
GPU="${2:-0}"
RUN_TAG="${3:-stress_layers11}"
LAYERS="${4:-4,12,13,14,15,16,25,26,27,28,29}"
TIMESTAMP="$(date +%Y-%m-%d_%H%M%S)"
RUN_NAME="${RUN_TAG}_${TIMESTAMP}"
OUTPUT_DIR="$EXP_DIR/$RUN_NAME"
LOG_PATH="$LOG_DIR/$RUN_NAME.log"

mkdir -p "$LOG_DIR" "$EXP_DIR" "$OUTPUT_DIR"

echo "[phase2] run_name=$RUN_NAME"
echo "[phase2] gpu=$GPU"
echo "[phase2] order=$ORDER"
echo "[phase2] layers=$LAYERS"
echo "[phase2] output_dir=$OUTPUT_DIR"
echo "[phase2] log_path=$LOG_PATH"

env \
  PYTHONUNBUFFERED=1 \
  HF_HOME="$CACHE_DIR" \
  HF_DATASETS_CACHE="$CACHE_DIR/datasets" \
  HUGGINGFACE_HUB_CACHE="$CACHE_DIR/hub" \
  HF_MODULES_CACHE="$CACHE_DIR/modules" \
  SMOLLM_OUTPUT_DIR="$OUTPUT_DIR" \
  SMOLLM_DOMAIN_NAMES="$ORDER" \
  SMOLLM_PHASE2_LOGGING_ENABLED=1 \
  SMOLLM_PHASE2_TARGET_LAYERS="$LAYERS" \
  SMOLLM_CKPT_MODE=none \
  SMOLLM_CACHE_DIR="$CACHE_DIR" \
  SMOLLM_RAW_DATA_ROOT="$RAW_DIR" \
  CUDA_VISIBLE_DEVICES="$GPU" \
  "$PYTHON_BIN" -u "$ENTRYPOINT" 2>&1 | tee "$LOG_PATH"
