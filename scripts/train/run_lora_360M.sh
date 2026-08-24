#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# SmolLM2-360M  |  Verifying the V/O > Q/K freeze asymmetry reproduces under the LoRA regime
#
# Usage:  run_lora_360M.sh <mode> <seed>
#   mode : baseline | vo_freeze | qk_freeze
#   seed : 42 | 1 | 7
#
# Interpretation A (frozen projection = adapter not attached):
#   baseline   → adapter on q,k,v,o   (all adapted)
#   vo_freeze  → adapter on q,k       (v/o fixed at baseline = no adaptation)
#   qk_freeze  → adapter on v,o       (q/k fixed at baseline = no adaptation)
#   Thanks to GQA, vo_freeze and qk_freeze have the same number of trainable LoRA params (1,638,400).
#
# The only variables that change are "full update vs LoRA" and the freeze target. Data/order/tokens/eval are
# 100% identical to the existing full regime (2026-05-22 paper-reproduction crosscheck).
# Experiments are GPU 1 only.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

MODE="${1:?mode required: baseline|vo_freeze|qk_freeze}"
SEED="${2:?seed required: 42|1|7}"
GPU=1   # experiments are pinned to GPU 1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW_DIR="${CPT_RAW_DATA_ROOT:-$REPO_ROOT/data/raw}"
HF_CACHE_DIR="${CPT_CACHE_DIR:-$REPO_ROOT/data/hf_cache}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="$REPO_ROOT/src/phase2_main.py"

OUT_ROOT="${CPT_EXPERIMENTS_DIR:-$REPO_ROOT/experiments}/lora_360M"
LOG_DIR="$OUT_ROOT/logs"
RUN_DIR="$OUT_ROOT/runs"
DONE_DIR="$OUT_ROOT/done"
mkdir -p "$LOG_DIR" "$RUN_DIR" "$DONE_DIR"

# ── canonical settings identical to the full regime (paper §, per 2026-05-22 crosscheck) ──
MODEL_NAME="HuggingFaceTB/SmolLM2-360M"
ORDER="Wiki,Law,Math,Patent,ArXiv,PubMed"
BATCH_SIZE=4
GRAD_ACCUM=2
TARGET_LAYERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"

# ── mode → LoRA target projection (interpretation A) ──
case "$MODE" in
  baseline)  LORA_TARGETS="q_proj,k_proj,v_proj,o_proj" ;;
  vo_freeze) LORA_TARGETS="q_proj,k_proj" ;;
  qk_freeze) LORA_TARGETS="v_proj,o_proj" ;;
  *) echo "unknown mode: $MODE"; exit 2 ;;
esac

TAG="lora_360M_${MODE}_seed${SEED}"
OUTDIR="$RUN_DIR/$TAG"
LOGPATH="$LOG_DIR/${TAG}.log"
DONEFILE="$DONE_DIR/${TAG}.done"

if [[ -f "$DONEFILE" ]]; then
  echo "[GPU $GPU] skip $TAG (.done exists)"
  exit 0
fi
mkdir -p "$OUTDIR"

echo "[GPU $GPU] [$(date -Iseconds)] launching $TAG  (LoRA targets=$LORA_TARGETS)"

env \
  PYTHONUNBUFFERED=1 \
  CUDA_VISIBLE_DEVICES="$GPU" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SMOLLM_USE_LORA=1 \
  SMOLLM_LORA_TARGETS="$LORA_TARGETS" \
  SMOLLM_LORA_R=16 \
  SMOLLM_LORA_ALPHA=32 \
  SMOLLM_LORA_DROPOUT=0.0 \
  SMOLLM_MODEL_NAME="$MODEL_NAME" \
  SMOLLM_FREEZE_PATTERN="" \
  SMOLLM_FREEZE_AFTER_STEP="0" \
  SMOLLM_OUTPUT_DIR="$OUTDIR" \
  SMOLLM_DOMAIN_NAMES="$ORDER" \
  SMOLLM_CACHE_DIR="$HF_CACHE_DIR" \
  SMOLLM_RAW_DATA_ROOT="$RAW_DIR" \
  SMOLLM_SEED="$SEED" \
  SMOLLM_LR=0.0005 \
  SMOLLM_TRAIN_TOKENS=15000000 \
  SMOLLM_EVAL_SAMPLES=300 \
  SMOLLM_EVAL_MAX_BATCHES=60 \
  SMOLLM_EVAL_EVERY=300 \
  SMOLLM_SNAPSHOT_EVERY=100 \
  SMOLLM_SAVE_EVERY=999999999 \
  SMOLLM_BATCH_SIZE="$BATCH_SIZE" \
  SMOLLM_GRADIENT_ACCUMULATION="$GRAD_ACCUM" \
  SMOLLM_CKPT_MODE="none" \
  SMOLLM_CKPT_KEEP_LAST=0 \
  SMOLLM_CKPT_GLOBAL_STEPS="" \
  SMOLLM_CKPT_LOCAL_STEPS="" \
  SMOLLM_CKPT_SAVE_TASK_BOUNDARIES=0 \
  SMOLLM_TOKENIZER_BATCH_SIZE=32 \
  SMOLLM_PHASE2_LOGGING_ENABLED=1 \
  SMOLLM_PHASE2_TARGET_LAYERS="$TARGET_LAYERS" \
  SMOLLM_CUSUM_THRESHOLD_MULTIPLIER=3.0 \
  SMOLLM_CUSUM_SLACK_MULTIPLIER=0.5 \
  SMOLLM_TAU_INIT_STEPS=500 \
  SMOLLM_CUSUM_MIN_INIT_POINTS=12 \
  SMOLLM_CUSUM_POST_INIT_COOLDOWN_UPDATES=2 \
  SMOLLM_CUSUM_MIN_DETECTION_STEPS=4000 \
  SMOLLM_ROLLING_MIN_RATIO_UPDATES=8 \
  SMOLLM_ROLLING_POST_INIT_COOLDOWN_UPDATES=3 \
  SMOLLM_KC_CONSECUTIVE=3 \
  SMOLLM_FORGETTING_BETA=2.0 \
  SMOLLM_FORGETTING_IGNORE_STEPS=4000 \
  SMOLLM_FORGETTING_K=2 \
  SMOLLM_AUTO_CALIBRATE_FORGETTING=1 \
  SMOLLM_CALIBRATION_SAMPLES=128 \
  SMOLLM_CALIBRATION_MAX_BATCHES=24 \
  SMOLLM_CALIBRATION_FORGETTING_MULTIPLIER=3.0 \
  SMOLLM_CALIBRATION_MODE=pretrain_only \
  SMOLLM_REPR_STAB_ENABLED=0 \
  "$PYTHON_BIN" -u "$ENTRYPOINT" >"$LOGPATH" 2>&1

rc=$?
if [[ $rc -eq 0 ]]; then
  touch "$DONEFILE"
  echo "[GPU $GPU] [$(date -Iseconds)] done $TAG"
else
  echo "[GPU $GPU] [$(date -Iseconds)] FAILED $TAG (rc=$rc)"
fi
exit $rc
