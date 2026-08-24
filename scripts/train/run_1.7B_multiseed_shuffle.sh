#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# SmolLM2-1.7B official multi-seed run with explicit HF dataset shuffle (Option A)
#
# 6 runs sequential (GPU 1 only, ~9h/run, total wall ~54h):
#   baseline seed=42 → vo_freeze seed=42
#   baseline seed=1  → vo_freeze seed=1
#   baseline seed=7  → vo_freeze seed=7
#
# Creates a .done marker at the end of each run. On rerun, runs with .done are skipped → safe resume.
#
# Differences from paper §4.8:
#   - data ordering: .shuffle(seed=SEED) applied to the HF streaming dataset
#   - result trajectory differs from §4.8 (shuffle OFF). Reported as a new 3-seed mean±std.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail   # NOTE: -e removed — proceed to the next run even if one fails, print a verdict at the end

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW_DIR="${CPT_RAW_DATA_ROOT:-$REPO_ROOT/data/raw}"
HF_CACHE_DIR="${CPT_CACHE_DIR:-$REPO_ROOT/data/hf_cache}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="$REPO_ROOT/src/phase2_main.py"

# Output location (fixed dir — resumable)
OUT_ROOT="${CPT_EXPERIMENTS_DIR:-$REPO_ROOT/experiments}/1.7B_multiseed_shuffle"
LOG_DIR="$OUT_ROOT/logs"
RUN_DIR="$OUT_ROOT/runs"
DONE_DIR="$OUT_ROOT/done"
mkdir -p "$LOG_DIR" "$RUN_DIR" "$DONE_DIR"

# === paper §4.8 setup, unchanged ===
MODEL_NAME="HuggingFaceTB/SmolLM2-1.7B"
ORDER="Wiki,Law,Math,Patent,ArXiv,PubMed"
BATCH_SIZE=2
GRAD_ACCUM=4
FREEZE_PATTERN='self_attn\.(v_proj|o_proj)'
TARGET_LAYERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23"
SHUFFLE_BUFFER=10000
GPU=1

# ── per-run launcher ──────────────────────────────────────────────────────
launch_run() {
  local seed="$1"
  local mode="$2"      # "baseline" | "vo_freeze"
  local tag="1.7B_${mode}_shuffle_seed${seed}"
  local outdir="$RUN_DIR/$tag"
  local logpath="$LOG_DIR/${tag}.log"
  local donefile="$DONE_DIR/${tag}.done"
  local freeze_pat=""

  if [[ -f "$donefile" ]]; then
    echo "─── [skip] $tag (already .done)"
    return 0
  fi

  [[ "$mode" == "vo_freeze" ]] && freeze_pat="$FREEZE_PATTERN"
  mkdir -p "$outdir"

  echo "─── [$(date -Iseconds)] launching: $tag (GPU ${GPU}, shuffle_seed=${seed}) ───"

  env \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="$GPU" \
    SMOLLM_HF_SHUFFLE_SEED="$seed" \
    SMOLLM_HF_SHUFFLE_BUFFER="$SHUFFLE_BUFFER" \
    SMOLLM_MODEL_NAME="$MODEL_NAME" \
    SMOLLM_FREEZE_PATTERN="$freeze_pat" \
    SMOLLM_FREEZE_AFTER_STEP="0" \
    SMOLLM_OUTPUT_DIR="$outdir" \
    SMOLLM_DOMAIN_NAMES="$ORDER" \
    SMOLLM_CACHE_DIR="$HF_CACHE_DIR" \
    SMOLLM_RAW_DATA_ROOT="$RAW_DIR" \
    SMOLLM_SEED="$seed" \
    SMOLLM_LR=0.0005 \
    SMOLLM_TRAIN_TOKENS=15000000 \
    SMOLLM_EVAL_SAMPLES=300 \
    SMOLLM_EVAL_MAX_BATCHES=60 \
    SMOLLM_EVAL_EVERY=300 \
    SMOLLM_SNAPSHOT_EVERY=100 \
    SMOLLM_SAVE_EVERY=999999999 \
    SMOLLM_BATCH_SIZE="$BATCH_SIZE" \
    SMOLLM_GRADIENT_ACCUMULATION="$GRAD_ACCUM" \
    SMOLLM_CKPT_MODE="limited" \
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
    SMOLLM_FORGETTING_DELTA_ABS=9.0434295 \
    SMOLLM_FORGETTING_DELTA_REL=0.7508429999999999 \
    SMOLLM_FORGETTING_K=2 \
    SMOLLM_AUTO_CALIBRATE_FORGETTING=1 \
    SMOLLM_CALIBRATION_SAMPLES=128 \
    SMOLLM_CALIBRATION_MAX_BATCHES=24 \
    SMOLLM_CALIBRATION_FORGETTING_MULTIPLIER=3.0 \
    SMOLLM_CALIBRATION_MODE=pretrain_only \
    SMOLLM_REPR_STAB_ENABLED=0 \
    "$PYTHON_BIN" -u "$ENTRYPOINT" >"$logpath" 2>&1

  local rc=$?
  if [[ $rc -eq 0 ]]; then
    touch "$donefile"
    echo "─── [$(date -Iseconds)] done: $tag (rc=0) ───"
  else
    echo "─── [$(date -Iseconds)] FAILED: $tag (rc=$rc) — log: $logpath ───"
  fi
  return $rc
}

# ── orchestrate ───────────────────────────────────────────────────────────
echo "==============================================="
echo "  1.7B multi-seed (shuffle ON) — 6 run serial on GPU $GPU"
echo "  out_root : $OUT_ROOT"
echo "  Started  : $(date -Iseconds)"
echo "==============================================="

# seed×mode interleave: baseline → freeze per seed (allows checking mid-progress after each seed finishes)
for seed in 42 1 7; do
  launch_run "$seed" "baseline"
  launch_run "$seed" "vo_freeze"
done

# ── post: extract endpoint Wiki PPL + 3-seed statistics ──────────────────────────────
echo ""
echo "==============================================="
echo "  post-run summary"
echo "==============================================="

"$PYTHON_BIN" - <<PY | tee "$OUT_ROOT/SUMMARY.txt"
import json, glob, statistics as st
base = '$RUN_DIR'
seeds = [42, 1, 7]
print('=== 1.7B multi-seed (shuffle ON) — endpoint PubMed boundary, Wiki PPL ===')
b_vals, f_vals, diffs, rels = [], [], [], []
for s in seeds:
    try:
        b = json.load(open(f'{base}/1.7B_baseline_shuffle_seed{s}/snapshot_PubMed.json'))['ppl']['Wiki']
        f = json.load(open(f'{base}/1.7B_vo_freeze_shuffle_seed{s}/snapshot_PubMed.json'))['ppl']['Wiki']
        b_vals.append(b); f_vals.append(f)
        diffs.append(f-b); rels.append((b-f)/b*100)
        print(f'  seed={s:>2}  base={b:8.3f}  freeze={f:8.3f}  Δ={f-b:+7.3f}  rel={(b-f)/b*100:+5.2f}%')
    except FileNotFoundError as e:
        print(f'  seed={s:>2}  MISSING ({e.filename})')
if len(diffs) == 3:
    print()
    print(f'  baseline mean ± std : {st.mean(b_vals):.3f} ± {st.pstdev(b_vals):.3f}')
    print(f'  freeze   mean ± std : {st.mean(f_vals):.3f} ± {st.pstdev(f_vals):.3f}')
    print(f'  Δ        mean ± std : {st.mean(diffs):+.3f} ± {st.pstdev(diffs):.3f}')
    print(f'  rel red. mean ± std : {st.mean(rels):.2f}% ± {st.pstdev(rels):.2f}%')
PY

echo ""
echo "Done at: $(date -Iseconds)"
echo "SUMMARY : $OUT_ROOT/SUMMARY.txt"
echo "On rerun, runs with a .done marker are skipped automatically."
