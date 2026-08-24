#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Main-experiment orchestrator: LoRA regime V/O vs Q/K freeze, 3 conditions × 3 seeds = 9 runs
#   GPU 1 only, sequential. Shuffle OFF. r=16. Interpretation A.
#   Order: complete the seed42 triple first (early sign check) → seed1 → seed7
#   Each run goes through run_lora_360M.sh (.done guard built in) → baseline_42 is skipped automatically.
#   If a run fails, don't stop — proceed to the next, report the failure list at the end (reruns skip .done).
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LAUNCH="$SCRIPT_DIR/run_lora_360M.sh"
OUT_ROOT="${CPT_EXPERIMENTS_DIR:-$REPO_ROOT/experiments}/lora_360M"
PROG="$OUT_ROOT/all9_progress.log"
mkdir -p "$OUT_ROOT"

# (mode seed) execution order
PLAN=(
  "baseline 42" "vo_freeze 42" "qk_freeze 42"
  "baseline 1"  "vo_freeze 1"  "qk_freeze 1"
  "baseline 7"  "vo_freeze 7"  "qk_freeze 7"
)

echo "[orchestrator] start $(date -Iseconds)  | 9 run plan (GPU1 sequential)" | tee -a "$PROG"
FAILED=()
i=0
for spec in "${PLAN[@]}"; do
  i=$((i+1))
  set -- $spec; mode="$1"; seed="$2"
  echo "[orchestrator] [$i/9] $(date -Iseconds)  →  $mode seed$seed" | tee -a "$PROG"
  bash "$LAUNCH" "$mode" "$seed"
  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[orchestrator] [$i/9] FAILED $mode seed$seed (rc=$rc)" | tee -a "$PROG"
    FAILED+=("$mode seed$seed")
  else
    echo "[orchestrator] [$i/9] ok $mode seed$seed" | tee -a "$PROG"
  fi
done

echo "[orchestrator] end $(date -Iseconds)" | tee -a "$PROG"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[orchestrator] FAILED runs: ${FAILED[*]}" | tee -a "$PROG"
  exit 1
fi
echo "[orchestrator] ALL 9 OK" | tee -a "$PROG"
touch "$OUT_ROOT/all9.done"
