#!/usr/bin/env bash
# Phase A (staged): M1 + M1N for A0, A2, B4
# Default folds = 1,2,3 (gate). Override: PHASE_A_FOLDS=all bash run_phase_a.sh
# No interactive prompts. Safe to resume if interrupted.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$ROOT/code"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$ROOT/results"

cd "$CODE"

FOLDS="${PHASE_A_FOLDS:-1,2,3}"

echo "============================================================"
echo "bach_improve Phase A (staged)"
echo "ROOT=$ROOT"
echo "FOLDS=$FOLDS   (override with PHASE_A_FOLDS=all to finish 4-5)"
echo "Start: $(date -Is)"
echo "============================================================"

# Phase A only needs DenseNet (~31 MB). Use --models all later for Phase B/C.
python3 script_predownload_weights.py --models B4 || true

echo "------------------------------------------------------------"
echo "Macenko preflight"
echo "------------------------------------------------------------"
set +e
python3 script_check_stain.py | tee "$LOG_DIR/macenko_preflight_$(date +%Y%m%d_%H%M%S).txt"
STAIN_RC=${PIPESTATUS[0]}
set -e
if [[ "$STAIN_RC" -eq 2 ]]; then
  echo "WARNING: Macenko fallback rate is high — M1N may ≈ M1. Continuing anyway (non-interactive)."
elif [[ "$STAIN_RC" -ne 0 ]]; then
  echo "WARNING: Macenko preflight failed (rc=$STAIN_RC). Continuing; check logs."
fi

MODELS=(A0 A2 B4)
ARMS=(m1 m1n)

for ARM in "${ARMS[@]}"; do
  echo "------------------------------------------------------------"
  echo "ARM=$ARM  folds=$FOLDS  $(date -Is)"
  echo "------------------------------------------------------------"
  for MODEL in "${MODELS[@]}"; do
    echo "[$(date -Is)] START arm=$ARM model=$MODEL folds=$FOLDS"
    python3 script_phase2.py \
      --model "$MODEL" \
      --fold "$FOLDS" \
      --aug-pack "$ARM" \
      --resume \
      --download-weights \
      --progress-bar \
      --batch-size 32
    echo "[$(date -Is)] DONE  arm=$ARM model=$MODEL"
  done
done

echo "------------------------------------------------------------"
echo "Comparing V0 vs M1 vs M1N (+ BACH by-class diagnostic)"
echo "------------------------------------------------------------"
python3 script_compare_phase_a.py | tee "$LOG_DIR/phase_a_comparison_$(date +%Y%m%d_%H%M%S).txt"

echo "============================================================"
echo "STAGE FINISHED: $(date -Is)"
echo "Folds run: $FOLDS"
echo "Results: $ROOT/results/M1 and $ROOT/results/M1N"
echo "Summary: $ROOT/results/phase_a_comparison.csv"
echo "By-class: $ROOT/results/phase_a_bach_by_class.csv"
echo ""
echo "Next (if gate looks promising):"
echo "  PHASE_A_FOLDS=all bash run_phase_a.sh"
echo "============================================================"
