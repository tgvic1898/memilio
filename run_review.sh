#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  inference)
    for task in baseline swaps runtime; do
      python -u review_experiments.py "$task"
    done ;;
  counterfactual) python -u review_experiments.py counterfactual ;;
  training)
    for v in no_npi no_mobility no_mask daily embedding growth; do
      if [[ -f "results/review/model_$v.csv" ]]; then
        echo "Already evaluated: $v"
      elif [[ -f "architectures_trained_weights/best_review_${v}_90days.pth" ]]; then
        python -u review_experiments.py evaluate "$v"
      else
        python -u review_experiments.py train "$v"
      fi
    done ;;
  *) echo "Usage: bash run_review.sh inference|counterfactual|training" >&2; exit 2 ;;
esac
python review_experiments.py report
