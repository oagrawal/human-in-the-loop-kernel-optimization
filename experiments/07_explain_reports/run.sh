#!/usr/bin/env bash
# Experiment 07: explainability reports (scripts/explain_run.py) for every AutoComp run with a trace.
# No GPU or LLM: reads committed traces and profiles. sol.json is experiment 06's (measured on TACC, A100 40GB).
# Usage: experiments/07_explain_reports/run.sh [sol.json]
set -euo pipefail
cd "$(dirname "$0")/../.."
E=experiments/07_explain_reports
SOL=${1:-$E/results/sol.json}
for t in experiments/0[3-5]*/results/*/trace/trace.json; do
  run=$(dirname "$(dirname "$t")")
  name=$(echo "$run" | sed -E 's#experiments/([0-9]+)_[^/]*/results/#exp\1_#')
  python3 scripts/explain_run.py "$run" --sol "$SOL" --out "$E/results/$name.md"
done
