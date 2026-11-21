#!/bin/bash
# Replacement budget guard for exp05 (budget raised from $20 to $30 mid-run, 2026-11-21 ~16:10 UTC).
R=/nfs/oagrawal/kernel_gen/experiments/05_autocomp_gpt62sol_profile/runs
while docker ps --format "{{.Names}}" | grep -q autocomp05_L2_25; do
  C=$(python3 -c "import json; print(round(sum(json.loads(l).get(\"cost_usd\") or 0 for l in open(\"$R/L2_25/generations.jsonl\") if l.strip()),2))")
  echo "$(date "+%F %T") spent \$$C (budget \$30)" > $R/spend.txt
  if python3 -c "import sys; sys.exit(0 if $C > 30 else 1)"; then
    echo "$(date "+%F %T") BUDGET STOP at \$$C" | tee -a $R/spend.txt; docker stop autocomp05_L2_25 >/dev/null; break
  fi
  sleep 60
done
