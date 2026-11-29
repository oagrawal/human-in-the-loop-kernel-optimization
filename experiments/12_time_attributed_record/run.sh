#!/bin/bash
# Experiment 12: does an explanation built around time (where the GPU time went, what limits the slowest kernel, each
# checked claim with the time of the kernel it names) keep the agent off counters that do not matter?
# Four arms on L2 #26, one run per GPU (mew2, 4x A100 80GB), all started together with seed 12. Runs experiment 11's
# run.sh unchanged (same settings, same speed-of-light file), so experiment 11's seed-11 runs of control / raw /
# explainable are a second seed of the same arms. ~7 h, ~$3. Needs ~/.openai_env (see experiment 11's run.sh).
# usage: run.sh            then: python ../11_explainable_record/analyze.py runs
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/runs SEED=12 PREFIX=autocomp12 exec "$HERE/../11_explainable_record/run.sh" \
  2:26:control 2:26:raw 2:26:explainable 2:26:attributed
