#!/bin/bash
# Experiment 12: does an explanation built around time (where the GPU time went, what limits the slowest kernel, each
# checked claim with the time of the kernel it names) keep the agent off counters that do not matter, without hurting?
# Four runs on L2 #26, one per GPU (mew2, 4x A100 80GB), started together. Runs experiment 11's run.sh unchanged (same
# settings, same speed-of-light file), so experiment 11's seed-11 runs of control / raw / explainable pair with
#   attributed seed 11   (same seed as experiment 11's runs)
#   attributed seed 12, control seed 12, raw seed 12   (a second seed; control's two seeds give the run-to-run spread)
# ~7 h, ~$3. Needs ~/.openai_env (see experiment 11's run.sh).
# usage: run.sh            then: python ../11_explainable_record/analyze.py runs   (one table per seed)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/runs PREFIX=autocomp12 exec "$HERE/../11_explainable_record/run.sh" \
  2:26:attributed:11 2:26:attributed:12 2:26:control:12 2:26:raw:12
