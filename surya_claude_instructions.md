# Handoff notes for Claude sessions (Surya)

Read this, then `README.md` and `AGENTS.md`, before doing anything. Written 2026-11-16, at the end of a long session that set up TACC and ran experiment 03's first search. Repo conventions (experiment folders, `LOCAL PATCH`, fair reruns, never commit weights/envs/runs) are in `AGENTS.md`: follow them.

## Who / how to work with me

- CS395T project (UT Austin) with Om Agrawal and Ayuj Verma. We all work on everything together; don't split work. Om also pushes to this repo (he added `KB_GPU_ARCH` and `AUTOCOMP_KB_PROMPT`), so `git pull` first and re-read changed files.
- GPU work runs on **TACC Lonestar6**. I also have a local RTX 3060 (Windows laptop/desktop) for brief tests; not used so far.
- I want **exact commands to copy-paste**, and which terminal to run them in (login node vs `idev` compute node vs local).
- **Double-check code before I submit a job.** Queue waits are long; a broken job costs hours. Test locally what can be tested (stub tools, CPU torch).
- Look at the *whole* error, not just the traceback's tail (the root cause is often earlier in the log).
- Professor check-in: **2026-11-17**. Material: experiment 03's trace.

## Current state (end of 2026-11-16)

- **Experiment 03** (`experiments/03_autocomp_kbprompt_tacc/`): AutoComp beam search + KernelBench prompt + Ampere arch fix, on L1 #23 Softmax. Rounds 1-3 done and committed in `results/L1_23/`; README has results and observations. Best: kernel 3.7, 18.9 ms = 0.99x eager (18.7), 0.76x `torch.compile` (14.3). Read `results/L1_23/trace/trace.md`.
- **Pending batch job** `exp03_r8` on `gpu-a100` (3.5 h): continues the same run to 8 rounds:
  `AUTOCOMP_ITERS=8 RESUME=1 MAX_MODEL_LEN=131072 PARTITION=gpu-a100 TIME=03:30:00 NAME=exp03_r8 tacc/submit.sh experiments/03_autocomp_kbprompt_tacc/run.sh 2 1 23`
  I may not have confirmed it was submitted; check `squeue -u $USER` / `sacct -u $USER -S 2026-11-16`. If it's not there, submit it from a login node.
- **When it finishes** (on a TACC login node, from `$WORK/human-in-the-loop-kernel-optimization`):
  ```bash
  tail -50 tacc/logs/exp03_r8-<jobid>.out          # did it finish or hit the time limit?
  python3 scripts/autocomp_trace.py experiments/03_autocomp_kbprompt_tacc/runs/L1_23   # run.sh does this too, unless cut off
  rsync -a --exclude build experiments/03_autocomp_kbprompt_tacc/runs/L1_23 experiments/03_autocomp_kbprompt_tacc/results/
  cat .hf_cache/logs/qwen36_vllm_<node>.log > experiments/03_autocomp_kbprompt_tacc/results/L1_23/vllm.log   # node from the job log
  git add experiments/03_autocomp_kbprompt_tacc/results/L1_23 && git commit -m "exp03: L1 #23 rounds 4-8" && git pull --rebase && git push
  ```
  Then (locally) update experiment 03's README: Results section (rounds 1-8; did anything beat eager / `torch.compile`? online softmax?), Status line, and the top-level README's section 3. Check `du -sh` first: GitHub rejects files > 100 MB.

## Findings so far (experiment 03, rounds 1-3), for the write-up

1. Fixes worked: 9/20 kernels correct real CUDA, 0 PyTorch-only (experiment 02's main failure).
2. The only improving step (3.7, 1.24x) claimed "vectorize with wider data types"; its diff is exactly `float4` loads/stores (checked by hand, not ablated).
3. 3.7 has a latent bug: dead remainder loop; correct only because 393216 % 4 == 0 and KernelBench tests one shape.
4. 3.7 does 3 reads + 1 write = 25.8 GB, ~16.6 ms floor at 1.55 TB/s; it's at ~88%. Beating `torch.compile` needs online softmax (2 reads + 1 write, ~12.4 ms floor).
5. 5 of 9 build failures: kernel launch `<<<>>>` put in `cpp_sources` (compiled by g++).
6. Two round-3 plans were empty (model hit the 60K output cap while thinking, ~9 min each); AutoComp still generated code from them and kept one (3.1) in the beam. Shows as "(unlabeled)" in the trace. Fixing it = a new setting (new experiment), not a silent rerun.

Caveats recorded in the README: resumed rounds 4-8 are told "phase i of 8" while 1-3 were told "of 4"; `generations.jsonl` has 3 unused round-4 calls from the stopped session; TACC timings aren't comparable with the old server (A100 80GB).

## TACC: how things work (learned the hard way)

**Access.** `ssh ls6` (Host entry in `~/.ssh/config` on the desktop; on a new machine add `MACs hmac-sha2-256` or use `ssh -m hmac-sha2-256 suryasunkari@ls6.tacc.utexas.edu`: Windows OpenSSH otherwise fails with "Corrupted MAC on input"). TACC MFA on login. GitHub from TACC uses an SSH key (already set up; clone is `git@github.com:...`). Repo on TACC: `$WORK/human-in-the-loop-kernel-optimization` (= `/work/11809/suryasunkari/ls6/...`). Allocation **CCR26069** (default in `tacc/env.sh`).

**Where commands run.**
- Login nodes: `git`, `sbatch`/`tacc/submit.sh`, `squeue`, `python3` (3.6) for `scripts/autocomp_trace.py`, reading logs. **No Apptainer** (TACC forbids it there).
- Compute nodes (batch job or `idev`): Apptainer, GPUs. **No `sbatch`** ("Job submission is not allowed from this host").
- `$WORK` is shared by all nodes, so you can `tail -f` a running job's logs from a login node.

**Queues.**
- `gpu-a100`: 3x A100 40GB per node, 48 h max, can wait.
- `gpu-a100-dev`: 2 h max, **1 job per user** (a 2nd shows `QOSMaxJobsPerUserLimit` and waits). `idev` uses it too.
- `development`: CPU, 2 h; good for setup jobs (start fast).
- Short time limits start sooner (backfill). `squeue -u $USER --start` shows estimates; time left: `squeue -u $USER -o "%.10i %.10M %.10L"`.

**idev vs batch.** `idev -p gpu-a100-dev -N 1 -n 1 -t 02:00:00 -A CCR26069`. Good for iterating (vLLM failing → retry on the same node). Batch is better for long unattended runs. Inside idev: `MAX_MODEL_LEN=131072 tacc/serve_vllm.sh start` (returns when up, ~10 min), run the experiment, `tacc/serve_vllm.sh stop`.

**Scripts** (`tacc/`, see `tacc/README.md`): `env.sh` (paths, pinned image digests, vLLM settings, CUDA compat wrapper), `setup.sh` (images/envs/model: done, don't rerun), `kb.sh` (Apptainer version of `scripts/kb.sh`; `scripts/kb.sh` hands off to it when Docker is missing), `serve_vllm.sh start|stop|status`, `job.slurm` + `submit.sh` (generic job: starts vLLM unless `NO_VLLM=1`, runs the command, stops vLLM), `check.sh` (smoke test; passed except vLLM before the memory fix).

**Problems already solved (don't re-debug):**
- Driver 570 (CUDA 12.8) vs our CUDA 13 images: CUDA forward compatibility (`/usr/local/cuda/compat` on `LD_LIBRARY_PATH`, the `COMPAT` wrapper in `env.sh`). Works for torch and `load_inline`.
- vLLM Unix socket path > 107 chars: node-local `TMPDIR=/tmp/${USER}_vllm`.
- vLLM memory on 2x 40GB (model = 32.8 GiB/GPU): `--max-num-seqs 16 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.97` → 1.73 GiB KV/GPU = 172,094 tokens. Defaults failed (graph-capture OOM, then -0.36 GiB KV). Fallbacks: `--enforce-eager`, `--max-num-batched-tokens 2048`.
- Apptainer: pull by digest only (no `tag@digest`); build temp on node-local `/tmp`, cache on `$SCRATCH`.
- KernelBench correctness check OOM on L1 #23 (6.4 GB tensors) on 40GB: `LOCAL PATCH` in `KernelBench/src/kernelbench/eval.py` (sliced `allclose`, frees previous trial). Listed in `AGENTS.md` #6.
- AutoComp output collisions: `AUTOCOMP_OUTPUT_DIR` / `AUTOCOMP_EVAL_DIR` (LOCAL PATCHes, in experiment 02's README).

**Resuming AutoComp.** It reloads every finished round from `autocomp_output/candidates-iter-N/` and redoes the unfinished one (new samples). `RESUME=1 experiments/03_autocomp_kbprompt_tacc/run.sh 2 1 23` (without it, run.sh refuses an existing folder). `AUTOCOMP_ITERS=N` extends the search. Don't Ctrl-C before the `Iteration k+1` log line, or round k is lost.

**Timing (L1 #23 on TACC).** vLLM startup ~10 min. Per round: plans 3-9 min, code ~2 min, eval of 8 kernels 9-20 min (~2.5 min per correct kernel, ~1 min per failure). Rounds took 8, 17, 27 min. Eval re-times eager + `torch.compile` in every call (big share of eval time; caching baselines would speed it up).

## Local machine (Windows)

Claude's Bash tool is Git Bash; PowerShell also available. `.gitattributes` forces LF for `*.sh`/`*.slurm` (scripts must stay LF for TACC). Local Python 3.11 has CPU torch 2.0 (fine for unit-testing pure-torch helpers; warns about NumPy 2). No Docker/Apptainer locally.

## Next steps (open; discuss with the team)

1. Finish experiment 03 (rounds 4-8), commit, update READMEs.
2. Fix empty plans (skip/retry when a plan has no answer) as a new setting.
3. Run experiment 03 on the other pilot problems (L2 #45, L3 #30); coordinate with Om, who reran things on the old server.
4. Speed up eval: cache the reference eager/`torch.compile` timings per problem instead of re-timing each call.
5. Re-time baselines on TACC before comparing anything with experiment 01.
6. Research plan (from the proposal): freeze a small problem subset; write our own menu; compare menu-guided vs agent-selected optimization; check explanation reliability (does the code change match the claimed technique? does ablating it remove the speedup?); surface it in a trace viewer (`scripts/autocomp_trace.py` now, AutoComp's visualizer later).
