# Running on TACC (Lonestar6)

These scripts sit beside `scripts/` and keep its interfaces. They use Apptainer instead of Docker and Slurm instead of a shared always-on server. The pinned images, model, sampling and eval settings are the same as in experiments 01/02. `scripts/kb.sh` hands off to `tacc/kb.sh` when `$TACC_SYSTEM` is set, so `experiments/*/run.sh` run unchanged.

A Lonestar6 `gpu-a100` node has 3x A100 **40GB**. Default layout: vLLM on GPUs 0,1 (tensor parallel 2), eval on GPU 2.

| File | What it does |
|---|---|
| `env.sh` | All settings (paths, partition, images, vLLM). Every value can be overridden from the environment. |
| `setup.sh` | Once: pull the images (`envs/sif/`), build `envs/kb` and `envs/autocomp`, download the weights (`.hf_cache/`). |
| `check.sh` | Smoke test: driver, Apptainer, torch + a `load_inline` kernel, AutoComp import; `CHECK_VLLM=1` also tests the model. |
| `kb.sh` | Same as `scripts/kb.sh`: `tacc/kb.sh <gpus> <cmd...>` from `KernelBench/`, inside the CUDA image. |
| `serve_vllm.sh` | `start` (background; waits until ready) / `stop` / `status`, on the current node. |
| `submit.sh` + `job.slurm` | `tacc/submit.sh <cmd...>`: one-node batch job that starts vLLM, runs the command, and stops vLLM. |

## First time

```bash
cd $WORK && git clone <repo-url> human-in-the-loop-kernel-optimization && cd human-in-the-loop-kernel-optimization
idev -p gpu-a100-dev -N 1 -t 2:00:00      # setup is too heavy for a login node
tacc/setup.sh                              # images, envs, weights (~110 GB in $WORK); rerun to resume
tacc/check.sh                              # in the same idev session
CHECK_VLLM=1 MAX_MODEL_LEN=131072 tacc/check.sh   # does the model fit on 2x 40GB? (see "Risks")
```

Update code with `git pull`, not scp. Commit results from TACC as usual.

## Running

Interactive (idev), for debugging:
```bash
MAX_MODEL_LEN=131072 tacc/serve_vllm.sh start
experiments/02_autocomp_qwen36_pilot/run.sh 2 1 23
tacc/serve_vllm.sh stop                    # before the idev session ends
```

Batch, for real runs (the submitting shell's variables reach the job):
```bash
MAX_MODEL_LEN=131072 TIME=8:00:00 NAME=exp02 \
  tacc/submit.sh experiments/02_autocomp_qwen36_pilot/run.sh 2 1 23
EVAL_GPUS=2 BASELINE_GPU=2 TIME=48:00:00 tacc/submit.sh experiments/01_kernelbench_qwen36_oneshot/run.sh
NO_VLLM=1 tacc/submit.sh <eval-only command>          # all 3 GPUs free for eval
squeue -u $USER;  tail -f tacc/logs/<name>-<jobid>.out
```
Experiment defaults assume 4 GPUs (e.g. `EVAL_GPUS=2,3`). On Lonestar6, pass GPU 2 only.

## Risks to check first

- **Memory.** Qwen3.6-35B-A3B is ~67 GB in bf16. Two 40GB A100s leave only a few GB per GPU for KV cache and CUDA graphs. `env.sh` defaults to `--max-num-seqs 16 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.97`. vLLM's defaults failed twice: CUDA graph capture ran out of memory at 512 sequences, and at 32 sequences and utilization 0.92, -0.36 GiB was left for KV cache. If it still fails, add `--enforce-eager` (no CUDA graphs, saves ~0.3 GiB, slower decoding) or lower `--max-num-batched-tokens` to 2048. If it still doesn't fit, the options are all 3 GPUs for vLLM with eval on a second node (`VLLM_URL` points at the vLLM node), or an FP8 checkpoint. FP8 changes the model, so it would be a new experiment, not comparable with 01/02.
- **Driver.** The CUDA 13.3 image and torch cu130 need NVIDIA driver >= 580. `check.sh` prints the driver version and warns if it is older.
- **Comparability.** A100 40GB timings are not the old server's A100 80GB PCIe timings. Re-time baselines on TACC, and don't compare speedups across machines.

## Notes

- `$WORK` holds the repo, envs, images and weights. `$SCRATCH` holds only Apptainer build temp files. `$SCRATCH` is purged, so never keep results there.
- Batch jobs have a wall-clock limit (48 h on `gpu-a100`, 2 h on `gpu-a100-dev`). Experiment 01's `run.sh` resumes via `STEPS`; size AutoComp searches to fit one job.
- With `env.sh`'s vLLM settings and a 131,072 context: 1.73 GiB KV cache per GPU = 172,094 tokens (1.31 full-length requests at once). Startup takes ~10 min. AutoComp's 8 parallel requests fit unless they are all very long; then vLLM queues some (slower, same outputs).
- Submit jobs from a login node: compute nodes (including an `idev` session) refuse `sbatch`.
- vLLM listens on `127.0.0.1` only, and Lonestar6 GPU nodes are allocated whole, so there's no clash with other users.
