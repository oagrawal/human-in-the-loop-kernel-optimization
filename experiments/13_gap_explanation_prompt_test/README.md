# Experiment 13: Does explaining why the *current* kernel is slow change what the agent plans, and can it build it?

**Why.** Experiments 11-12 explained *past steps* to the agent and saw no gain (it rarely used the history). The
transcripts showed the agent plans from the current kernel: on L2 #26 every run stalled at the same kernel (a
memory-bound elementwise kernel at 84-88% of DRAM peak), and 0 of 672 plans tried the move that could go further
(fusing it into the convolution). These tests ask, cheaply and without a search: if the prompt explains why the
current kernel is slow, do plans pick the move that attacks its bottleneck, and can a model then write that kernel?

**Status (2026-11-29):** prompt tests on three problems, a coding test and a planner / coder swap check done.

## Method

**Prompt test** (`prompt_test.py`, no GPU). Real late-round plan prompts (rounds 6-8) from finished searches, for
several distinct kernels. Each prompt is sent in three versions that differ only in one block placed before the
record of tried steps:

| Version | Block about the current kernel |
|---|---|
| `control` | none (the prompt as the search sent it) |
| `raw` | its Nsight Compute numbers: per-kernel time, DRAM / SM / Tensor Core % of peak, DRAM bytes, total bytes, tensor sizes |
| `explained` | the same numbers as reasons: what limits each kernel ("memory-bound (DRAM at 84% of peak), so it can only get faster by moving fewer bytes"), which tensor its traffic matches ("2x the size of the input x"), how much traffic is above the minimum |

Every version already states T_SOL and the minimum DRAM traffic (hardware facts). The explanation is a fixed set of
threshold rules on the counters `raw` shows (`kb_claims.current_text`, shared with experiment 14's search), so the two
differ in interpretation, not information. Examples of what was added: `results/blocks/`. Each plan is scored on
whether it makes the move that attacks the measured bottleneck (rules below), and samples were read by hand.

**Coding test** (`code_test.py`). Plans that make the right move are put into the real code-generation prompt that
experiment 10's search used for the same kernel (the logged prompt, with its plan swapped); each coder writes the
code; every kernel, and each base kernel, runs through the search's own checks (`scripts/run_and_check.py`:
anti-hack, 1e-3 relative error, timing). One attempt per plan and sample: no search.

## Tests

| Test | Base prompts | Right move (fixed before the run) | Models | Samples | Code at | Cost |
|---|---|---|---|---|---|---|
| L2 #26 ConvTranspose3d + add + HardSwish | 5 kernels, experiment 12 `control` seed 12 | fuse the add / activation into the convolution | Luna high, Terra high, Sol low | 8 per kernel and version | `ffe010d2` (explained block worded for this problem) | $0.50 / $3.65 / $2.83 |
| L3 #43 MinGPT attention | 3 kernels from experiment 11 `control`, 3 from `raw` | per kernel: fuse the attention (memory-bound passes over the attention matrix) or use Tensor Cores (FP32 math, Tensor Cores idle) | Luna high, Sol low | 8 | `c0a9c73c` | $0.39 / $3.15 |
| L2 #25 Conv2d + min + tanh + tanh | 6 kernels, experiment 10 `none` / `grounded` (Nsight lines and notes stripped) | fuse min / tanh into the convolution, or remove a layout conversion | Luna high | 16 | `8a373fb1` | $1.13 |
| Coding test, L2 #25 | Luna's `explained` plans that fuse into the convolution (8 plans) | (does the kernel compile, pass, beat its base) | Luna high, Sol low as coders | 2 per plan | gen `f13b7ede`, eval after `a4a09dd9` | $0.08 / $0.47 |
| Planner / coder swap, L2 #25 | Sol (low) writes `explained` plans for 6 kernels (4 each); Luna codes 8 of its fusion plans | same as the coding test | Sol plans, Luna codes | 4 plans per kernel, 2 codes per plan | `e96de9c7`, eval after `721901bb` | $0.48 / $0.07 |

**Scoring rules and their history** (all in `prompt_test.py`; every number below comes from it):
- L2 #26: `fuses_26`, a text rule on the plan before its JSON, built while hand-checking samples (the first rule,
  "names the convolution kernel", also counted layout and FP16 changes; still reported as "target the convolution").
- L3 #43: `moves`; the second half of `FUSE_ATT` was added after reading plans (it missed "scaled-dot-product",
  "fuse the complete causal attention", "merge scaling, masking and softmax"). It raised Sol-explained fusion from 6
  to 10 and Luna's fusion cells by 2-4; the added Sol plans were read and are real fusion plans.
- L2 #25: `moves_25`, read from the plan's prediction (which kernels it fuses or removes), chosen after a text rule
  misread FP16 plans. The text rule gave 23% / 33% / 47%; the prediction rule 17% / 25% / 53%.

## Results

Plans that make the right move (full tables: `results/summary.md`):

| Problem | Model | `control` | `raw` | `explained` |
|---|---|---|---|---|
| L2 #26 (of 40) | Luna | 1 | 11 | **31** |
| | Terra | 5 | 32 | 30 |
| | Sol | 7 | 32 | 34 |
| L3 #43, fuse kernels (of 24) | Luna | 22 | 22 | 24 |
| | Sol | 0 | 1 | **10** |
| L3 #43, Tensor Core kernels (of 24) | Luna | 21 | 20 | 22 |
| | Sol | 8 | 5 | **10** |
| L2 #25 (of 96) | Luna | 16 | 24 | **51** |

- The current kernel's numbers matter for every model: without them, plans mostly tune the kernel that is already
  near its limit.
- For Luna, the explanation adds a lot beyond the same numbers (L2 #26: 28% -> 78%; L2 #25: 25% -> 53%). Terra and Sol
  read the raw numbers about as well as the explanation on L2 #26.
- L3 #43: Luna proposes fusion and Tensor Cores even without numbers (ceiling). Sol avoids ideas that failed earlier
  in its record ("without revisiting the failed scale-mask-softmax fusions"; most fusions there had failed
  correctness), and the explanation brings it back to them (1 -> 10 of 24).
- L2 #25: the explanation also roughly halves FP16 proposals (42 -> 22 of 96, a text count made while hand-checking, not
  in the script), which would likely fail the 1e-3 bound.

**Coding test** (L2 #25; base kernels re-timed in the same batch, 6.64-6.88 ms):

| Coder | Kernels | Compiled | Correct | Faster than its base | Best correct | Cost |
|---|---|---|---|---|---|---|
| Luna (high) | 16 | 8 | 4 | 0 | 7.15 ms | $0.08 |
| Sol (low) | 16 | 12 | 6 | 0 | 6.95 ms | $0.47 |

- Writing the fused convolution in one attempt is hard for both: no kernel beat the cuDNN convolution + separate
  min / tanh kernel. Luna's compile errors are mostly an intrinsic that does not exist (`__float_to_tf32`, 14x) and a
  missing header (`CUDART_INF_F`); wrong outputs differ by 2-6e-4, typical of TF32; one Sol kernel was rejected for a
  try / except fallback.
- **The first evaluation was invalid** (kept in `runs/L2_25_code/collided/`): 4 of 6 known-good base kernels "failed to
  compile". Every fresh container shared one TMPDIR, and nvcc names temp files by process id, which fresh containers
  reuse, so kernels compiled at the same moment overwrote each other (their errors pointed at each other's source).
  `scripts/kb.sh` now gives each container its own TMPDIR (`a4a09dd9`). The searches of experiments 10-12 and 14's
  smoke test were checked: none of their build errors point at another run's files (each search keeps one container).

**Planner / coder swap** (does a stronger planner make the weaker coder succeed?). Sol's `explained` plans make the
right move 18 / 24 times (75%; Luna's 53%). Luna coding 8 of Sol's fusion plans (2 each):

| Plans from -> code by | Compiled | Correct | Faster than its base | Best correct |
|---|---|---|---|---|
| Luna -> Luna | 8 / 16 | 4 / 16 | 0 | 7.15 ms |
| Sol -> Luna | 7 / 16 | 2 / 16 | 0 | 14.8 ms |
| Luna -> Sol | 12 / 16 | 6 / 16 | 0 | 6.95 ms |

Luna fails the same way whoever plans: the nonexistent `__float_to_tf32` (8 of 16) and WMMA fragment misuse (2). On
this kernel the coder is the bottleneck, so experiment 14 tests the cheap planner + strong coder order. The first
evaluation of this check was invalid (kept in `runs/L2_25_code_solplans/bad_relative_path/`): a relative `--out`
made every kernel, base kernels included, look empty to the checker (fixed in `721901bb`).

## Limits

- Plans, not kernels: a right plan still has to compile, pass the bound and win in the beam (experiment 14).
- 5-6 kernels per problem from one run each; 24-96 plans per cell (a difference of ~3-4 in a 24-plan cell is noise).
- Scoring rules were refined after reading plans (above); the refinements are in the code and their effect is stated.
- L2 #26's explained block (at `ffe010d2`) named the convolution's output by hand; later tests use the general rules.

## Reproduce

```bash
# on mew2, from this folder, with envs/autocomp's python and ~/.openai_env sourced
python prompt_test.py --model gpt-6-luna --effort high                                   # L2 #26 (defaults)
python prompt_test.py --model gpt-6-luna --effort high --problem L3_43 --kernels 3 \
  --run ../11_explainable_record/runs/control/L3_43 ../11_explainable_record/runs/raw/L3_43 \
  --intermediate "the attention matrix" --bytes-intermediate 1073741824
python prompt_test.py --model gpt-6-luna --effort high --problem L2_25 --top 4 --samples 16 --kernels 3 \
  --sol ../10_verified_notes/results/sol_mew2.json --run ../10_verified_notes/results/none ../10_verified_notes/results/grounded \
  --tensor "the input=536870912" --tensor "the convolution's output=2114060288"
python code_test.py gen --coder gpt-6-luna:high --coder gpt-6.2-sol:low && python code_test.py eval && python code_test.py summary
python prompt_test.py --summarize runs/<problem>/<model>_<effort>     # any test's table
```
