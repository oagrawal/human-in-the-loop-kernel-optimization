# AGENTS.md

Context for coding agents working in this repo.

## What this project is

A CS395T (UT Austin, Fall 2026) term project on **automating GPU/accelerator kernel optimization with LLM agents**, with humans in the loop. Humans inject domain expertise (compiler and accelerator optimization techniques) as an optimization menu; the agent searches for faster correct kernels; the system reports back what worked and why, so humans can learn from it and steer further.

Read before doing substantial work:
- `README.md`: the vision and research goals.
- `initial_project_proposal.txt`: the proposal we submitted (research questions, experiments, evaluation).

The direction is intentionally open-ended. This is a team project and teammates may be exploring different angles, so don't assume a particular approach. Ask the person you're working with what they're focused on.

## Repo layout

- `autocomp/`: vendored copy of [ucb-bar/autocomp](https://github.com/ucb-bar/autocomp) (upstream commit `a56ce81`, BSD 3-Clause). It's our starting codebase, and we modify it directly. Its own docs are in `autocomp/README.md`, `autocomp/PARAMETER_GUIDE.md`, and `autocomp/ADDING_HARDWARE_SUPPORT.md`.
  - `autocomp/autocomp/search/`: search loop and entry point (`run_search.py`).
  - `autocomp/autocomp/agents/`: optimization agents, including the optimization menus.
  - `autocomp/autocomp/backend/`: evaluation backends (compile, check correctness, benchmark) per hardware target.
  - `autocomp/visualizer/`: VS Code extension for viewing search traces.

## Conventions

- Keep `autocomp/LICENSE` intact.
- Never commit API keys. Use environment variables (AutoComp also reads `autocomp/autocomp/common/keys.py`, which is gitignored).
- Python environment lives at `autocomp/.venv` (gitignored). See `README.md` for setup.
- Keep experiment outputs out of git unless they're small and intentionally saved as results.
