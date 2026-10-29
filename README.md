# Human-in-the-Loop Kernel Optimization

CS395T (Foundations of ML for Systems Researchers, UT Austin, Fall 2026) term project by Om Agrawal, Surya Sunkari, and Ayuj Verma.

*Working paper title: "Humans and Machines Learn Together to Make Fast Kernels".* This README is a living statement of what the project is about. For the proposal we submitted, see [`initial_project_proposal.txt`](initial_project_proposal.txt).

## The problem

LLMs are getting very good at doing things: writing apps, vibe-coding, and now writing GPU kernels. But we are building faster at the expense of understanding what was built. The speed of the machine outruns the speed at which a human forms a mental model of the result.

> "the speed of orchestration was faster than the speed at which I naturally built a complete mental model of the system."
> — Ben Smith, [What it feels like building with Stripe Projects](https://stripe.dev/blog/what-it-feels-like-building-with-stripe-projects) (Stripe, May 2026)

For kernels this matters a lot. A 3x faster kernel that nobody understands teaches the compiler and architecture community nothing, and can't be built on.

## What we believe

1. **Humans have expertise worth injecting.** Decades of compiler and accelerator knowledge (tiling, vectorization, loop interchange, warp-level reductions, ...) should guide the agent, not be rediscovered by it.
2. **Agents can explore more than humans can.** Given that expertise, an agent can search far more combinations and orderings than a person would try.
3. **What the agent finds should flow back to the human.** The system should show which optimizations worked, which didn't, and *why*, especially techniques the human never put on the menu.
4. **The human then gets smarter and steers again.** Insight from the agent lets the human propose better ideas, which go back into the menu. Humans and machines improve together.

## The system (the core is technical: automating kernel optimization)

- **Optimization menu.** Human-authored entries: the technique, when it helps, and what it needs to stay correct.
- **Tree search.** Each node is a kernel and each edge is one transformation. Every child is compiled, checked for correctness, benchmarked, and profiled.
- **Menu expansion.** When the agent finds a working technique that is not on the menu, it proposes a new entry. (Open question: does this actually happen? Tracking it is itself a result.)
- **Explanations backed by evidence.** Ablations on the tree (removing and reapplying steps) show which transformations caused the speedup and which ones enabled others.
- **Interface.** An IDE-like view of the tree, diffs, measurements, and menu, designed for human-in-the-loop kernel improvement.

The design is built for human-in-the-loop use, but the evaluation stays technical. This is a systems paper, not an HCI study.

## Evidence we're after

- Menu guidance gives faster correct kernels at a matched search budget.
- The agent expands the menu with techniques that ablations confirm matter.
- Explanations are faithful: stated transformations match the code diffs and the measured effects.
- Demo: we act as the experts, read the report, edit the menu, rerun, and the kernel improves further.

## Where it sits relative to prior work

Injecting expertise is the foundation, not the novelty (AutoComp, KernelSkill, KLineage, KernelPro). Keeping traces is also done (KOPE, CAKE), but there the trace is for the *agent's* benefit. Our focus is the trace as something the *human* learns from and acts on.

## Closing thought

We apply this to kernel generation, but the paradigm is broader. As AI does more of the work, systems should be designed so that humans keep learning from it instead of falling behind it.

---

## Repo layout

```
.
├── README.md                      # this file: the vision (for humans)
├── AGENTS.md                      # context for coding agents (Claude Code, Codex, Cursor, ...)
├── initial_project_proposal.txt   # the proposal we submitted
└── autocomp/                      # vendored copy of AutoComp, our starting codebase
```

`autocomp/` is a copy of [ucb-bar/autocomp](https://github.com/ucb-bar/autocomp) at upstream commit `a56ce81` (2026-07-12), BSD 3-Clause licensed (see `autocomp/LICENSE`). It's an LLM-driven kernel optimizer with an optimization menu and beam search. We modify it freely here; see `autocomp/README.md` for its own docs.

## Getting started

```bash
cd autocomp
uv venv --python 3.12 .venv          # or: python -m venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Then follow `autocomp/README.md` to pick a hardware target and LLM provider. Never commit API keys: use environment variables.
