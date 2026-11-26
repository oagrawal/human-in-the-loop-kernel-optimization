#!/usr/bin/env python3
"""Analysis A of experiment 10: explain the SAME steps both ways, so the explainers are compared on identical input.

For every correct step logged by one run (claims.jsonl, which holds each step's parent / child code and measurements),
ask the explainer for claims twice: from the code diff only ("diff") and from the diff + measurements ("grounded"),
with the same prompt builder and checker as the search (autocomp/.../kb_claims.py). Writes offline_explanations.jsonl
next to the run's claims.jsonl; analyze.py turns it into table A. LLM calls are logged to offline_generations.jsonl.

usage (needs the autocomp env and OPENAI_API_KEY; run.sh's settings for model and effort):
    python explain_offline.py <run_dir>          e.g. runs/none/L2_25
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "autocomp"))
from autocomp.backend.kernelbench import kb_claims  # noqa: E402


def main(run_dir):
    run = Path(run_dir)
    os.environ.setdefault("AUTOCOMP_GEN_LOG", str(run / "offline_generations.jsonl"))
    from autocomp.common.llm_utils import LLMClient, llm_phase  # after AUTOCOMP_GEN_LOG is set
    steps = [r for r in map(json.loads, open(run / "claims.jsonl")) if r.get("correct")]
    provider, model = os.environ.get("AUTOCOMP_MODELS", "openai::gpt-6-luna").split(",")[0].split("::", 1)
    client = LLMClient(model, provider)
    out = open(run / "offline_explanations.jsonl", "w")
    for mode in ("diff", "grounded"):
        prompts = [kb_claims.explainer_prompt(mode, r["parent_meas"], r["child_meas"]) for r in steps]
        llm_phase.set(f"offline_explanation_{mode}")
        answers = client.chat_async(prompts, num_samples=1)
        for r, a in zip(steps, answers):
            text = a[0] if a else ""
            obj = kb_claims.parse(text)
            checked = kb_claims.check_all(obj, r["parent_meas"], r["child_meas"])
            out.write(json.dumps({"step": r["step"], "iter": r["iter"], "explainer": mode, "text": text, "obj": obj,
                                  "checked": checked,
                                  "coverage": kb_claims.coverage(checked, r["parent_meas"], r["child_meas"])}) + "\n")
        print(f"{mode}: {len(steps)} steps explained")
    out.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
