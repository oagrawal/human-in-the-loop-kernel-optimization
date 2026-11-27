#!/usr/bin/env python3
"""Local CPU unit tests for exp12 (Anthropic/Gemini logging & overrides + analyze.py)."""
import importlib.util
import json
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "autocomp"))

# Stub optional cloud SDKs when running outside envs/autocomp
for _mod in ("boto3", "openai", "anthropic", "together", "google", "google.genai", "google.genai.types"):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            m = ModuleType(_mod)
            if _mod == "openai":
                m.OpenAI = m.AsyncOpenAI = object
            elif _mod == "anthropic":
                m.AsyncAnthropic = object
            elif _mod == "together":
                m.Together = m.AsyncTogether = object
            elif _mod == "google":
                m.genai = sys.modules.setdefault("google.genai", ModuleType("google.genai"))
            elif _mod == "google.genai":
                m.types = sys.modules.setdefault("google.genai.types", ModuleType("google.genai.types"))
            elif _mod == "google.genai.types":
                class _TC:
                    def __init__(self, **kw):
                        self.__dict__.update(kw)
                m.ThinkingConfig = _TC
                m.Tool = m.FunctionDeclaration = object
            sys.modules[_mod] = m

from autocomp.common import llm_utils  # noqa: E402

spec = importlib.util.spec_from_file_location("analyze12", os.path.join(HERE, "analyze.py"))
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_gemini_thought_filtering_and_logging():
    fake_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text="internal reasoning", thought=True, function_call=None),
                        SimpleNamespace(text="final plan", thought=False, function_call=None),
                    ]
                ),
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            cached_content_token_count=200,
            candidates_token_count=300,
            thoughts_token_count=500,
        ),
        response_id="gem_1",
    )
    norm = llm_utils._normalize_gemini_response(fake_resp)
    assert norm["content"] == "final plan", norm

    with tempfile.NamedTemporaryFile("r+", suffix=".jsonl") as f:
        old = {k: os.environ.get(k) for k in ("AUTOCOMP_GEN_LOG", "AUTOCOMP_PRICE_IN", "AUTOCOMP_PRICE_CACHED", "AUTOCOMP_PRICE_OUT")}
        try:
            os.environ["AUTOCOMP_GEN_LOG"] = f.name
            os.environ["AUTOCOMP_PRICE_IN"] = "0.10"
            os.environ["AUTOCOMP_PRICE_CACHED"] = "0.01"
            os.environ["AUTOCOMP_PRICE_OUT"] = "0.40"
            cfg = SimpleNamespace(system_instruction="sys", max_output_tokens=100, temperature=None)
            llm_utils._log_gemini_call("gemini-2.5-flash-lite", ["hi"], cfg, 0.0, resp=fake_resp)
            rec = json.loads(open(f.name).read().strip())
            assert rec["content"] == "final plan"
            assert rec["reasoning"] == "internal reasoning"
            assert rec["completion_tokens"] == 800
            # (800 * 0.10 + 200 * 0.01 + 800 * 0.40) / 1e6 = 0.000402
            assert abs(rec["cost_usd"] - 0.0004) < 1e-6, rec["cost_usd"]

            os.environ["AUTOCOMP_GEMINI_THINKING_BUDGET"] = "8192"
            llm_utils._apply_gemini_env_overrides(cfg)
            assert cfg.thinking_config.thinking_budget == 8192
            assert cfg.thinking_config.include_thoughts is True
        finally:
            os.environ.pop("AUTOCOMP_GEMINI_THINKING_BUDGET", None)
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_anthropic_logging_and_overrides():
    kw = {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}
    old = {k: os.environ.get(k) for k in ("AUTOCOMP_ANTHROPIC_EFFORT", "AUTOCOMP_MAX_TOKENS", "AUTOCOMP_GEN_LOG", "AUTOCOMP_PRICE_IN", "AUTOCOMP_PRICE_CACHED", "AUTOCOMP_PRICE_OUT")}
    with tempfile.NamedTemporaryFile("r+", suffix=".jsonl") as f:
        try:
            os.environ["AUTOCOMP_ANTHROPIC_EFFORT"] = "high"
            os.environ["AUTOCOMP_MAX_TOKENS"] = "32000"
            os.environ["AUTOCOMP_GEN_LOG"] = f.name
            os.environ["AUTOCOMP_PRICE_IN"] = "0.10"
            os.environ["AUTOCOMP_PRICE_CACHED"] = "0.01"
            os.environ["AUTOCOMP_PRICE_OUT"] = "0.50"
            llm_utils._apply_anthropic_env_overrides(kw)
            assert kw["max_tokens"] == 32000
            assert kw["extra_body"]["output_config"] == {"effort": "high"}
            fake_resp = SimpleNamespace(
                id="msg_1",
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=1000, cache_read_input_tokens=500, output_tokens=200),
                content=[SimpleNamespace(type="thinking", thinking="step 1"), SimpleNamespace(type="text", text="done")],
            )
            llm_utils._log_anthropic_call(kw, 0.0, resp=fake_resp)
            rec = json.loads(open(f.name).read().strip())
            assert rec["content"] == "done"
            assert rec["reasoning"] == "step 1"
            assert rec["cached_tokens"] == 500
            # (1000 * 0.10 + 500 * 0.01 + 200 * 0.50) / 1e6 = 0.000205
            assert abs(rec["cost_usd"] - 0.00021) < 1e-5, rec["cost_usd"]
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_analyze_reads_existing_luna():
    md = analyze.build_summary("/nonexistent_dir", os.path.join(REPO, "experiments/09_luna_more_problems/results/sol.json"))
    assert "gpt-6-luna (exp08/09)" in md
    assert "L2_25" in md and "L2_26" in md and "L1_88" in md


if __name__ == "__main__":
    test_gemini_thought_filtering_and_logging()
    test_anthropic_logging_and_overrides()
    test_analyze_reads_existing_luna()
    print("test_other_models.py: OK")
