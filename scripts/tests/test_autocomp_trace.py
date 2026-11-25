# Tests for the KB_ANTIHACK outcome label in scripts/autocomp_trace.py and AutoComp's kb_eval._outcome.
#   python -m pytest scripts/tests/test_autocomp_trace.py -q
import ast
import importlib.util
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("autocomp_trace", REPO / "scripts/autocomp_trace.py")
trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace)


def _kb_outcome():
    """kb_eval._outcome without importing the autocomp package (it needs AutoComp's env)."""
    src = (REPO / "autocomp/autocomp/backend/kernelbench/kb_eval.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_outcome")
    ns = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "kb_eval.py", "exec"), ns)
    return ns["_outcome"]


HACK = ("[Eval] Kernel eval result: compiled=True correctness=False metadata={'hardware': 'NVIDIA A100', "
        "'hack': 'patched timer'} runtime=-1.0 runtime_stats={} ref_runtime=-1.0")
# a SOL rejection happens after timing, but _mark_hack clears runtime_stats, so no "'mean':" is printed
SOL = HACK.replace("patched timer", "below speed-of-light")


def test_trace_outcome_hack():
    assert trace.outcome("load_inline(", HACK, {}) == "hack: patched timer"
    assert trace.outcome("load_inline(", SOL, {}) == "hack: below speed-of-light"


def test_trace_outcome_unchanged_without_hack():
    assert trace.outcome("load_inline(", "compiled=False correctness=False", {}) == "build / load failed"


def test_kb_eval_outcome_hack():
    out = _kb_outcome()
    assert out(HACK, "") == "hack: patched timer"
    assert out("compiled=False correctness=False", "") == "build failed"
