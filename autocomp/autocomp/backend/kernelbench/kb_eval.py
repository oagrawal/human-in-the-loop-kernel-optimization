import pathlib
import glob
import subprocess
from typing import List
import os
import uuid  # LOCAL PATCH
import hashlib, json, re, threading, time  # LOCAL PATCH
from concurrent.futures import ThreadPoolExecutor  # LOCAL PATCH
import shutil
from datetime import datetime

from autocomp.common import logger, SOLS_DIR
from autocomp.search.prob import Prob
from autocomp.backend.eval_backend import EvalBackend

# LOCAL PATCH: use the KernelBench vendored in this repo (override with KERNELBENCH_DIR); run it with
# KB_PYTHON (the KernelBench env); whole-eval time limit KB_EVAL_TIMEOUT seconds (upstream: 240);
# build caches go to KB_BUILD_DIR instead of KernelBench/test_build.
KERNELBENCH_DIR = pathlib.Path(os.environ.get("KERNELBENCH_DIR", pathlib.Path(__file__).resolve().parents[4] / "KernelBench"))
KB_PYTHON = os.environ.get("KB_PYTHON", "python")
KB_EVAL_TIMEOUT = float(os.environ.get("KB_EVAL_TIMEOUT", 240))
KB_BUILD_DIR = os.environ.get("KB_BUILD_DIR", "")
# LOCAL PATCH: GPU architecture to compile for. run_and_check.py defaults to "Ada" (L40S); kernels built for it
# can't run on an A100 ("no kernel image is available"). Ours: Ampere. Options: Turing, Ampere, Ada, Hopper, Blackwell.
KB_GPU_ARCH = os.environ.get("KB_GPU_ARCH", "Ampere")
# LOCAL PATCH: KernelBench timing method (default cuda_event, which misses work on other streams). Experiment 04:
# cuda_event_sync (our KernelBench patch: waits for all streams before the end event). Applies to the PyTorch
# reference timings too.
KB_TIMING_METHOD = os.environ.get("KB_TIMING_METHOD", "cuda_event")
# LOCAL PATCH: KB_MEASURE_REFERENCE=0 skips re-timing PyTorch eager / torch.compile in every eval call (the search
# never reads those times; time the reference once per problem instead).
KB_MEASURE_REFERENCE = os.environ.get("KB_MEASURE_REFERENCE", "1") == "1"
# LOCAL PATCH (experiment 05):
#   KB_EVAL_GPUS="0,1": evaluate a batch's kernels in parallel, one per listed GPU (container-local indices;
#     default: one at a time on the visible GPU, as upstream).
#   AUTOCOMP_EVAL_LOG=<file.jsonl>: one record per eval and per profile (round dir, file, GPU, seconds, outcome,
#     latency, relative error, error excerpt).
#   AUTOCOMP_KB_PROFILE=1: get_hw_feedback() profiles a kept kernel with kb_profile.py (per-op GPU time); the CUDA
#     agent shows it in the plan prompt.
#   AUTOCOMP_KB_NCU=1 (with AUTOCOMP_KB_PROFILE=1; explainability): also Nsight Compute counters for one forward call
#     (kb_ncu.py; ncu binary from AUTOCOMP_KB_NCU_BIN, default `ncu`), saved as ncu_<i>.csv next to the profile.
#   AUTOCOMP_PROMPT_NCU=0 (experiment 11): still measure the counters (measure() returns them for the checker), but
#     keep them out of the plan-prompt feedback lines, so the planner sees hardware counters only where an experiment
#     puts them (the search record).
KB_EVAL_GPUS = [g for g in os.environ.get("KB_EVAL_GPUS", "").split(",") if g.strip()]
EVAL_LOG = os.environ.get("AUTOCOMP_EVAL_LOG")
KB_PROFILE = os.environ.get("AUTOCOMP_KB_PROFILE") == "1"
KB_NCU = os.environ.get("AUTOCOMP_KB_NCU") == "1"  # LOCAL PATCH (explainability)
KB_NCU_BIN = os.environ.get("AUTOCOMP_KB_NCU_BIN", "ncu")
PROMPT_NCU = os.environ.get("AUTOCOMP_PROMPT_NCU", "1") == "1"  # LOCAL PATCH (experiment 11)
_LOG_LOCK = threading.Lock()


_MEASURED: dict = {}  # LOCAL PATCH: code hash -> KBEvalBackend.measure() result


def _code_key(code: str) -> str:
    return hashlib.sha1(code.encode()).hexdigest()


def _log_eval(rec: dict) -> None:
    if not EVAL_LOG:
        return
    with _LOG_LOCK, open(EVAL_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _outcome(stdout: str, stderr: str) -> str:
    if m := re.search(r"'hack': '([^']+)'", stdout):  # LOCAL PATCH (exp 06): KB_ANTIHACK rejection
        return f"hack: {m.group(1)}"
    if " runtime_stats={'mean':" in stdout:
        return "correct"
    if "Relative L2 error above" in stdout:
        return "wrong: relative error"
    if "compiled=False" in stdout:  # before the static check: KernelBench prints static-check *warnings* for any kernel
        return "build failed"
    if "Static check failed" in stdout:
        return "static check"
    if "correctness=False" in stdout:
        return "wrong output / runtime error"
    return "eval crashed or timed out"


def _run_on_gpu(cmd, gpu, timeout):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return subprocess.run(cmd, cwd=KERNELBENCH_DIR, check=False, capture_output=True, text=True, timeout=timeout, env=env)

class KBEvalBackend(EvalBackend):
    def get_backend_specific_rules(self) -> list[str]:
        return [
            "All generated code should be contained in a single Python file (inline CUDA code is allowed).",
            "When using torch.utils.cpp_extension load() or load_inline(), make sure to place C++ code in cpp_sources and CUDA code in cuda_sources.",
            "Only class ModelNew will be imported during evaluation. Feel free to define other variables, functions, or classes, but make sure they are used by ModelNew.",
        ] + ([] if os.environ.get("AUTOCOMP_KB_PROMPT") == "1" else [  # LOCAL PATCH: KernelBench's example uses `functions`
            "Do not use the `function` argument of load_inline(), make a PYBIND11 binding instead.",
        ]) + ([  # LOCAL PATCH (AUTOCOMP_MENU_V3): experiment 04's channels_last plan was PyTorch-only and was rejected
            "The code must define and call at least one custom CUDA kernel (__global__, compiled with load_inline). "
            "Code that only changes PyTorch calls or settings is rejected by the evaluator, so combine such changes "
            "with the existing custom kernels.",
        ] if os.environ.get("AUTOCOMP_MENU_V3") == "1" else [])

    def evaluate_code(self, prob: Prob, code_strs: list[str], simulator: str) -> List[dict]:
        level_str = prob.prob_type.split("-")[1]
        ref_file = glob.glob(f"{KERNELBENCH_DIR}/KernelBench/{level_str}/{prob.prob_id}_*.py")[0]
        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # LOCAL PATCH: unique across parallel runs; AUTOCOMP_EVAL_DIR keeps a run's eval files next to its other outputs
        eval_root = pathlib.Path(os.environ.get("AUTOCOMP_EVAL_DIR") or pathlib.Path(__file__).parent / "tmp_files")
        tmp_dir = eval_root / f"kb_eval_{timestamp}_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        def _eval_one(i, code_str, gpu):  # LOCAL PATCH: body of upstream's loop, one kernel (run in parallel)
            test_file = tmp_dir / f"code_{i}.py"
            test_file.write_text(code_str)

            cmd = [
                KB_PYTHON,  # LOCAL PATCH
                "scripts/run_and_check.py", 
                "ref_origin=local",
                f"ref_arch_src_path={str(ref_file)}",
                f"kernel_src_path={str(test_file)}",
                f"level={level_str[-1]}",
                f"problem_id={prob.prob_id}",
                "timeout=10",
                f"build_dir_prefix={KB_BUILD_DIR}",  # LOCAL PATCH
                f"gpu_arch=['{KB_GPU_ARCH}']",  # LOCAL PATCH
                f"timing_method={KB_TIMING_METHOD}",  # LOCAL PATCH
                f"measure_reference={KB_MEASURE_REFERENCE}",  # LOCAL PATCH
            ]
            # LOCAL PATCH: the search starts from the PyTorch reference itself, which KernelBench's
            # static check rejects (no CUDA kernel). Skip the check for that seed only.
            if code_str == pathlib.Path(ref_file).read_text().replace("Model", "ModelNew"):
                cmd.append("check_kernel=False")
            logger.info(f"Running command: {' '.join(cmd)} from cwd {KERNELBENCH_DIR} (GPU {gpu})")
            t0 = time.time()
            rec = {"type": "eval", "time": datetime.now().isoformat(timespec="seconds"), "dir": tmp_dir.name,
                   "file": test_file.name, "gpu": gpu, "problem": f"{level_str}/{prob.prob_id}"}
            try:
                result = _run_on_gpu(cmd, gpu, KB_EVAL_TIMEOUT)  # LOCAL PATCH
            except Exception as e:
                logger.info(f"Error running command: {e}")
                _log_eval(rec | {"seconds": round(time.time() - t0, 1), "outcome": "eval crashed or timed out", "error": repr(e)[:500]})
                return {"correct": False}
            stdout = result.stdout
            output_file = tmp_dir / f"output_{i}.txt"
            output_file.write_text(stdout + "\n=== stderr ===\n" + result.stderr)  # LOCAL PATCH: keep errors
            # LOCAL PATCH: a container on a shared server can lose its GPUs mid-run (experiment 10's first `none` run:
            # every eval after round 3 failed with this). Stop the search instead of scoring every kernel as failed.
            if "No CUDA GPUs are available" in stdout + result.stderr:
                raise RuntimeError(f"GPU access lost (GPU {gpu}): every later eval would fail; see {output_file}")
            outcome = _outcome(stdout, result.stderr)
            rel = re.findall(r"'relative_l2_error': \[([^\]]*)\]", stdout)
            err = re.search(r"(error: [^\n]{0,300}|Error[^\n]{0,300}|Static check failed[^\n]{0,300})", stdout + result.stderr)
            rec |= {"seconds": round(time.time() - t0, 1), "outcome": outcome,
                    "relative_l2_error": rel[0] if rel else None, "error": err.group(0) if err and outcome != "correct" else None}
            if " runtime_stats={'mean':" not in stdout:
                logger.info(f"Kernel did not pass correctness for code {i}")
                _log_eval(rec)
                return {"correct": False}
            latency = float(stdout.split(" runtime_stats={'mean': ")[-1].split(",")[0])
            logger.info(f"Kernel passed correctness for code {i}, latency: {latency}")
            _log_eval(rec | {"latency_ms": latency})
            return {"correct": True, "latency": latency}

        # LOCAL PATCH: with KB_EVAL_GPUS, one kernel per GPU at a time (results keep the input order)
        gpus = KB_EVAL_GPUS or [None]
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            free = list(gpus); lock = threading.Lock()
            def _task(i, code_str):
                with lock:
                    gpu = free.pop()
                try:
                    return _eval_one(i, code_str, gpu)
                finally:
                    with lock:
                        free.append(gpu)
            results = list(pool.map(lambda a: _task(*a), enumerate(code_strs)))
        return results

    def get_hw_feedback(self, prob: Prob, code_strs: list[str]) -> list[list[str]]:
        """LOCAL PATCH (experiment 05): per-op GPU time of each kernel (kb_profile.py), if AUTOCOMP_KB_PROFILE=1."""
        if not KB_PROFILE:
            return [[] for _ in code_strs]
        return [m["feedback"] for m in self.measure(prob, code_strs)]

    def measure(self, prob: Prob, code_strs: list[str]) -> list[dict]:
        """LOCAL PATCH (experiments 05, 10): profile each kernel (kb_profile.py) and, with AUTOCOMP_KB_NCU=1, read its
        Nsight Compute counters (kb_ncu.py). Returns per kernel {"kernels": {gpu kernel: ms per call}, "ncu": [counters per
        gpu kernel], "feedback": [plan-prompt lines]}, empty fields if profiling failed. Cached by code, so a kernel that
        stays in the beam, or is profiled and then explained (kb_claims.py), is measured once."""
        level_str = prob.prob_type.split("-")[1]
        ref_file = glob.glob(f"{KERNELBENCH_DIR}/KernelBench/{level_str}/{prob.prob_id}_*.py")[0]
        todo = [c for c in dict.fromkeys(code_strs) if _code_key(c) not in _MEASURED]
        if not todo:
            return [_MEASURED[_code_key(c)] for c in code_strs]
        eval_root = pathlib.Path(os.environ.get("AUTOCOMP_EVAL_DIR") or pathlib.Path(__file__).parent / "tmp_files")
        out_dir = eval_root / f"profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        gpus = KB_EVAL_GPUS or [None]

        def _one(i, code_str):
            gpu = gpus[i % len(gpus)]
            src, out = out_dir / f"code_{i}.py", out_dir / f"profile_{i}.json"
            src.write_text(code_str)
            cmd = [KB_PYTHON, str(pathlib.Path(__file__).parent / "kb_profile.py"), ref_file, str(src), str(out)]
            t0 = time.time()
            env_build = {"TORCH_EXTENSIONS_DIR": str(pathlib.Path(KB_BUILD_DIR or out_dir) / "profile_build" / f"{out_dir.name}_{i}")}
            env = dict(os.environ) | env_build | ({"CUDA_VISIBLE_DEVICES": gpu} if gpu is not None else {})
            m = {"kernels": {}, "ncu": [], "feedback": []}
            try:
                r = subprocess.run(cmd, cwd=KERNELBENCH_DIR, capture_output=True, text=True, timeout=KB_EVAL_TIMEOUT, env=env)
                (out_dir / f"profile_{i}.log").write_text(r.stdout + "\n=== stderr ===\n" + r.stderr)
                if out.exists():
                    prof = json.load(open(out))
                    m["feedback"] = prof["feedback"]
                    for name, ms, _pct in prof.get("kernels", []):
                        m["kernels"][name] = m["kernels"].get(name, 0.0) + float(ms)
            except Exception as e:
                (out_dir / f"profile_{i}.log").write_text(repr(e))
            if KB_NCU and m["feedback"]:  # LOCAL PATCH (explainability): counters; on failure the torch.profiler lines stand alone
                from autocomp.backend.kernelbench import kb_ncu
                try:
                    n = subprocess.run(kb_ncu.command(KB_NCU_BIN, KB_PYTHON, ref_file, str(src)), cwd=KERNELBENCH_DIR,
                                       capture_output=True, text=True, timeout=KB_EVAL_TIMEOUT, env=env)
                    (out_dir / f"ncu_{i}.csv").write_text(n.stdout)
                    (out_dir / f"ncu_{i}.log").write_text(n.stderr)
                    m["ncu"] = kb_ncu.parse_csv(n.stdout)
                    if PROMPT_NCU:
                        m["feedback"] = m["feedback"] + kb_ncu.feedback_lines(m["ncu"])
                except Exception as e:
                    (out_dir / f"ncu_{i}.log").write_text(repr(e))
            _log_eval({"type": "profile", "time": datetime.now().isoformat(timespec="seconds"), "dir": out_dir.name,
                       "file": src.name, "gpu": gpu, "problem": f"{level_str}/{prob.prob_id}",
                       "seconds": round(time.time() - t0, 1), "ok": bool(m["feedback"]), "feedback": m["feedback"]})
            _MEASURED[_code_key(code_str)] = m
            return m

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            list(pool.map(lambda a: _one(*a), enumerate(todo)))
        return [_MEASURED[_code_key(c)] for c in code_strs]

def main():
    prob_type = "kb-level1"
    prob_id = 1
    prob = Prob(prob_type, prob_id)
    files = glob.glob(str(SOLS_DIR / prob_type / f"{prob_id}_*.py"))
    code_strs = [pathlib.Path(file).read_text() for file in files]
    stats = KBEvalBackend().evaluate_code(prob, code_strs, "kernelbench")
    print(stats)

if __name__ == "__main__":
    main()
