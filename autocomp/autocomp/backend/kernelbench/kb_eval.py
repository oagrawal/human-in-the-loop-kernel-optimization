import pathlib
import glob
import subprocess
from typing import List
import os
import uuid  # LOCAL PATCH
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

class KBEvalBackend(EvalBackend):
    def get_backend_specific_rules(self) -> list[str]:
        return [
            "All generated code should be contained in a single Python file (inline CUDA code is allowed).",
            "When using torch.utils.cpp_extension load() or load_inline(), make sure to place C++ code in cpp_sources and CUDA code in cuda_sources.",
            "Only class ModelNew will be imported during evaluation. Feel free to define other variables, functions, or classes, but make sure they are used by ModelNew.",
        ] + ([] if os.environ.get("AUTOCOMP_KB_PROMPT") == "1" else [  # LOCAL PATCH: KernelBench's example uses `functions`
            "Do not use the `function` argument of load_inline(), make a PYBIND11 binding instead.",
        ])

    def evaluate_code(self, prob: Prob, code_strs: list[str], simulator: str) -> List[dict]:
        level_str = prob.prob_type.split("-")[1]
        ref_file = glob.glob(f"{KERNELBENCH_DIR}/KernelBench/{level_str}/{prob.prob_id}_*.py")[0]
        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # LOCAL PATCH: unique across parallel runs; AUTOCOMP_EVAL_DIR keeps a run's eval files next to its other outputs
        eval_root = pathlib.Path(os.environ.get("AUTOCOMP_EVAL_DIR") or pathlib.Path(__file__).parent / "tmp_files")
        tmp_dir = eval_root / f"kb_eval_{timestamp}_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for i, code_str in enumerate(code_strs):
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
            logger.info(f"Running command: {' '.join(cmd)} from cwd {KERNELBENCH_DIR}")
            try:
                result = subprocess.run(cmd, cwd=KERNELBENCH_DIR, check=False, capture_output=True, text=True, timeout=KB_EVAL_TIMEOUT)  # LOCAL PATCH
            except Exception as e:
                logger.info(f"Error running command: {e}")
                results.append({"correct": False})
                continue
            stdout = result.stdout
            output_file = tmp_dir / f"output_{i}.txt"
            output_file.write_text(stdout + "\n=== stderr ===\n" + result.stderr)  # LOCAL PATCH: keep errors
            if " runtime_stats={'mean':" not in stdout:
                logger.info(f"Kernel did not pass correctness for code {i}")
                results.append({"correct": False})
            else:
                latency = float(stdout.split(" runtime_stats={'mean': ")[-1].split(",")[0])
                logger.info(f"Kernel passed correctness for code {i}, latency: {latency}")
                results.append({"correct": True, "latency": latency})
        return results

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
