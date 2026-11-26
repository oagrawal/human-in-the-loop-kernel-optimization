# LOCAL PATCH (new file, explainability): Nsight Compute counters for one forward call of a KernelBench solution.
# With AUTOCOMP_KB_NCU=1, kb_eval.get_hw_feedback() runs, per profiled kernel:
#   ncu --profile-from-start off --csv --page raw --metrics <METRICS> python kb_ncu.py <ref_file.py> <solution.py>
# This file's main() runs 3 warm-up calls, then exactly one call between torch.cuda.profiler.start() / stop(), so
# ncu profiles that call's kernels only. parse_csv() / feedback_lines() turn ncu's CSV into the plan prompt's lines.
# Clocks are left alone (--clock-control none), so times are comparable to normal runs on that GPU.
# Stdlib only at import (scripts/tests/test_kb_ncu.py loads it without torch).
import csv
import io
import sys

FIELDS = {  # parsed field -> ncu metric
    "ms": "gpu__time_duration.sum",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "tensor_pct": "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "regs": "launch__registers_per_thread",
    "dram_bytes": "dram__bytes.sum",
    # LOCAL PATCH (experiment 10): counters for kb_claims.py's bank_conflicts_down / instructions_down
    "bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "instructions": "smsp__inst_executed.sum",
}
METRICS = ",".join(FIELDS.values())
TOP = 4
_MS_PER = {"ns": 1e-6, "nsecond": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0, "s": 1e3,
           "second": 1e3}


def _num(s):
    s = (s or "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def parse_csv(text: str) -> list:
    """[{name, ms, dram_pct, ...}] per profiled kernel launch, longest first. ncu's raw CSV: '==PROF==' lines, a
    header row starting with "ID", a units row, then one row per kernel launch. The program's own stdout (e.g.
    load_inline build messages) may come first. Truncated rows are skipped; unknown time units give ms None."""
    rows = [r for r in csv.reader(io.StringIO(text)) if r and not r[0].startswith("==")]
    start = next((i for i, r in enumerate(rows) if r[0] == "ID" and "Kernel Name" in r), None)
    if start is None or len(rows) < start + 3:
        return []
    head, units = rows[start], rows[start + 1]
    col = {c: i for i, c in enumerate(head)}
    out = []
    for r in rows[start + 2:]:
        if len(r) != len(head):
            continue
        k = {"name": r[col["Kernel Name"]]}
        for f, m in FIELDS.items():
            v = _num(r[col[m]]) if m in col else None
            if v is not None and f == "ms":
                per = _MS_PER.get(units[col[m]] if col[m] < len(units) else "")
                v = None if per is None else v * per
            if v is not None and f == "regs":
                v = int(v)
            k[f] = v
        out.append(k)
    out.sort(key=lambda k: -(k["ms"] or 0))
    return out


def _pct(v):
    return "?" if v is None else f"{v:.0f}%"


def feedback_lines(kernels: list, top: int = TOP) -> list:
    if not kernels:
        return []
    fb = ["Nsight Compute counters for one forward call (achieved, as % of this GPU's peak):"]
    for k in kernels[:top]:
        name = k["name"] if len(k["name"]) <= 90 else k["name"][:87] + "..."
        ms = "?" if k["ms"] is None else f"{k['ms']:.2f}"
        fb.append(f"{name}: {ms} ms, DRAM {_pct(k['dram_pct'])} of peak, SM {_pct(k['sm_pct'])}, "
                  f"occupancy {_pct(k['occupancy_pct'])}, tensor pipe {_pct(k['tensor_pct'])}, "
                  f"L1 hit {_pct(k['l1_hit_pct'])}, L2 hit {_pct(k['l2_hit_pct'])}, {k['regs']} registers/thread")
    return fb


def command(ncu_bin: str, python: str, ref_path: str, sol_path: str) -> list:
    # --clock-control none: ncu's default locks the GPU to base clocks, which would slow anyone else sharing it
    return [ncu_bin, "--profile-from-start", "off", "--clock-control", "none", "--csv", "--page", "raw", "--metrics", METRICS,
            python, __file__, ref_path, sol_path]


def main(ref_path, sol_path):
    import importlib.util
    import torch

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    ref, sol = load(ref_path, "ref_mod"), load(sol_path, "sol_mod")
    torch.manual_seed(42)
    model = sol.ModelNew(*ref.get_init_inputs()).cuda()
    torch.manual_seed(42)
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref.get_inputs()]
    with torch.no_grad():
        for _ in range(3):
            model(*inputs)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        model(*inputs)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()


if __name__ == "__main__":
    main(*sys.argv[1:3])
