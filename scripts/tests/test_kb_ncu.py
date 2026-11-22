# Tests for autocomp's kb_ncu.py (Nsight Compute counters for the plan prompt and the explain cards).
#   python -m pytest scripts/tests/test_kb_ncu.py -q
# Fixture: real `ncu --csv --page raw` output, one forward call of experiment 05's best L2 #25 kernel (TACC job 3604228).
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("kb_ncu", REPO / "autocomp/autocomp/backend/kernelbench/kb_ncu.py")
ncu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ncu)
CSV = (Path(__file__).parent / "fixtures" / "ncu_exp05_L2_25.csv").read_text()


def test_parse_real_csv():
    ks = ncu.parse_csv(CSV)
    assert [k["name"].split("(")[0] for k in ks] == ["void <unnamed>::screen_and_refine<0>", "<unnamed>::pack_weights"]
    k = ks[0]  # sorted by GPU time, longest first
    assert abs(k["ms"] - 4.49088) < 1e-6
    assert (k["dram_pct"], k["sm_pct"], k["occupancy_pct"], k["tensor_pct"]) == (8.17, 48.35, 28.47, 20.40)
    assert (k["l1_hit_pct"], k["l2_hit_pct"], k["regs"]) == (77.03, 71.04, 90)


def test_parse_no_kernels():
    assert ncu.parse_csv("==PROF== Connected to process 1\n==PROF== Disconnected from process 1\n") == []


def test_feedback_lines():
    fb = ncu.feedback_lines(ncu.parse_csv(CSV))
    assert fb[0].startswith("Nsight Compute counters")
    line = fb[1]
    assert "screen_and_refine" in line and "DRAM 8% of peak" in line and "SM 48%" in line
    assert "occupancy 28%" in line and "tensor pipe 20%" in line and "90 registers/thread" in line


def test_metrics_cover_parsed_fields():
    for m in ("gpu__time_duration.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
              "sm__warps_active.avg.pct_of_peak_sustained_active", "launch__registers_per_thread"):
        assert m in ncu.METRICS.split(",")


def test_command_profiles_one_call_only():
    cmd = ncu.command("ncu", "/env/python", "ref.py", "sol.py")
    assert cmd[0] == "ncu" and "--profile-from-start" in cmd and cmd[cmd.index("--profile-from-start") + 1] == "off"
    assert cmd[cmd.index("--metrics") + 1] == ncu.METRICS and cmd[-4:-2] == ["/env/python", ncu.__file__]
    assert cmd[-2:] == ["ref.py", "sol.py"] and "--csv" in cmd


def test_parse_after_program_output():
    # review: load_inline(verbose=True) / print() output comes before ncu's CSV on stdout
    noisy = "Using /tmp as PyTorch extensions root...\nLoading extension module softmax_custom...\n" + CSV
    assert len(ncu.parse_csv(noisy)) == 2


def test_parse_skips_truncated_rows_and_missing_time():
    lines = CSV.splitlines()
    head = [l for l in lines if l.startswith('"ID"')][0]
    cols = head.split('","')
    t = cols.index("gpu__time_duration.sum")
    rows = ncu.parse_csv(CSV.replace('"4490880"', '"n/a"') + '\n"2","123"')  # last row truncated (ncu timeout)
    assert len(rows) == 2 and any(k["ms"] is None for k in rows)
    assert all("?" in l or "ms" in l for l in ncu.feedback_lines(rows)[1:])  # no crash on ms=None
    assert t > 0


def test_unknown_time_unit_is_none_and_seconds_convert():
    sec = CSV.replace('"ns"', '"second"')
    ks = {k["name"].split("(")[0]: k for k in ncu.parse_csv(sec)}
    assert all(k["ms"] is not None for k in ks.values())
    odd = ncu.parse_csv(CSV.replace('"ns"', '"fortnight"'))
    assert all(k["ms"] is None for k in odd)


def test_command_leaves_clocks_alone():
    # review: ncu's default --clock-control base locks clocks for everyone on a shared GPU
    cmd = ncu.command("ncu", "py", "r.py", "s.py")
    assert cmd[cmd.index("--clock-control") + 1] == "none"
