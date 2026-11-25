# Was experiment 08's final-check eager time (13.0 ms, vs 20.8 ms during the search) lowered by the kernel turning on
# torch.backends.cudnn.benchmark for the whole process? Times one configuration per process, so nothing leaks:
#   python timing_check.py <ref.py> <kernel.py> <mode>
#   mode: ref | ref_bench | ref_compile | ref_compile_bench | kernel | kernel_nobench
# Timing as KB_TIMING_METHOD=cuda_event_sync: synchronize, one call between CUDA events, synchronize. 5 warm-up, 100 trials.
import importlib.util
import statistics
import sys

import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(ref_path, kernel_path, mode):
    ref = load(ref_path, "ref_mod")
    torch.backends.cudnn.benchmark = mode.endswith("_bench")
    torch.manual_seed(42)
    if mode.startswith("kernel"):
        model = load(kernel_path, "sol_mod").ModelNew(*ref.get_init_inputs()).cuda()
        if mode == "kernel_nobench":
            torch.backends.cudnn.benchmark = False  # undo the kernel's own setting
    else:
        model = ref.Model(*ref.get_init_inputs()).cuda()
        if "compile" in mode:
            model = torch.compile(model)
    torch.manual_seed(42)
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref.get_inputs()]
    times = []
    with torch.no_grad():
        for i in range(105):
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            model(*inputs)
            b.record()
            torch.cuda.synchronize()
            if i >= 5:
                times.append(a.elapsed_time(b))
    print(f"{mode:18s} cudnn.benchmark={torch.backends.cudnn.benchmark!s:5s} mean {statistics.mean(times):6.2f} ms  "
          f"median {statistics.median(times):6.2f} ms  min {min(times):6.2f} ms  ({torch.cuda.get_device_name()})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
