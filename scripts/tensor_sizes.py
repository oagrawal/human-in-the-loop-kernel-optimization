#!/usr/bin/env python3
"""Sizes of a KernelBench problem's inputs and intermediate tensors, for the current-kernel explanation
(experiment 14, kb_claims.current_text): "this kernel moves 1.06 GB, 2x the size of the input".

Runs the reference model on the meta device (no GPU, no memory) and records every torch function's output.
Keeps the largest distinct sizes (>= 5% of the largest, at most 4); a size shared by several tensors keeps the first
name (op outputs first, in program order: the conv output, not the add after it or an equal-sized input).

usage: envs/kb/bin/python scripts/tensor_sizes.py --out tensors.json --problem 2:25 [--problem L:ID ...]
"""
import argparse
import glob
import importlib.util
import inspect
import json
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

REPO = Path(__file__).resolve().parents[1]
KEEP, MIN_SHARE = 4, 0.05


class Record(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.out = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        res = func(*args, **(kwargs or {}))
        for t in res if isinstance(res, tuple) else (res,):
            if isinstance(t, torch.Tensor) and t.dim() > 0:
                self.out.append((f"the {getattr(func, '__name__', 'op')} output", t.numel() * t.element_size()))
        return res


def sizes(level, pid):
    path = glob.glob(str(REPO / f"KernelBench/KernelBench/level{level}/{pid}_*.py"))[0]
    spec = importlib.util.spec_from_file_location("ref", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    with torch.device("meta"):
        model, inputs = ref.Model(*ref.get_init_inputs()), ref.get_inputs()
        rec = Record()
        with torch.no_grad(), rec:
            model(*inputs)
    names = list(inspect.signature(model.forward).parameters)
    ins = [(f"the input {names[i]}" if i < len(names) else f"input {i + 1}", x.numel() * x.element_size())
           for i, x in enumerate(inputs) if isinstance(x, torch.Tensor)]
    tensors = rec.out + ins  # op outputs first: a tie keeps the op's name (the conv output, not an equal-sized input)
    out, seen = [], set()
    for name, b in sorted(tensors, key=lambda t: -t[1]):  # stable: the first name for a size wins
        if b not in seen:
            seen.add(b)
            out.append([name, b])
    top = max(b for _, b in out)
    return [t for t in out if t[1] >= MIN_SHARE * top][:KEEP]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--problem", action="append", required=True, help="L:ID, e.g. 2:25")
    a = p.parse_args()
    res = {f"L{l}_{i}": sizes(int(l), int(i)) for l, i in (x.split(":") for x in a.problem)}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
