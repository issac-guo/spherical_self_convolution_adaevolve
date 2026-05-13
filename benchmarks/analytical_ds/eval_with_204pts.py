#!/usr/bin/env python3
"""Evaluate analytical program with slope evaluator metrics on the 132-point dataset."""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
PROGRAM_PATH = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else BASE_DIR / "initial_program.py"
DATASET_PATH = BASE_DIR / "dataset" / "figure1_132point_84plus_n20_n30_n40_n50.json"
REFERENCE_PROGRAM_PATH = BASE_DIR / "method6_gegenbauer.py"

# --- Scoring constants (from slope evaluator) ---
REF_TIME_SECONDS = 4.227439709000464
MAX_RATIO = 5.0
MAX_SCALING_SCORE = 10.0
COMBINED_ACCURACY_WEIGHT = 0.5
COMBINED_SPEED_WEIGHT = 0.4
COMBINED_SCALING_WEIGHT = 0.1


def load_dataset(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    samples = []
    for s in raw.get("samples", []):
        ref_val = s.get("reference_value", s.get("I"))
        if ref_val is None or not math.isfinite(float(ref_val)):
            continue
        samples.append({
            "N": int(s["N"]),
            "alpha": float(s["alpha"]),
            "reference_value": float(ref_val),
        })
    return samples


def run_all_in_process(program_path, samples):
    """Run all samples in a single subprocess, return (values, per_n_times, total_time)."""
    import tempfile, subprocess, os

    with tempfile.TemporaryDirectory() as td:
        # Write samples to a temp JSON file
        samples_file = Path(td) / "samples.json"
        samples_file.write_text(json.dumps(samples))

        script = f"""
import json, math, time, sys, types

# Load source and execute in a named module to support dataclasses + __future__ annotations
source = open({str(program_path)!r}).read()
mod = types.ModuleType("candidate_module")
mod.__file__ = {str(program_path)!r}
mod.__package__ = ""
sys.modules["candidate_module"] = mod
exec(compile(source, {str(program_path)!r}, "exec"), mod.__dict__)
get_solution = mod.get_solution

with open({str(samples_file)!r}) as f:
    samples = json.load(f)

values = []
per_n = {{}}
total = 0.0
for s in samples:
    t0 = time.perf_counter()
    v = float(get_solution(float(s["N"]), float(s["alpha"])))
    dt = time.perf_counter() - t0
    total += dt
    nk = str(int(s["N"]))
    per_n[nk] = per_n.get(nk, 0.0) + dt
    values.append(v)

print(json.dumps({{"values": values, "per_n": per_n, "total": total}}))
"""
        sp = Path(td) / "run.py"
        sp.write_text(script)
        env = os.environ.copy()
        r = subprocess.run(["/opt/anaconda3/bin/python3.12", str(sp)], capture_output=True, text=True, timeout=1800, env=env, cwd=td)
        if r.returncode != 0:
            print("STDERR:", r.stderr[:2000])
            raise RuntimeError("Run failed")
        data = json.loads(r.stdout.strip())
    return data["values"], {int(k): v for k, v in data["per_n"].items()}, data["total"]


def calc_accuracy(predictions, references):
    total_err = 0.0
    n = len(predictions)
    for p, r in zip(predictions, references):
        if not math.isfinite(p):
            total_err += 1.0
            continue
        d = abs(p) + abs(r)
        if d < 1e-12:
            total_err += 0.0
        else:
            total_err += abs(p - r) / d
    return 1.0 - total_err / n


def calc_speed(total_time):
    ratio = min(REF_TIME_SECONDS / total_time, MAX_RATIO)
    return ratio / MAX_RATIO


def calc_scaling(per_n_times, ref_per_n_times):
    def fit_slope(pn):
        ns = np.array(sorted(pn.keys()), dtype=float)
        ts = np.array([pn[int(n)] for n in ns])
        if len(ns) < 2 or np.any(ts <= 0):
            return None
        slope, _ = np.polyfit(ns, np.log(ts), 1)
        return float(slope)

    s_cand = fit_slope(per_n_times)
    s_ref = fit_slope(ref_per_n_times)
    if s_cand is None or s_ref is None:
        return 0.0
    if math.isclose(s_cand, 0.0, abs_tol=1e-15):
        return 1.0 if s_ref > 0 else 0.0
    return min(s_ref / s_cand, MAX_SCALING_SCORE) / MAX_SCALING_SCORE


if __name__ == "__main__":
    print(f"Loading dataset: {DATASET_PATH}")
    samples = load_dataset(DATASET_PATH)
    print(f"  {len(samples)} samples, N values: {sorted(set(s['N'] for s in samples))}")

    print(f"\nRunning candidate: {PROGRAM_PATH.name}")
    vals, per_n, total_t = run_all_in_process(PROGRAM_PATH, samples)
    print(f"  Total time: {total_t:.4f}s")

    refs = [s["reference_value"] for s in samples]
    accuracy = calc_accuracy(vals, refs)
    speed = calc_speed(total_t)

    print(f"\nRunning reference: {REFERENCE_PROGRAM_PATH.name}")
    _, ref_per_n, ref_total_t = run_all_in_process(REFERENCE_PROGRAM_PATH, samples)
    print(f"  Total time: {ref_total_t:.4f}s")

    scaling = calc_scaling(per_n, ref_per_n)
    combined = COMBINED_ACCURACY_WEIGHT * accuracy + COMBINED_SPEED_WEIGHT * speed + COMBINED_SCALING_WEIGHT * scaling

    print(f"\n{'='*50}")
    print(f"accuracy_score:  {accuracy:.6f}")
    print(f"speed_score:     {speed:.6f}")
    print(f"scaling_score:   {scaling:.6f}")
    print(f"combined_score:  {combined:.6f}")
    print(f"  (= {COMBINED_ACCURACY_WEIGHT}×acc + {COMBINED_SPEED_WEIGHT}×speed + {COMBINED_SCALING_WEIGHT}×scaling)")
    print(f"{'='*50}")
