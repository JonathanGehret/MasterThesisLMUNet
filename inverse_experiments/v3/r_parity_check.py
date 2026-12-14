"""Phase 4 (Issue #7): Python vs. R landscapemetrics::window_lsm Parity Suite.

Exports deterministic test landscapes (including edge cases: uniform single-class,
2-class checkerboard, fragmented randomcluster, smooth gaussianfield, Voronoi mosaic,
and variable k=3), computes Python lsm_metrics.py reference maps, and compares against
R landscapemetrics::window_lsm outputs produced by r_parity_reference.R.

Usage:
    # Step 1: Export test cases + Python reference metrics
    python3 -m v3.r_parity_check --export-cases out/r_parity_cases

    # Step 2 (anywhere R + landscapemetrics + terra are installed):
    Rscript v3/r_parity_reference.R out/r_parity_cases

    # Step 3: Compare Python vs R outputs with automatic unit-scaling checks
    python3 -m v3.r_parity_check --compare out/r_parity_cases --out out/r_parity_report.json
"""
import argparse
import json
import os
import sys

import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS
from make_dataset import metric_maps
from v3.nlm_generators import nlm_gaussianfield, nlm_mosaic, nlm_randomcluster

# Known unit conversion factors between Python cell=1 units and R landscapemetrics
# (where cell=1m x 1m -> area in hectares = 1e-4, densities per 100 ha = 1e6, etc.)
KNOWN_R_SCALE = {
    "ta": 1e-4,
    "tca": 1e-4,
    "area_mn": 1e-4,
    "area_sd": 1e-4,
    "core_mn": 1e-4,
    "core_sd": 1e-4,
    "mesh": 1e-4,
    "pd": 1e6,
    "prd": 1e6,
    "dcad": 1e6,
    "ed": 1e4,
}


def build_parity_cases():
    """Return dict of {name: (H, W) int8 landscape} covering normal & edge cases."""
    rng = np.random.default_rng(42)
    cases = {}
    # 1. Single-class uniform (all-NaN diversity/contagion edge case)
    cases["uniform_1class"] = np.zeros((12, 12), dtype=np.int8)
    # 2. 2-class checkerboard (max edge density, 1-pixel patches)
    yy, xx = np.indices((12, 12))
    cases["checkerboard_2class"] = ((yy + xx) % 2).astype(np.int8)
    # 3. 3-class randomcluster (variable k < 5)
    cases["randomcluster_k3"] = nlm_randomcluster(16, p=0.30, n_classes=3, rng=rng)
    # 4. 5-class fragmented randomcluster (peak hardness regime)
    cases["randomcluster_k5_frag"] = nlm_randomcluster(16, p=0.25, n_classes=5, rng=rng)
    # 5. 5-class smooth Gaussian field
    cases["gaussianfield_k5"] = nlm_gaussianfield(16, autocorr_range=2.5, n_classes=5, rng=rng)
    # 6. 5-class Voronoi mosaic
    cases["mosaic_k5"] = nlm_mosaic(16, n_germs=14, n_classes=5, rng=rng)
    return cases


def export_cases(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cases = build_parity_cases()
    for name, grid in cases.items():
        np.savetxt(os.path.join(out_dir, f"{name}_grid.csv"), grid, fmt="%d", delimiter=",")
        py_m = metric_maps(grid).astype(np.float64)
        np.savez_compressed(os.path.join(out_dir, f"{name}_py.npz"), grid=grid, metrics=py_m)
    print(f"Exported {len(cases)} parity test cases to {out_dir}")
    print(f"Next: run `Rscript v3/r_parity_reference.R {out_dir}` where R+landscapemetrics is installed.")


def compare_cases(case_dir, report_out=""):
    py_files = sorted(f for f in os.listdir(case_dir) if f.endswith("_py.npz"))
    if not py_files:
        raise FileNotFoundError(f"No *_py.npz files in {case_dir}")

    per_metric = {m: dict(nan_mismatch=0, n_valid=0, max_raw_diff=0.0, max_scaled_diff=0.0, ratios=[])
                  for m in METRICS}
    missing_r = 0

    for pf in py_files:
        name = pf[:-7]
        d = np.load(os.path.join(case_dir, pf))
        py_m = d["metrics"].astype(np.float64)
        for k, m in enumerate(METRICS):
            r_csv = os.path.join(case_dir, f"{name}_r_{m}.csv")
            if not os.path.exists(r_csv):
                missing_r += 1
                continue
            r_arr = np.loadtxt(r_csv, delimiter=",")
            p_arr = py_m[k]
            p_nan = np.isnan(p_arr)
            r_nan = np.isnan(r_arr)
            st = per_metric[m]
            st["nan_mismatch"] += int((p_nan != r_nan).sum())
            both_ok = (~p_nan) & (~r_nan)
            if both_ok.any():
                pv = p_arr[both_ok]
                rv = r_arr[both_ok]
                st["n_valid"] += int(both_ok.sum())
                st["max_raw_diff"] = max(st["max_raw_diff"], float(np.max(np.abs(pv - rv))))
                scale = KNOWN_R_SCALE.get(m, 1.0)
                st["max_scaled_diff"] = max(st["max_scaled_diff"], float(np.max(np.abs(pv * scale - rv))))
                nz = np.abs(pv) > 1e-8
                if nz.any():
                    st["ratios"].append(float(np.median(rv[nz] / pv[nz])))

    summary = {}
    for m, st in per_metric.items():
        med_ratio = float(np.median(st["ratios"])) if st["ratios"] else None
        summary[m] = dict(
            n_valid=st["n_valid"],
            nan_mismatch=st["nan_mismatch"],
            expected_r_scale=KNOWN_R_SCALE.get(m, 1.0),
            observed_median_r_over_py=round(med_ratio, 6) if med_ratio is not None else None,
            max_raw_diff=round(st["max_raw_diff"], 6),
            max_scaled_diff=round(st["max_scaled_diff"], 6),
            parity_ok=bool(st["nan_mismatch"] == 0 and st["max_scaled_diff"] < 1e-2),
        )

    n_ok = sum(v["parity_ok"] for v in summary.values())
    print(f"R parity summary: {n_ok}/{len(METRICS)} metrics within tolerance (missing R csvs: {missing_r})")
    for m, v in summary.items():
        if not v["parity_ok"] and v["n_valid"] > 0:
            print(f"  DIFF {m:12s}: nan_mis={v['nan_mismatch']} max_scaled={v['max_scaled_diff']} ratio={v['observed_median_r_over_py']}")

    if report_out:
        os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
        with open(report_out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved R parity report to {report_out}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-cases", type=str, default="")
    ap.add_argument("--compare", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.export_cases:
        export_cases(args.export_cases)
    if args.compare:
        compare_cases(args.compare, args.out)


if __name__ == "__main__":
    main()
