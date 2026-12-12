#!/usr/bin/env -S colab run
"""Single-command Colab CPU runner for Phase 4 (Issue #7): R landscapemetrics parity check.

Runs on a standard CPU Colab VM (virtually zero compute-unit cost!):
  1. Exports 6 deterministic test landscapes + Python lsm_metrics.py reference maps.
  2. Installs R `terra` + `landscapemetrics` (via fast Ubuntu r2u/CRAN binaries if needed).
  3. Runs `r_parity_reference.R` (landscapemetrics::window_lsm on all 56 lsm_l_* metrics).
  4. Compares Python vs R outputs with automatic hectare/density unit-scaling checks and
     prints the complete parity report JSON.

Usage:
    colab run --timeout 0 inverse_experiments/v3/run_colab_r_parity.py
"""
import json
import os
import subprocess
import time


def run_cmd(cmd, cwd="/content", check=True):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    print(f"<<< Finished in {time.time() - t0:.1f}s (rc={rc})", flush=True)
    return rc


def main():
    repo = "/content/MasterThesisLMUNet"
    if not os.path.exists(repo):
        run_cmd(["git", "clone", "-b", "inverse-v3",
                 "https://github.com/JonathanGehret/MasterThesisLMUNet.git", repo])
    else:
        run_cmd(["git", "-C", repo, "pull", "origin", "inverse-v3"])

    inv_dir = f"{repo}/inverse_experiments"
    case_dir = "/content/work_r_parity/cases"
    report_path = "/content/work_r_parity/r_parity_report.json"
    os.makedirs(case_dir, exist_ok=True)

    # 1. Export 6 deterministic test cases + Python reference metrics
    run_cmd(["python3", "-m", "v3.r_parity_check", "--export-cases", case_dir], cwd=inv_dir)

    # 2. Ensure R + terra + landscapemetrics are installed (Colab already has Rscript!)
    rc = run_cmd(["Rscript", "-e", "stopifnot(requireNamespace('terra', quietly=TRUE), requireNamespace('landscapemetrics', quietly=TRUE))"], check=False)
    if rc != 0:
        # Install fast system GDAL/GEOS/PROJ + R packages via Posit Package Manager binary repo for Ubuntu
        run_cmd(["apt-get", "update", "-qq"])
        run_cmd(["apt-get", "install", "-y", "-qq", "r-cran-terra", "libgdal-dev", "libgeos-dev", "libproj-dev"], check=False)
        run_cmd([
            "Rscript", "-e",
            "options(repos=c(CRAN='https://packagemanager.posit.co/cran/__linux__/jammy/latest')); "
            "if (!requireNamespace('terra', quietly=TRUE)) install.packages('terra', Ncpus=4); "
            "if (!requireNamespace('landscapemetrics', quietly=TRUE)) install.packages('landscapemetrics', Ncpus=4)"
        ])

    # 3. Run R landscapemetrics::window_lsm reference
    run_cmd(["Rscript", "v3/r_parity_reference.R", case_dir], cwd=inv_dir)

    # 4. Compare Python vs R across all 56 metrics
    run_cmd(["python3", "-m", "v3.r_parity_check", "--compare", case_dir, "--out", report_path], cwd=inv_dir)

    print("\n=== FULL R PARITY REPORT JSON ===", flush=True)
    print(json.dumps(json.load(open(report_path)), indent=2), flush=True)


if __name__ == "__main__":
    main()
