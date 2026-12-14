#!/usr/bin/env -S colab run --gpu L4
"""Phase 4 (Issue #7): Universal Multi-Generator + Variable-Class Inverse v3 Training & Eval.

Trains ForwardNetV3, InverseNetV3, and ResidualRefinerV3 on a diverse mix of ALL 5 NLM
families (randomcluster, gaussianfield, fbm, mosaic, percolation) AND variable class counts
k in {2, 3, 4, 5}, then benchmarks directly against the single-generator model on:
  1. All 7 cross-generator & variable-class suites (32x32, n=30/suite)
  2. Real European (ESA CCI-LC Podlasie) & US (USGS NLCD Augusta) satellite land cover!

Usage:
    colab run --gpu L4 --keep -s lmunet-univ --timeout 0 inverse_experiments/v3/run_colab_universal.py
"""
import argparse
import json
import os
import subprocess
import time


def run_cmd(cmd, cwd="/content"):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    print(f"<<< Finished in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/work_univ")
    args = ap.parse_args()

    import torch
    print("=== LMUNet Phase 4: Universal Multi-Generator + Variable-k Inverse v3 ===", flush=True)
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    repo = "/content/MasterThesisLMUNet"
    if not os.path.exists(repo):
        run_cmd(["git", "clone", "-b", "main",
                 "https://github.com/JonathanGehret/MasterThesisLMUNet.git", repo])
    else:
        run_cmd(["git", "-C", repo, "pull", "origin", "main"])

    run_cmd(["pip", "install", "-q", "ortools"])
    run_cmd(["apt-get", "update", "-qq"])
    run_cmd(["apt-get", "install", "-y", "-qq", "r-cran-terra", "r-cran-landscapemetrics"])

    inv_dir = f"{repo}/inverse_experiments"
    data_dir = f"{args.work_dir}/data"
    ckpt_dir = f"{args.work_dir}/checkpoints"
    out_dir = f"{args.work_dir}/out"
    raster_dir = f"{args.work_dir}/rasters"
    for d in (data_dir, ckpt_dir, out_dir, raster_dir):
        os.makedirs(d, exist_ok=True)

    tr32 = f"{data_dir}/train32_univ.npz"
    tr64 = f"{data_dir}/train64_univ.npz"
    te32 = f"{data_dir}/test32_univ.npz"
    norm = f"{ckpt_dir}/normalizer_v3.npz"

    # 1. Generate multi-generator + variable-class (k in {2,3,4,5}) datasets
    if not os.path.exists(tr32) or not os.path.exists(norm):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", "8000", "--size", "32",
                 "--seed", "701", "--family", "mixed", "--n-classes", "0",
                 "--out", tr32, "--save-normalizer", norm], cwd=inv_dir)
    if not os.path.exists(tr64):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", "1500", "--size", "64",
                 "--seed", "702", "--family", "mixed", "--n-classes", "0",
                 "--out", tr64], cwd=inv_dir)
    if not os.path.exists(te32):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", "150", "--size", "32",
                 "--seed", "801", "--family", "mixed", "--n-classes", "0",
                 "--out", te32], cwd=inv_dir)

    # 2. Train Universal ForwardNetV3, InverseNetV3, and ResidualRefinerV3
    fwd_pt = f"{ckpt_dir}/forward_v3.pt"
    fwd_best = f"{ckpt_dir}/forward_v3_best.pt"
    run_cmd(["python3", "-m", "v3.train_forward_v3", "--train", tr32, tr64, "--val", te32,
             "--norm", norm, "--epochs", "35", "--width", "512", "--blocks", "8",
             "--bs", "2048", "--label-weight", "3.0", "--out", fwd_pt], cwd=inv_dir)

    inv_pt = f"{ckpt_dir}/inverse_v3.pt"
    inv_best = f"{ckpt_dir}/inverse_v3_best.pt"
    run_cmd(["python3", "-m", "v3.train_inverse_v3", "--train32", tr32, "--train64", tr64,
             "--val", te32, "--norm", norm, "--forward", fwd_best,
             "--epochs", "40", "--base-c", "96", "--out", inv_pt], cwd=inv_dir)

    ref_pt = f"{ckpt_dir}/refiner_v3.pt"
    ref_best = f"{ckpt_dir}/refiner_v3_best.pt"
    run_cmd(["python3", "-m", "v3.train_refiner_v3", "--train32", tr32, "--train64", tr64,
             "--val", te32, "--norm", norm, "--forward", fwd_best,
             "--epochs", "10", "--base-c", "96", "--steps-per-ep", "120", "--out", ref_pt], cwd=inv_dir)

    # 3. Evaluate on all 7 cross-generator + variable-k suites (32x32)
    xgen_json = f"{out_dir}/eval_univ_xgen_32.json"
    run_cmd(["python3", "-m", "v3.eval_cross_generator", "--ckpt-dir", ckpt_dir,
             "--size", "32", "--n", "30", "--out", xgen_json], cwd=inv_dir)

    # 4. Evaluate on real European (ESA CCI-LC) & US (USGS NLCD) satellite land-cover rasters!
    run_cmd(["Rscript", "v3/export_real_rasters.R", raster_dir], cwd=inv_dir)
    real_json = f"{out_dir}/eval_univ_real_landcover.json"
    real_smp = f"{out_dir}/univ_real_samples.npz"
    run_cmd(["python3", "-m", "v3.eval_real_landcover", "--raster-dir", raster_dir,
             "--ckpt-dir", ckpt_dir, "--out", real_json, "--save-samples", real_smp], cwd=inv_dir)

    print("\n=== UNIVERSAL CROSS-GENERATOR JSON ===", flush=True)
    print(json.dumps(json.load(open(xgen_json)), indent=2), flush=True)
    print("\n=== UNIVERSAL REAL SATELLITE JSON ===", flush=True)
    print(json.dumps(json.load(open(real_json)), indent=2), flush=True)


if __name__ == "__main__":
    main()
