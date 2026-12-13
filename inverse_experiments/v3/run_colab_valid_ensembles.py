#!/usr/bin/env -S colab run --gpu L4
"""Single-command Colab GPU runner for Phase 3C (Issue #9): CFG MaskGIT + Valid Ensembles.

1. Generates 6,000 (32x32) + 1,000 (64x64) mixed 5-family NLM training maps (with fixed NLMR randomcluster!).
2. Trains MaskGITNetV3 with 10% unconditional dropout (enabling Classifier-Free Guidance) for 50 epochs.
3. Runs `valid_ensemble_v3.py` (CFG=2.0 + boundary-preserving exact polish) to generate 6 maximally
   diverse VERIFIED-VALID 32x32 landscapes for each of 6 weak->strong single metrics:
   pr, np, lpi, shdi, ed, contag.

Usage:
    colab run --gpu L4 --keep -s lmunet-mg9 --timeout 0 inverse_experiments/v3/run_colab_valid_ensembles.py
"""
import argparse
import json
import os
import subprocess
import time


def run_cmd(cmd, cwd):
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
    ap.add_argument("--work-dir", default="/content/work_mg9")
    args = ap.parse_args()

    import torch
    print("=== LMUNet Phase 3C: CFG MaskGIT + Verified-Valid Ensembles ===", flush=True)
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    repo = "/content/MasterThesisLMUNet"
    if not os.path.exists(repo):
        run_cmd(["git", "clone", "-b", "inverse-v3",
                 "https://github.com/JonathanGehret/MasterThesisLMUNet.git", repo], cwd="/content")
    else:
        run_cmd(["git", "-C", repo, "pull", "origin", "inverse-v3"], cwd="/content")

    inv_dir = f"{repo}/inverse_experiments"
    data_dir = f"{args.work_dir}/data"
    ckpt_dir = f"{args.work_dir}/checkpoints"
    out_dir = f"{args.work_dir}/out"
    for d in (data_dir, ckpt_dir, out_dir):
        os.makedirs(d, exist_ok=True)

    tr32 = f"{data_dir}/train32_mixed.npz"
    tr64 = f"{data_dir}/train64_mixed.npz"
    te32 = f"{data_dir}/test32_mixed.npz"
    norm = f"{data_dir}/normalizer_mixed.npz"

    if not os.path.exists(tr32) or not os.path.exists(norm):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", "6000", "--size", "32",
                 "--seed", "501", "--family", "mixed", "--out", tr32, "--save-normalizer", norm], cwd=inv_dir)
    if not os.path.exists(tr64):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", "1000", "--size", "64",
                 "--seed", "502", "--family", "mixed", "--out", tr64], cwd=inv_dir)
    if not os.path.exists(te32):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", "100", "--size", "32",
                 "--seed", "601", "--family", "mixed", "--out", te32], cwd=inv_dir)

    mg_pt = f"{ckpt_dir}/maskgit_cfg_v3.pt"
    run_cmd(["python3", "-m", "v3.train_maskgit_v3", "--train32", tr32, "--train64", tr64,
             "--val", te32, "--norm", norm, "--epochs", "50", "--base-c", "96", "--out", mg_pt], cwd=inv_dir)

    ens_json = f"{out_dir}/valid_ensembles_v3.json"
    ens_npz = f"{out_dir}/valid_ensembles_v3.npz"
    run_cmd(["python3", "-m", "v3.valid_ensemble_v3", "--ckpt", mg_pt, "--norm", norm,
             "--size", "32", "--n-candidates", "24", "--n-keep", "6", "--cfg-scale", "2.0",
             "--out", ens_json, "--save-samples", ens_npz], cwd=inv_dir)

    print("\n=== VALID ENSEMBLES SUMMARY JSON ===", flush=True)
    print(json.dumps(json.load(open(ens_json)), indent=2), flush=True)


if __name__ == "__main__":
    main()
