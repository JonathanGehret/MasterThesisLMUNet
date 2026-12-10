#!/usr/bin/env -S colab run --gpu L4
"""Single-command Colab GPU runner for Phase 3 (Issue #6): MaskGIT (k=1..56) across diverse NLMs.

Generates a mixed multi-family dataset (randomcluster, gaussianfield, fbm, mosaic, percolation),
trains MaskGITNetV3 with k=1..56 random metric-channel & spatial dropout, and evaluates:
  - 1-metric dense maps -> landscapes (contag, shdi, ai, ed)
  - 1-metric global scalar -> diverse landscapes
  - 5-metric global (eco_5) -> diverse landscapes
  - 64x64 spatial gradient (left fragmented -> right connected)
  - Full 56 dense metrics -> reconstruction

Usage:
    colab run --gpu L4 --keep -s lmunet-mg --timeout 0 inverse_experiments/v3/run_colab_maskgit.py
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
    ap.add_argument("--preset", choices=["fast", "full"], default="fast")
    ap.add_argument("--work-dir", default="/content/work_maskgit")
    args = ap.parse_args()

    cfg = dict(
        n_train32=4000, n_train64=800, n_test32=100,
        epochs=40, base_c=96,
    ) if args.preset == "fast" else dict(
        n_train32=16000, n_train64=3000, n_test32=150,
        epochs=70, base_c=128,
    )

    import torch
    print(f"=== LMUNet Phase 3 MaskGIT ({args.preset.upper()}, k=1..56, 5 NLM families) ===", flush=True)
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

    # 1. Generate diverse 5-family NLM datasets
    if not os.path.exists(tr32) or not os.path.exists(norm):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_train32"]), "--size", "32",
                 "--seed", "301", "--family", "mixed", "--out", tr32, "--save-normalizer", norm], cwd=inv_dir)
    if not os.path.exists(tr64):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_train64"]), "--size", "64",
                 "--seed", "302", "--family", "mixed", "--out", tr64], cwd=inv_dir)
    if not os.path.exists(te32):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_test32"]), "--size", "32",
                 "--seed", "401", "--family", "mixed", "--out", te32], cwd=inv_dir)

    # 2. Train MaskGITNetV3 (k=1..56, dense + global + spatial gradient)
    mg_pt = f"{ckpt_dir}/maskgit_v3.pt"
    run_cmd(["python3", "-m", "v3.train_maskgit_v3", "--train32", tr32, "--train64", tr64,
             "--val", te32, "--norm", norm, "--epochs", str(cfg["epochs"]),
             "--base-c", str(cfg["base_c"]), "--out", mg_pt], cwd=inv_dir)

    # 3. Evaluate all regimes (1-metric dense/global, eco_5 global, 64x64 gradient, full 56)
    ev_json = f"{out_dir}/maskgit_eval_v3.json"
    ev_smp = f"{out_dir}/maskgit_samples_v3.npz"
    run_cmd(["python3", "-m", "v3.eval_maskgit_v3", "--ckpt", mg_pt, "--norm", norm,
             "--test", te32, "--n-maps", "12", "--out", ev_json, "--save-samples", ev_smp], cwd=inv_dir)

    print("\n=== MASKGIT EVALUATION SUMMARY JSON ===", flush=True)
    print(json.dumps(json.load(open(ev_json)), indent=2), flush=True)


if __name__ == "__main__":
    main()
