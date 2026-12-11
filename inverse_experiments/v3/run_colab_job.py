#!/usr/bin/env -S colab run --gpu L4
"""Single-command end-to-end Colab GPU runner for Inverse v3 (Phases 1, 2A, 2B).

Run from your local desktop terminal (where WebSockets are allowed):
    colab run --gpu L4 inverse_experiments/v3/run_colab_job.py
    # or for full-scale training:
    colab run --gpu L4 inverse_experiments/v3/run_colab_job.py -- --preset full

Provisions an L4 GPU, runs dataset generation, ForwardNetV3, InverseNetV3,
ResidualRefinerV3, and full 32x32 / 64x64 / 128x128 evaluation, prints the complete
comparison table + JSON summaries to stdout, and automatically stops the VM when done!
"""
import argparse
import json
import os
import subprocess
import sys
import time


PRESETS = {
    "fast": dict(
        n_train32=6000, n_train64=1000,
        n_test32=200, n_test64=60, n_test128=20,
        eval_n32=100, eval_n64=40, eval_n128=20,
        fwd_epochs=35, fwd_width=512, fwd_blocks=8, fwd_bs=2048,
        inv_epochs=35, inv_base_c=96,
        ref_epochs=10, ref_base_c=96, ref_steps=120,
    ),
    "full": dict(
        n_train32=18000, n_train64=3000,
        n_test32=200, n_test64=60, n_test128=30,
        eval_n32=100, eval_n64=60, eval_n128=30,
        fwd_epochs=50, fwd_width=512, fwd_blocks=8, fwd_bs=2048,
        inv_epochs=50, inv_base_c=128,
        ref_epochs=16, ref_base_c=96, ref_steps=160,
    ),
}

V2_BASELINE = {
    "32x32":   {"exact_input": 0.865, "predicted_input": 0.825},
    "64x64":   {"exact_input": 0.533, "predicted_input": 0.583},
    "128x128": {"exact_input": 0.250, "predicted_input": 0.250},
}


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
    ap.add_argument("--work-dir", default="/content/work")
    args = ap.parse_args()
    cfg = PRESETS[args.preset]

    import torch
    print(f"=== LMUNet Inverse v3 ({args.preset.upper()}) ===", flush=True)
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), "| VRAM:",
              round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB", flush=True)
    print("CPUs:", os.cpu_count(), flush=True)

    repo = "/content/MasterThesisLMUNet"
    if not os.path.exists(repo):
        run_cmd(["git", "clone", "-b", "inverse-v3",
                 "https://github.com/JonathanGehret/MasterThesisLMUNet.git", repo], cwd="/content")
    else:
        run_cmd(["git", "-C", repo, "pull", "origin", "inverse-v3"], cwd="/content")

    run_cmd(["pip", "install", "-q", "ortools", "pytest"], cwd="/content")
    inv_dir = f"{repo}/inverse_experiments"
    run_cmd(["pytest", "v3/test_v3_local.py", "-v"], cwd=inv_dir)

    data_dir = f"{args.work_dir}/data"
    ckpt_dir = f"{args.work_dir}/checkpoints"
    out_dir = f"{args.work_dir}/out"
    for d in (data_dir, ckpt_dir, out_dir):
        os.makedirs(d, exist_ok=True)

    tr32 = f"{data_dir}/train32.npz"
    tr64 = f"{data_dir}/train64.npz"
    te32 = f"{data_dir}/test32.npz"
    te64 = f"{data_dir}/test64.npz"
    te128 = f"{data_dir}/test128.npz"
    norm = f"{data_dir}/normalizer_v3.npz"

    # 1. Generate datasets
    if not os.path.exists(tr32) or not os.path.exists(norm):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_train32"]), "--size", "32",
                 "--seed", "101", "--hard-frac", "0.5", "--out", tr32, "--save-normalizer", norm], cwd=inv_dir)
    if not os.path.exists(tr64):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_train64"]), "--size", "64",
                 "--seed", "102", "--hard-frac", "0.5", "--out", tr64], cwd=inv_dir)
    if not os.path.exists(te32):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_test32"]), "--size", "32",
                 "--seed", "201", "--hard-frac", "0.0", "--out", te32], cwd=inv_dir)
    if not os.path.exists(te64):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_test64"]), "--size", "64",
                 "--seed", "202", "--hard-frac", "0.0", "--out", te64], cwd=inv_dir)
    if not os.path.exists(te128):
        run_cmd(["python3", "-m", "v3.dataset_v3", "--n", str(cfg["n_test128"]), "--size", "128",
                 "--seed", "203", "--hard-frac", "0.0", "--out", te128], cwd=inv_dir)

    # 2. Train ForwardNetV3
    fwd_pt = f"{ckpt_dir}/forward_v3.pt"
    fwd_best = f"{ckpt_dir}/forward_v3_best.pt"
    run_cmd(["python3", "-m", "v3.train_forward_v3", "--train", tr32, tr64, "--val", te32,
             "--norm", norm, "--epochs", str(cfg["fwd_epochs"]), "--width", str(cfg["fwd_width"]),
             "--blocks", str(cfg["fwd_blocks"]), "--bs", str(cfg["fwd_bs"]),
             "--label-weight", "3.0", "--out", fwd_pt], cwd=inv_dir)

    # 3. Train InverseNetV3
    inv_pt = f"{ckpt_dir}/inverse_v3.pt"
    inv_best = f"{ckpt_dir}/inverse_v3_best.pt"
    run_cmd(["python3", "-m", "v3.train_inverse_v3", "--train32", tr32, "--train64", tr64,
             "--val", te32, "--norm", norm, "--forward", fwd_best,
             "--epochs", str(cfg["inv_epochs"]), "--base-c", str(cfg["inv_base_c"]),
             "--out", inv_pt], cwd=inv_dir)

    # 4. Train ResidualRefinerV3
    ref_pt = f"{ckpt_dir}/refiner_v3.pt"
    ref_best = f"{ckpt_dir}/refiner_v3_best.pt"
    run_cmd(["python3", "-m", "v3.train_refiner_v3", "--train32", tr32, "--train64", tr64,
             "--val", te32, "--norm", norm, "--forward", fwd_best,
             "--epochs", str(cfg["ref_epochs"]), "--base-c", str(cfg["ref_base_c"]),
             "--steps-per-ep", str(cfg["ref_steps"]),
             "--out", ref_pt], cwd=inv_dir)

    # 5. Evaluate all 3 sizes
    eval_paths = []
    for tag, te_p, n_ev in (("32", te32, cfg["eval_n32"]), ("64", te64, cfg["eval_n64"]), ("128", te128, cfg["eval_n128"])):
        ep = f"{out_dir}/eval{tag}_v3.json"
        eval_paths.append(ep)
        run_cmd(["python3", "-m", "v3.eval_v3", "--inverse", inv_best, "--forward", fwd_best,
                 "--refiner", ref_best, "--norm", norm, "--test", te_p, "--n", str(n_ev), "--out", ep], cwd=inv_dir)

    # 6. Print final comparison table vs v2 baseline
    print("\n================ FINAL COMPARISON VS V2 BASELINE ================", flush=True)
    header = f"{'Size':8} | {'Input':15} | {'v2+pol':7} | {'v3+old':7} | {'v3+CP':7} | {'v3+NeuB':7} | {'v3+Ex16':7} | {'WinEx(B)':8} | {'Lbl/Shp'}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    all_summaries = {}
    for ep in eval_paths:
        s = json.load(open(ep))["summary"]
        sz = s["size"]
        all_summaries[sz] = s
        for mode in ("exact_input", "predicted_input"):
            m = s[mode]
            v2 = f"{V2_BASELINE[sz][mode]*100:5.1f}%"
            old = f"{m.get('v3_net_old_decode', {}).get('exact_layout', 0)*100:5.1f}%"
            cp = f"{m['potts_map']['exact_layout']*100:5.1f}%"
            nb = f"{m['neural_refined']['exact_layout']*100:5.1f}%"
            ex = f"{m['hybrid_exact16']['exact_layout']*100:5.1f}%" if "hybrid_exact16" in m else "   -  "
            we = f"{m['neural_refined']['windows_exact']*100:6.2f}%"
            err = f"{m['neural_refined']['n_label_only_errors']}/{m['neural_refined']['n_shape_errors']}"
            print(f"{sz:8} | {mode:15} | {v2:7} | {old:7} | {cp:7} | {nb:7} | {ex:7} | {we:8} | {err}", flush=True)
    print("\n=== FULL SUMMARY JSON ===", flush=True)
    print(json.dumps(all_summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
