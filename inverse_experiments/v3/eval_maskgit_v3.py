"""Phase 3 (Issue #6): Comprehensive Evaluation of MaskGITNetV3 across Conditioning Regimes.

Evaluates a single trained MaskGITNetV3 on:
  1. Single-metric dense moving-window maps (k=1): contag, shdi, ai, ed -> landscape
     (reports exact global MAE, 5x5 moving-window MAE, and pairwise structural diversity)
  2. Single-metric global scalar targets (k=1): contag, shdi, ai, ed -> diverse landscapes
  3. 5-metric global ecological targets (eco_5: contag, ed, pd, shdi, ai) -> diverse landscapes
  4. Spatial gradient (left fragmented -> right connected) on 64x64
  5. Full 56 dense metrics -> near-exact reconstruction

Usage:
    python3 -m v3.eval_maskgit_v3 \
        --ckpt /content/work/checkpoints/maskgit_v3.pt \
        --norm /content/work/data/normalizer_v3.npz \
        --test /content/work/data/test32_mixed.npz \
        --out /content/work/out/maskgit_eval_v3.json \
        --save-samples /content/work/out/maskgit_samples_v3.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.dataset_v3 import NormalizerV3, metric_maps_fast
from v3.identifiability_sweep import METRIC_SUBSETS
from v3.maskgit_v3 import MaskGITNetV3, sample_maskgit
from v3.models_v3 import load_ckpt_safe
from v3.train_maskgit_v3 import pairwise_diversity


def _eval_dense_subset(model, L_test, M_test, x_all, metric_names, device, n_maps=12, n_samples=4, steps=18, temp=0.8):
    idxs = [METRICS.index(m) for m in metric_names]
    B, _, H, W = x_all.shape
    n = min(n_maps, B)
    global_errs = {m: [] for m in metric_names}
    win_errs = {m: [] for m in metric_names}
    divs = []
    saved = []

    for i in range(n):
        tgt_g = compute_metrics(L_test[i])
        mv = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        mn = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        om = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        mf = torch.zeros((n_samples, 1, H, W), dtype=torch.float32)
        for c in idxs:
            mv[:, c] = x_all[i, c]
            mn[:, c] = x_all[i, 56 + c]
            om[:, c] = 1.0

        gen = sample_maskgit(model, mv, mn, om, mf, steps=steps, temperature=temp, choice_temp=4.0, device=device)
        divs.append(pairwise_diversity(gen))
        if i < 2:
            saved.append(gen)

        for g in gen:
            gm = compute_metrics(g)
            for m in metric_names:
                if not (np.isnan(tgt_g[m]) or np.isnan(gm[m])):
                    global_errs[m].append(abs(gm[m] - tgt_g[m]))
            # Moving-window MAE on first sample per map for speed
        gm_map = metric_maps_fast(gen[0]).astype(np.float32)
        tm_map = M_test[i].astype(np.float32)
        for m, c in zip(metric_names, idxs):
            ok = (~np.isnan(gm_map[c])) & (~np.isnan(tm_map[c]))
            if ok.any():
                win_errs[m].append(float(np.abs(gm_map[c][ok] - tm_map[c][ok]).mean()))

    return dict(
        n_maps=n,
        n_samples=n_samples,
        mean_diversity=round(float(np.mean(divs)), 4),
        global_mae={m: round(float(np.mean(v)), 4) if v else None for m, v in global_errs.items()},
        window_5x5_mae={m: round(float(np.mean(v)), 4) if v else None for m, v in win_errs.items()},
    ), (np.stack(saved) if saved else None)


def _eval_global_subset(model, L_test, x_all, metric_names, device, n_maps=12, n_samples=4, steps=18, temp=1.0):
    idxs = [METRICS.index(m) for m in metric_names]
    B, _, H, W = x_all.shape
    n = min(n_maps, B)
    global_errs = {m: [] for m in metric_names}
    divs = []
    saved = []

    for i in range(n):
        tgt_g = compute_metrics(L_test[i])
        mv = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        mn = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        om = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        mf = torch.ones((n_samples, 1, H, W), dtype=torch.float32)
        valid_i = (1.0 - x_all[i, 56:]).clamp(min=0.0)
        for c in idxs:
            denom = valid_i[c].sum().clamp(min=1.0)
            mv[:, c] = (x_all[i, c] * valid_i[c]).sum() / denom
            om[:, c] = 1.0

        gen = sample_maskgit(model, mv, mn, om, mf, steps=steps, temperature=temp, choice_temp=4.5, device=device)
        divs.append(pairwise_diversity(gen))
        if i < 2:
            saved.append(gen)
        for g in gen:
            gm = compute_metrics(g)
            for m in metric_names:
                if not (np.isnan(tgt_g[m]) or np.isnan(gm[m])):
                    global_errs[m].append(abs(gm[m] - tgt_g[m]))

    return dict(
        n_maps=n,
        n_samples=n_samples,
        mean_diversity=round(float(np.mean(divs)), 4),
        global_mae={m: round(float(np.mean(v)), 4) if v else None for m, v in global_errs.items()},
    ), (np.stack(saved) if saved else None)


def _eval_spatial_gradient(model, norm, device, size=64, n_samples=4):
    """Left = fragmented (contag=25, ed=1.0, ai=45) -> Right = connected (contag=45, ed=0.25, ai=88)."""
    left = {"contag": 25.0, "ed": 1.0, "ai": 45.0}
    right = {"contag": 45.0, "ed": 0.25, "ai": 88.0}
    mv = torch.zeros((n_samples, 56, size, size), dtype=torch.float32)
    mn = torch.zeros((n_samples, 56, size, size), dtype=torch.float32)
    om = torch.zeros((n_samples, 56, size, size), dtype=torch.float32)
    mf = torch.ones((n_samples, 1, size, size), dtype=torch.float32)
    alpha = torch.linspace(0.0, 1.0, size).view(1, 1, size)
    for m in left:
        idx = METRICS.index(m)
        vl = (np.sign(left[m]) * np.log1p(abs(left[m])) - norm.mu[idx]) / norm.sd[idx]
        vr = (np.sign(right[m]) * np.log1p(abs(right[m])) - norm.mu[idx]) / norm.sd[idx]
        mv[:, idx] = (1.0 - alpha) * float(vl) + alpha * float(vr)
        om[:, idx] = 1.0

    gen = sample_maskgit(model, mv, mn, om, mf, steps=20, temperature=1.0, choice_temp=4.5, device=device)
    left_vals = {m: [] for m in left}
    right_vals = {m: [] for m in left}
    for g in gen:
        gl = compute_metrics(g[:, :size // 2])
        gr = compute_metrics(g[:, size // 2:])
        for m in left:
            if not np.isnan(gl[m]):
                left_vals[m].append(float(gl[m]))
            if not np.isnan(gr[m]):
                right_vals[m].append(float(gr[m]))

    return dict(
        size=size,
        n_samples=n_samples,
        targets=dict(left=left, right=right),
        mean_diversity=round(pairwise_diversity(gen), 4),
        achieved_left={m: round(float(np.mean(v)), 3) if v else None for m, v in left_vals.items()},
        achieved_right={m: round(float(np.mean(v)), 3) if v else None for m, v in right_vals.items()},
    ), gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--test", type=str, required=True)
    ap.add_argument("--n-maps", type=int, default=12)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--save-samples", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NormalizerV3.load(args.norm)
    ckpt = load_ckpt_safe(args.ckpt, map_location=device)
    model = MaskGITNetV3(n_metrics=56, base_c=ckpt["base_c"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    d = np.load(args.test)
    L_test, M_test = d["landscapes"][:args.n_maps], d["metrics"][:args.n_maps]
    x_all = torch.from_numpy(norm(M_test))

    report = {"test": args.test, "n_maps": len(L_test), "single_metric_dense": {}, "single_metric_global": {}}
    sample_bank = {"ground_truth": L_test[:2]}

    for m in ("contag", "cohesion", "shdi", "ai", "ed"):
        res_d, smp_d = _eval_dense_subset(model, L_test, M_test, x_all, [m], device, n_maps=args.n_maps)
        report["single_metric_dense"][m] = res_d
        if smp_d is not None:
            sample_bank[f"dense_1m_{m}"] = smp_d
        res_g, smp_g = _eval_global_subset(model, L_test, x_all, [m], device, n_maps=args.n_maps)
        report["single_metric_global"][m] = res_g
        if smp_g is not None:
            sample_bank[f"global_1m_{m}"] = smp_g
        print(f"[1-metric {m:6s}] dense: win_mae={res_d['window_5x5_mae'][m]} g_mae={res_d['global_mae'][m]} div={res_d['mean_diversity']} | "
              f"global: g_mae={res_g['global_mae'][m]} div={res_g['mean_diversity']}", flush=True)

    res_eco5, smp_eco5 = _eval_global_subset(model, L_test, x_all, METRIC_SUBSETS["eco_5"], device, n_maps=args.n_maps)
    report["global_eco5"] = res_eco5
    if smp_eco5 is not None:
        sample_bank["global_eco5"] = smp_eco5
    print(f"[5-metric eco_5 global] div={res_eco5['mean_diversity']} mae={res_eco5['global_mae']}", flush=True)

    res_grad, smp_grad = _eval_spatial_gradient(model, norm, device, size=64, n_samples=4)
    report["spatial_gradient_64x64"] = res_grad
    sample_bank["gradient_64x64"] = smp_grad
    print(f"[Gradient 64x64] left={res_grad['achieved_left']} -> right={res_grad['achieved_right']} div={res_grad['mean_diversity']}", flush=True)

    res_56, smp_56 = _eval_dense_subset(model, L_test, M_test, x_all, METRICS, device, n_maps=min(6, args.n_maps), n_samples=2, temp=0.3)
    # Keep concise summary for all 56
    report["full_56_dense"] = dict(
        n_maps=res_56["n_maps"],
        mean_diversity=res_56["mean_diversity"],
        eco5_window_mae={m: res_56["window_5x5_mae"][m] for m in METRIC_SUBSETS["eco_5"]},
        eco5_global_mae={m: res_56["global_mae"][m] for m in METRIC_SUBSETS["eco_5"]},
    )
    if smp_56 is not None:
        sample_bank["dense_56"] = smp_56
    print(f"[Full 56 dense] div={res_56['mean_diversity']} eco5_win_mae={report['full_56_dense']['eco5_window_mae']}", flush=True)

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved MaskGIT evaluation report to {args.out}", flush=True)
    if args.save_samples:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_samples)), exist_ok=True)
        np.savez_compressed(args.save_samples, **sample_bank)
        print(f"Saved sample landscapes to {args.save_samples}", flush=True)


if __name__ == "__main__":
    main()
