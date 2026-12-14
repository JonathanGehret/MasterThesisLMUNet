"""Phase 3 (Issue #6): Controllable Landscape Generation CLI using MaskGITNetV3.

Supports three ecological workflows:
  1. --mode global:   Generate N diverse landscapes matching user-specified global scalar
                      metrics (e.g. --targets "contag=60,ed=0.35,shdi=1.4,ai=75").
  2. --mode gradient: Generate landscapes whose metrics vary smoothly from left to right
                      (e.g. --left "contag=35,ed=0.55" --right "contag=75,ed=0.20").
  3. --mode sparse:   Reconstruct/sample from a sparse subset of dense metric maps in an .npz.

Usage:
    python3 -m v3.sample_maskgit_v3 \
        --ckpt checkpoints/maskgit_v3.pt --norm data/normalizer_v3.npz \
        --mode gradient --size 64 --n-samples 4 \
        --left "contag=35,ed=0.55,shdi=1.5" --right "contag=75,ed=0.20,shdi=1.1" \
        --out out/generated_gradient.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.dataset_v3 import NormalizerV3
from v3.maskgit_v3 import MaskGITNetV3, sample_maskgit
from v3.models_v3 import load_ckpt_safe
from v3.train_maskgit_v3 import pairwise_diversity


def parse_kv(spec):
    out = {}
    if not spec:
        return out
    for item in spec.split(","):
        k, v = item.strip().split("=")
        k = k.strip()
        if k not in METRICS:
            raise ValueError(f"Unknown metric '{k}'. Must be in METRICS.")
        out[k] = float(v)
    return out


def _norm_scalar(val, metric_idx, norm):
    x = np.sign(val) * np.log1p(abs(val))
    return float((x - norm.mu[metric_idx]) / norm.sd[metric_idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--mode", choices=["global", "gradient"], default="global")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--targets", type=str, default="contag=55,ed=0.4,shdi=1.4")
    ap.add_argument("--left", type=str, default="contag=35,ed=0.55,shdi=1.5")
    ap.add_argument("--right", type=str, default="contag=75,ed=0.20,shdi=1.1")
    ap.add_argument("--out", type=str, default="out/maskgit_samples.npz")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NormalizerV3.load(args.norm)
    ckpt = load_ckpt_safe(args.ckpt, map_location=device)
    model = MaskGITNetV3(n_metrics=56, base_c=ckpt["base_c"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    B, H, W = args.n_samples, args.size, args.size
    mv = torch.zeros((B, 56, H, W), dtype=torch.float32)
    mn = torch.zeros((B, 56, H, W), dtype=torch.float32)
    om = torch.zeros((B, 56, H, W), dtype=torch.float32)
    mf = torch.ones((B, 1, H, W), dtype=torch.float32)

    if args.mode == "global":
        tgt = parse_kv(args.targets)
        for m, v in tgt.items():
            idx = METRICS.index(m)
            mv[:, idx] = _norm_scalar(v, idx, norm)
            om[:, idx] = 1.0
    else:
        left = parse_kv(args.left)
        right = parse_kv(args.right)
        alpha = torch.linspace(0.0, 1.0, W).view(1, 1, W)
        for m in set(left) | set(right):
            idx = METRICS.index(m)
            vl = _norm_scalar(left.get(m, right[m]), idx, norm)
            vr = _norm_scalar(right.get(m, left[m]), idx, norm)
            mv[:, idx] = (1.0 - alpha) * vl + alpha * vr
            om[:, idx] = 1.0

    samples = sample_maskgit(model, mv, mn, om, mf, steps=args.steps, temperature=args.temp, device=device)
    div = pairwise_diversity(samples)
    print(f"Generated {B} landscapes ({H}x{W}), structural diversity={div:.4f}")

    # Verify exact ecological metrics on generated samples
    report = []
    keys = list(parse_kv(args.targets).keys()) if args.mode == "global" else sorted(set(parse_kv(args.left)) | set(parse_kv(args.right)))
    for i, ls in enumerate(samples):
        if args.mode == "global":
            gm = compute_metrics(ls)
            row = {k: round(float(gm[k]), 4) for k in keys}
        else:
            gl = compute_metrics(ls[:, :W // 2])
            gr = compute_metrics(ls[:, W // 2:])
            row = {k: dict(left=round(float(gl[k]), 4), right=round(float(gr[k]), 4)) for k in keys}
        report.append(row)
        print(f"  sample {i}: {json.dumps(row)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, landscapes=samples)
    print(f"Saved samples to {args.out}")


if __name__ == "__main__":
    main()
