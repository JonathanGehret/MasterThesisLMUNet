"""Phase 4 (Issue #7): Zero-Shot Cross-Generator & Variable-Class Transfer Evaluation.

Evaluates the full-scale Inverse v3 models (trained strictly on 5-class `nlm_randomcluster`)
on:
  1. In-distribution baseline: `randomcluster` (k=5)
  2. 4 unseen NLM families (k=5): `gaussianfield`, `fbm`, `mosaic`, `percolation`
  3. Variable class counts: `randomcluster` (k=3) and `gaussianfield` (k=3)

Reports ForwardNetV3 R2 + full InverseNetV3 -> Potts MAP -> Neural Refiner -> Exact16
exact layout accuracy, window exactness, and shape accuracy per family!

Usage:
    python3 -m v3.eval_cross_generator \
        --ckpt-dir /content/work_xgen/checkpoints \
        --size 32 --n 40 --out /content/work_xgen/eval_xgen_32.json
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

from decode import decode_avg
from enumerate_preimages import canonical
from v3.dataset_v3 import NormalizerV3, metric_maps_fast
from v3.decoder_v3 import decode_potts_map, polish_syndrome_exact_16, polish_syndrome_neural
from v3.eval_v3 import score_landscape
from v3.models_v3 import (
    ForwardNetV3,
    InverseNetV3,
    ResidualRefinerV3,
    load_ckpt_safe,
    predict_affinities_tta,
    refine_iterative_neural,
)
from v3.nlm_generators import sample_diverse_landscape
from v3.train_forward_v3 import evaluate_forward


TEST_SUITES = [
    ("randomcluster_k5", "randomcluster", 5),
    ("gaussianfield_k5", "gaussianfield", 5),
    ("fbm_k5", "fbm", 5),
    ("mosaic_k5", "mosaic", 5),
    ("percolation_k5", "percolation", 5),
    ("randomcluster_k3", "randomcluster", 3),
    ("gaussianfield_k3", "gaussianfield", 3),
]


def eval_one_suite(name, family, k_classes, size, n_maps, seed, fwd, inv, refiner, norm, device):
    rng = np.random.default_rng(seed)
    L_list, M_list = [], []
    for _ in range(n_maps):
        ls, _ = sample_diverse_landscape(size, family=family, n_classes=k_classes, rng=rng)
        ls = canonical(ls)
        L_list.append(ls)
        M_list.append(metric_maps_fast(ls))
    L_all = np.stack(L_list)
    M_all = np.stack(M_list)

    # 1. ForwardNetV3 zero-shot transfer R2
    fwd_stats = evaluate_forward(fwd, L_all, M_all, norm, device=device)

    # 2. Inverse pipeline zero-shot transfer (exact_input & predicted_input)
    results = {"exact_input": [], "predicted_input": []}
    for i in range(n_maps):
        ls_true, m_true = L_all[i], M_all[i]
        xe = torch.from_numpy(norm(m_true[None]))
        xp = fwd.predict_inverse_input(ls_true[None], device=device)

        for mode, x_in in (("exact_input", xe), ("predicted_input", xp)):
            row = {}
            p_raw = predict_affinities_tta(inv, x_in, device=device, use_tta=False)[0]
            p_tta = predict_affinities_tta(inv, x_in, device=device, use_tta=True)[0]

            ls_old = decode_avg(p_raw)[0][0]
            row["v3_net_old_decode"] = score_landscape(ls_old, ls_true, m_true)

            ls_potts, _ = decode_potts_map(p_tta, use_cpsat=True, time_limit_s=2.0)
            row["potts_map"] = score_landscape(ls_potts, ls_true, m_true)

            ls_neural = ls_potts
            if refiner is not None:
                ls_neural = refine_iterative_neural(ls_neural, x_in[0], fwd, refiner, steps=2, device=device)
            ls_neural, _ = polish_syndrome_neural(ls_neural, x_in[0], fwd, device=device)
            row["neural_refined"] = score_landscape(ls_neural, ls_true, m_true)

            if mode == "exact_input":
                ls_ex, _ = polish_syndrome_exact_16(ls_neural, m_true)
                row["hybrid_exact16"] = score_landscape(ls_ex, ls_true, m_true)

            results[mode].append(row)

    summary = dict(name=name, family=family, n_classes=k_classes, size=f"{size}x{size}", n=n_maps, forward=fwd_stats)
    for mode in ("exact_input", "predicted_input"):
        rows = results[mode]
        stages = [st for st in ("v3_net_old_decode", "potts_map", "neural_refined", "hybrid_exact16") if st in rows[0]]
        summary[mode] = {}
        for st in stages:
            summary[mode][st] = dict(
                exact_layout=round(float(np.mean([r[st]["exact_layout"] for r in rows])), 4),
                windows_exact=round(float(np.mean([r[st]["windows_all_metrics_exact"] for r in rows])), 5),
                patch_shapes_all_right=round(float(np.mean([r[st]["patch_shapes_all_right"] for r in rows])), 4),
                n_label_only_errors=int(sum(r[st]["label_only_error"] for r in rows)),
                n_shape_errors=int(sum(r[st]["shape_error"] for r in rows)),
            )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NormalizerV3.load(os.path.join(args.ckpt_dir, "normalizer_v3.npz"))

    fckpt = load_ckpt_safe(os.path.join(args.ckpt_dir, "forward_v3_best.pt"), map_location=device)
    fwd = ForwardNetV3(width=fckpt["width"], n_blocks=fckpt["n_blocks"]).to(device)
    fwd.load_state_dict(fckpt["state_dict"]); fwd.eval()

    ickpt = load_ckpt_safe(os.path.join(args.ckpt_dir, "inverse_v3_best.pt"), map_location=device)
    inv = InverseNetV3(c_in=112, base_c=ickpt["base_c"]).to(device)
    inv.load_state_dict(ickpt["state_dict"]); inv.eval()

    rpath = os.path.join(args.ckpt_dir, "refiner_v3_best.pt")
    refiner = None
    if os.path.exists(rpath):
        rckpt = load_ckpt_safe(rpath, map_location=device)
        refiner = ResidualRefinerV3(c_in=342, base_c=rckpt["base_c"]).to(device)
        refiner.load_state_dict(rckpt["state_dict"]); refiner.eval()

    print(f"[Cross-Generator Eval] size={args.size}x{args.size}, n={args.n}/family, device={device}", flush=True)
    all_res = {}
    print(f"{'Suite':18s} | {'FwdR2':6s} | {'Old':6s} | {'Potts':6s} | {'Neu(E)':6s} | {'Ex16':6s} | {'Neu(P)':6s} | {'ShpOK':6s} | {'WinEx':7s}")
    print("-" * 88)
    for idx, (name, fam, k) in enumerate(TEST_SUITES):
        s = eval_one_suite(name, fam, k, args.size, args.n, args.seed + idx * 100, fwd, inv, refiner, norm, device)
        all_res[name] = s
        ex = s["exact_input"]
        pr = s["predicted_input"]
        print(
            f"{name:18s} | {s['forward']['mean_r2']:.4f} | "
            f"{ex['v3_net_old_decode']['exact_layout']*100:5.1f}% | "
            f"{ex['potts_map']['exact_layout']*100:5.1f}% | "
            f"{ex['neural_refined']['exact_layout']*100:5.1f}% | "
            f"{ex['hybrid_exact16']['exact_layout']*100:5.1f}% | "
            f"{pr['neural_refined']['exact_layout']*100:5.1f}% | "
            f"{ex['neural_refined']['patch_shapes_all_right']*100:5.1f}% | "
            f"{ex['neural_refined']['windows_exact']*100:6.2f}%",
            flush=True,
        )

    out_obj = dict(size=f"{args.size}x{args.size}", n_per_suite=args.n, elapsed_seconds=round(time.time() - t0, 1), suites=all_res)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved cross-generator evaluation to {args.out} ({out_obj['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
