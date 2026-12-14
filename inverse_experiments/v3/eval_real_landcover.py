"""Phase 4 (Issue #7): Zero-Shot Evaluation on Real Satellite Land-Cover Rasters.

Evaluates our saved full-scale Inverse v3 models (trained strictly on synthetic
5-class `nlm_randomcluster`!) zero-shot on real-world satellite land-cover patches:
  - `podlasie_ccilc`: Real European ESA CCI-LC satellite land cover (Podlasie, Poland)
  - `augusta_nlcd`:   Real US USGS NLCD satellite land cover (Augusta, Georgia)

Tiles each raster into non-overlapping 32x32 and 64x64 patches, remaps observed
land-cover codes into <= 5 classes (CORINE Level-1 style), filters out trivial
single-class patches, and evaluates ForwardNetV3 + InverseNetV3 + Potts + Neural + Exact16.

Usage:
    python3 -m v3.eval_real_landcover \
        --raster-dir /content/work_real/rasters \
        --ckpt-dir /content \
        --out /content/out/eval_real_landcover.json \
        --save-samples /content/out/real_landcover_samples.npz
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
from v3.nlm_generators import remap_categorical_patch
from v3.train_forward_v3 import evaluate_forward


def extract_real_patches(csv_path, patch_size=32, max_patches=30, max_classes=5):
    """Load integer raster CSV, tile into non-overlapping patches, skip NaN/single-class tiles."""
    arr = np.loadtxt(csv_path, delimiter=",").astype(np.int32)
    H, W = arr.shape
    patches = []
    for r in range(0, H - patch_size + 1, patch_size):
        for c in range(0, W - patch_size + 1, patch_size):
            tile = arr[r:r + patch_size, c:c + patch_size]
            if (tile < 0).any():
                continue
            remapped, _ = remap_categorical_patch(tile, max_classes=max_classes)
            if len(np.unique(remapped)) < 2:
                continue  # skip trivial uniform tiles
            patches.append(canonical(remapped))
    if not patches:
        return np.zeros((0, patch_size, patch_size), dtype=np.int8)
    # Evenly sample across the full raster if more than max_patches
    if len(patches) > max_patches:
        idx = np.linspace(0, len(patches) - 1, max_patches).round().astype(int)
        patches = [patches[i] for i in idx]
    return np.stack(patches).astype(np.int8)


def eval_real_dataset(name, L_all, fwd, inv, refiner, norm, device):
    n = len(L_all)
    if n == 0:
        return None, {}
    M_all = np.stack([metric_maps_fast(ls) for ls in L_all])
    fwd_stats = evaluate_forward(fwd, L_all, M_all, norm, device=device)

    results = {"exact_input": [], "predicted_input": []}
    saved_true, saved_neu, saved_ex = [], [], []

    for i in range(n):
        ls_true, m_true = L_all[i], M_all[i]
        xe = torch.from_numpy(norm(m_true[None]))
        xp = fwd.predict_inverse_input(ls_true[None], device=device)

        for mode, x_in in (("exact_input", xe), ("predicted_input", xp)):
            row = {"idx": i, "n_classes": int(len(np.unique(ls_true)))}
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
                if len(saved_true) < 6:
                    saved_true.append(ls_true)
                    saved_neu.append(ls_neural)
                    saved_ex.append(ls_ex)

            results[mode].append(row)

    summary = dict(
        dataset=name,
        size=f"{L_all.shape[1]}x{L_all.shape[2]}",
        n_patches=n,
        mean_classes=round(float(np.mean([len(np.unique(l)) for l in L_all])), 2),
        forward=fwd_stats,
    )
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

    samples = {}
    if saved_true:
        samples[f"{name}_true"] = np.stack(saved_true)
        samples[f"{name}_neural"] = np.stack(saved_neu)
        samples[f"{name}_exact16"] = np.stack(saved_ex)
    return summary, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raster-dir", type=str, required=True)
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--save-samples", type=str, default="")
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

    all_summaries = {}
    all_samples = {}
    print(f"{'Dataset':22s} | {'N':>3s} | {'FwdR2':6s} | {'Old':6s} | {'Potts':6s} | {'Neu(E)':6s} | {'Ex16':6s} | {'Neu(P)':6s} | {'ShpOK':6s} | {'WinEx':7s}", flush=True)
    print("-" * 100, flush=True)

    for ds in ("podlasie_ccilc", "augusta_nlcd"):
        csv_p = os.path.join(args.raster_dir, f"{ds}.csv")
        if not os.path.exists(csv_p):
            continue
        for sz, max_p in ((32, 30), (64, 15)):
            L_all = extract_real_patches(csv_p, patch_size=sz, max_patches=max_p, max_classes=5)
            tag = f"{ds}_{sz}x{sz}"
            s, smp = eval_real_dataset(tag, L_all, fwd, inv, refiner, norm, device)
            if s is None:
                continue
            all_summaries[tag] = s
            all_samples.update(smp)
            ex, pr = s["exact_input"], s["predicted_input"]
            print(
                f"{tag:22s} | {s['n_patches']:3d} | {s['forward']['mean_r2']:.4f} | "
                f"{ex['v3_net_old_decode']['exact_layout']*100:5.1f}% | "
                f"{ex['potts_map']['exact_layout']*100:5.1f}% | "
                f"{ex['neural_refined']['exact_layout']*100:5.1f}% | "
                f"{ex['hybrid_exact16']['exact_layout']*100:5.1f}% | "
                f"{pr['neural_refined']['exact_layout']*100:5.1f}% | "
                f"{ex['neural_refined']['patch_shapes_all_right']*100:5.1f}% | "
                f"{ex['neural_refined']['windows_exact']*100:6.2f}%",
                flush=True,
            )

    out_obj = dict(elapsed_seconds=round(time.time() - t0, 1), datasets=all_summaries)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved real land-cover eval to {args.out} ({out_obj['elapsed_seconds']}s)", flush=True)
    if args.save_samples and all_samples:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_samples)), exist_ok=True)
        np.savez_compressed(args.save_samples, **all_samples)
        print(f"Saved sample patches to {args.save_samples}", flush=True)


if __name__ == "__main__":
    main()
