"""Full apples-to-apples evaluation + Step 0 Part B error taxonomy for Inverse v3.

Compares every stage side-by-side on exact metrics AND ForwardNetV3 predicted metrics:
  1. InverseNetV3 (no TTA) + old decode_avg (v2 decoder)
  2. InverseNetV3 (8x D4 TTA) + Phase 2A Potts MAP (CP-SAT / Tabu)
  3. + Phase 2B Path B: ResidualRefinerV3 + 16-metric Neural Syndrome Polish (strictly neural!)
  4. + Phase 2B Path A: Fast 16-metric Exact Syndrome Verifier (hybrid exact!)

Also prints Step 0 Part B Error Taxonomy (how many failures are shape/outline errors vs.
pure label-only errors on right outlines).

Usage:
    python3 -m v3.eval_v3 \
        --inverse checkpoints/inverse_v3_best.pt \
        --forward checkpoints/forward_v3_best.pt \
        --refiner checkpoints/refiner_v3_best.pt \
        --norm data/normalizer_v3.npz \
        --test data/test128_v3.npz --n 12 \
        --out out/eval128_v3.json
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
from enumerate_preimages import local_partition
from error_types import same_patch_partition
from evaluate import metric_match
from v3.dataset_v3 import NormalizerV3
from v3.decoder_v3 import decode_potts_map, polish_syndrome_exact_16, polish_syndrome_neural
from v3.models_v3 import (
    ForwardNetV3,
    InverseNetV3,
    ResidualRefinerV3,
    load_ckpt_safe,
    predict_affinities_tta,
    refine_iterative_neural,
)


def score_landscape(pred_ls, true_ls, target_m):
    exact_layout = (local_partition(pred_ls.astype(np.int8)) == local_partition(true_ls.astype(np.int8)))
    w_exact, m_exact = metric_match(pred_ls.astype(np.int8), target_m)
    shapes_ok, _, _ = same_patch_partition(true_ls.astype(np.int8), pred_ls.astype(np.int8))
    return dict(
        exact_layout=bool(exact_layout),
        windows_all_metrics_exact=float(w_exact),
        metric_values_exact=float(m_exact),
        patch_shapes_all_right=bool(shapes_ok),
        label_only_error=bool((not exact_layout) and shapes_ok),
        shape_error=bool((not exact_layout) and (not shapes_ok)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inverse", type=str, required=True)
    ap.add_argument("--forward", type=str, required=True)
    ap.add_argument("--refiner", type=str, default="")
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--test", type=str, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cpsat-time", type=float, default=4.0)
    ap.add_argument("--skip-old-decoder", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NormalizerV3.load(args.norm)

    fckpt = load_ckpt_safe(args.forward, map_location=device)
    fwd = ForwardNetV3(width=fckpt["width"], n_blocks=fckpt["n_blocks"]).to(device)
    fwd.load_state_dict(fckpt["state_dict"])
    fwd.eval()

    ickpt = load_ckpt_safe(args.inverse, map_location=device)
    inv = InverseNetV3(c_in=112, base_c=ickpt["base_c"]).to(device)
    inv.load_state_dict(ickpt["state_dict"])
    inv.eval()

    refiner = None
    if args.refiner and os.path.exists(args.refiner):
        rckpt = load_ckpt_safe(args.refiner, map_location=device)
        refiner = ResidualRefinerV3(c_in=342, base_c=rckpt["base_c"]).to(device)
        refiner.load_state_dict(rckpt["state_dict"])
        refiner.eval()

    d = np.load(args.test)
    L_all = d["landscapes"][:args.n]
    M_all = d["metrics"][:args.n]
    n = len(L_all)
    H, W = L_all.shape[1], L_all.shape[2]
    print(f"[Eval v3] {args.test}: n={n} ({H}x{W}), device={device}, refiner={refiner is not None}", flush=True)

    results = {"exact_input": [], "predicted_input": []}

    for i in range(n):
        ls_true, m_true = L_all[i], M_all[i]
        xe = torch.from_numpy(norm(m_true[None]))
        xp = fwd.predict_inverse_input(ls_true[None], device=device)

        for mode, x_in in (("exact_input", xe), ("predicted_input", xp)):
            row = {"idx": i}
            # 1. Network probabilities (no TTA vs 8x D4 TTA)
            t0 = time.time()
            p_raw = predict_affinities_tta(inv, x_in, device=device, use_tta=False)[0]
            p_tta = predict_affinities_tta(inv, x_in, device=device, use_tta=True)[0]
            row["tta_seconds"] = round(time.time() - t0, 3)

            # Optional ablation: old v2 decode_avg on raw probs
            if not args.skip_old_decoder:
                ls_old = decode_avg(p_raw)[0][0]
                row["v3_net_old_decode"] = score_landscape(ls_old, ls_true, m_true)

            # 2. Phase 2A: 8x TTA + Joint Potts MAP (CP-SAT / Tabu)
            ls_potts, dec_info = decode_potts_map(p_tta, use_cpsat=True, time_limit_s=args.cpsat_time)
            row["potts_map"] = score_landscape(ls_potts, ls_true, m_true)
            row["potts_info"] = dec_info

            # 3. Phase 2B Path B: Pure Neural Refiner + 16-Metric Syndrome Neural Polish
            ls_neural = ls_potts
            t_ref = time.time()
            if refiner is not None:
                ls_neural = refine_iterative_neural(ls_neural, x_in[0], fwd, refiner, steps=2, device=device)
            ls_neural, pol_info = polish_syndrome_neural(ls_neural, x_in[0], fwd, device=device)
            row["neural_refined"] = score_landscape(ls_neural, ls_true, m_true)
            row["neural_refine_seconds"] = round(time.time() - t_ref, 3)

            # 4. Phase 2B Path A: Fast 16-Metric Exact Syndrome Verifier (only meaningful on exact_input)
            if mode == "exact_input":
                ls_ex, ex_info = polish_syndrome_exact_16(ls_neural, m_true)
                row["hybrid_exact16"] = score_landscape(ls_ex, ls_true, m_true)
                row["exact16_info"] = ex_info

            results[mode].append(row)

        r_e = results["exact_input"][-1]
        r_p = results["predicted_input"][-1]
        print(
            f"  [{i + 1:02d}/{n}] exact_in: potts={int(r_e['potts_map']['exact_layout'])} "
            f"neural={int(r_e['neural_refined']['exact_layout'])} "
            f"exact16={int(r_e['hybrid_exact16']['exact_layout'])} "
            f"(win={r_e['hybrid_exact16']['windows_all_metrics_exact']:.4f}) | "
            f"pred_in: potts={int(r_p['potts_map']['exact_layout'])} "
            f"neural={int(r_p['neural_refined']['exact_layout'])} "
            f"(win={r_p['neural_refined']['windows_all_metrics_exact']:.4f})",
            flush=True,
        )

    # Aggregate summary + Step 0 Part B error taxonomy
    summary = {"test": args.test, "n": n, "size": f"{H}x{W}"}
    for mode in ("exact_input", "predicted_input"):
        rows = results[mode]
        stages = [k for k in ("v3_net_old_decode", "potts_map", "neural_refined", "hybrid_exact16") if k in rows[0]]
        summary[mode] = {}
        for st in stages:
            summary[mode][st] = {
                "exact_layout": round(float(np.mean([r[st]["exact_layout"] for r in rows])), 4),
                "windows_exact": round(float(np.mean([r[st]["windows_all_metrics_exact"] for r in rows])), 5),
                "patch_shapes_all_right": round(float(np.mean([r[st]["patch_shapes_all_right"] for r in rows])), 4),
                "n_label_only_errors": int(sum(r[st]["label_only_error"] for r in rows)),
                "n_shape_errors": int(sum(r[st]["shape_error"] for r in rows)),
            }

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "per_map": results}, f, indent=2)
        print(f"Saved detailed results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
