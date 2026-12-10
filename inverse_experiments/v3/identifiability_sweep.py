"""Phase 3 (Issue #6): Identifiability & Phase-Transition Sweep.

Quantifies where unique exact reconstruction transitions into underdetermined
multi-solution landscape generation as we:
  1. Drop metric channels: 56 -> 20 -> 16 (label) -> 10 -> 5 -> 3 key ecological metrics.
  2. Enlarge window size: 5x5 -> 9x9 -> global landscape metrics (32x32).
  3. Compare across all 5 NLM families (randomcluster, gaussianfield, fbm, mosaic, percolation).

Usage:
    python3 -m v3.identifiability_sweep --n-maps 150 --size 32 --out out/phase3_identifiability.json
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.nlm_generators import NLM_FAMILIES, sample_diverse_landscape
from v3.symmetry import LABEL_METRICS, canonical_windows_s5_d4

METRIC_SUBSETS = {
    "all_56": list(METRICS),
    "top_20": [
        "ai", "area_mn", "area_sd", "cohesion", "contag", "division", "ed", "ent",
        "iji", "lpi", "lsi", "mesh", "np", "pd", "pladj", "pr", "shape_mn",
        "shdi", "sidi", "te",
    ],
    "label_16": list(LABEL_METRICS),
    "eco_10": ["contag", "ed", "pd", "shdi", "sidi", "ai", "lsi", "pr", "iji", "pladj"],
    "eco_5": ["contag", "ed", "pd", "shdi", "ai"],
    "eco_3": ["contag", "ed", "shdi"],
}


def _quantize_row(vec, decimals=3):
    """Quantize a float vector (handling NaN distinctly) into a hashable tuple key."""
    out = []
    for v in vec:
        if np.isnan(v):
            out.append("NaN")
        else:
            out.append(round(float(v), decimals))
    return tuple(out)


def analyze_window_identifiability(win_keys, metric_matrix, subsets=METRIC_SUBSETS, decimals=3):
    """Measure unique-preimage fraction, collision multiplicity, and ambiguity bits per subset."""
    n_unique = len(win_keys)
    results = {}
    for name, cols in subsets.items():
        idx = [METRICS.index(c) for c in cols]
        sub = metric_matrix[:, idx]
        buckets = Counter(_quantize_row(row, decimals=decimals) for row in sub)
        sizes = np.array(list(buckets.values()), dtype=np.int64)
        # Weight each window by its bucket's size
        win_mult = np.repeat(sizes, sizes)
        unique_frac = float((win_mult == 1).mean())
        mean_mult = float(win_mult.mean())
        p95_mult = float(np.percentile(win_mult, 95))
        max_mult = int(sizes.max())
        ambig_bits = float(np.mean(np.log2(win_mult)))
        results[name] = dict(
            n_metrics=len(cols),
            n_unique_windows=n_unique,
            n_distinct_signatures=len(buckets),
            unique_preimage_frac=round(unique_frac, 4),
            mean_preimage_multiplicity=round(mean_mult, 3),
            p95_preimage_multiplicity=round(p95_mult, 2),
            max_preimage_multiplicity=max_mult,
            mean_ambiguity_bits=round(ambig_bits, 4),
        )
    return results


def rank_single_metrics(win_keys, metric_matrix, decimals=3):
    """Rank all 56 individual metrics (k=1) by unique-preimage fraction and ambiguity bits."""
    n_unique = len(win_keys)
    rows = []
    for k, m in enumerate(METRICS):
        col = metric_matrix[:, k:k + 1]
        buckets = Counter(_quantize_row(row, decimals=decimals) for row in col)
        sizes = np.array(list(buckets.values()), dtype=np.int64)
        win_mult = np.repeat(sizes, sizes)
        nan_frac = float(np.isnan(col).mean())
        rows.append(dict(
            metric=m,
            n_distinct_values=len(buckets),
            nan_frac=round(nan_frac, 4),
            unique_preimage_frac=round(float((win_mult == 1).mean()), 4),
            mean_preimage_multiplicity=round(float(win_mult.mean()), 2),
            mean_ambiguity_bits=round(float(np.mean(np.log2(win_mult))), 4),
            info_bits=round(float(np.log2(n_unique) - np.mean(np.log2(win_mult))), 4),
        ))
    rows.sort(key=lambda r: (-r["info_bits"], -r["unique_preimage_frac"]))
    return rows


def window_scale_comparison(landscapes, rng, n_samples=1200):
    """Compare local 5x5 vs 9x9 vs global 32x32 metric-vector distinctiveness (eco_5 & all_56)."""
    N, H, W = landscapes.shape
    out = {}
    for wsize in (5, 9, H):
        vecs = []
        if wsize == H:
            for ls in landscapes:
                d = compute_metrics(ls)
                vecs.append([d[m] for m in METRICS])
        else:
            pad = wsize // 2
            for _ in range(n_samples):
                i = int(rng.integers(N))
                r = int(rng.integers(H))
                c = int(rng.integers(W))
                ls = landscapes[i]
                win = np.full((wsize, wsize), -1, dtype=np.int8)
                r0, r1 = max(0, r - pad), min(H, r + pad + 1)
                c0, c1 = max(0, c - pad), min(W, c + pad + 1)
                win[r0 - (r - pad):r1 - (r - pad), c0 - (c - pad):c1 - (c - pad)] = ls[r0:r1, c0:c1]
                d = compute_metrics(win)
                vecs.append([d[m] for m in METRICS])
        mat = np.array(vecs, dtype=np.float64)
        # Measure effective degrees of freedom (PCA 95% / 99% variance) on finite standardized metrics
        with np.errstate(all="ignore"):
            x = np.sign(mat) * np.log1p(np.abs(mat))
            mu = np.nanmean(x, axis=0)
            sd = np.nanstd(x, axis=0)
            valid = (~np.isnan(mu)) & (sd > 1e-6)
            xz = np.nan_to_num((x[:, valid] - mu[valid]) / sd[valid], nan=0.0)
            cov = np.cov(xz, rowvar=False)
            eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
            eig = np.maximum(eig, 0.0)
            cum = np.cumsum(eig) / (eig.sum() + 1e-12)
            dim90 = int(np.searchsorted(cum, 0.90) + 1)
            dim95 = int(np.searchsorted(cum, 0.95) + 1)
            dim99 = int(np.searchsorted(cum, 0.99) + 1)
        out[f"window_{wsize}x{wsize}"] = dict(
            n_samples=len(vecs),
            n_active_metrics=int(valid.sum()),
            pca_dim_90=dim90,
            pca_dim_95=dim95,
            pca_dim_99=dim99,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=100, help="Total maps across all 5 NLM families")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--max-unique-windows", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="out/phase3_identifiability.json")
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # Generate balanced landscapes across all 5 NLM families
    per_fam = max(1, args.n_maps // len(NLM_FAMILIES))
    by_fam = {}
    all_ls = []
    for fam in NLM_FAMILIES:
        lst = [sample_diverse_landscape(args.size, family=fam, n_classes=5, rng=rng)[0] for _ in range(per_fam)]
        by_fam[fam] = np.stack(lst)
        all_ls.extend(lst)
    all_ls = np.stack(all_ls)
    print(f"[Phase 3] Generated {len(all_ls)} landscapes ({per_fam}/family, {args.size}x{args.size})", flush=True)

    # Extract unique S5 x D4 canonical 5x5 windows
    keys = canonical_windows_s5_d4(all_ls)
    views = np.ascontiguousarray((keys + 10).astype(np.uint8)).view("S25").ravel()
    _, u_idx = np.unique(views, return_index=True)
    u_keys = keys[u_idx]
    if len(u_keys) > args.max_unique_windows:
        sel = rng.choice(len(u_keys), size=args.max_unique_windows, replace=False)
        u_keys = u_keys[sel]
    print(f"[Phase 3] Evaluating {len(u_keys):,} unique S5xD4 5x5 windows across 6 metric subsets...", flush=True)

    mat = np.empty((len(u_keys), len(METRICS)), dtype=np.float64)
    for i, k in enumerate(u_keys):
        d = compute_metrics(k.reshape(5, 5))
        mat[i] = [d[m] for m in METRICS]

    subset_results = analyze_window_identifiability(u_keys, mat)
    single_ranking = rank_single_metrics(u_keys, mat)
    print("\n=== Phase-Transition Sweep (5x5 S5xD4 Windows) ===")
    print(f"{'Subset':10s} | {'#M':>3s} | {'Unique%':>8s} | {'MeanMult':>8s} | {'p95Mult':>8s} | {'MaxMult':>8s} | {'AmbigBits':>9s}")
    print("-" * 70)
    for name, r in subset_results.items():
        print(f"{name:10s} | {r['n_metrics']:3d} | {r['unique_preimage_frac']*100:7.2f}% | "
              f"{r['mean_preimage_multiplicity']:8.2f} | {r['p95_preimage_multiplicity']:8.1f} | "
              f"{r['max_preimage_multiplicity']:8d} | {r['mean_ambiguity_bits']:9.3f}")

    print("\n=== Top 15 Single Metrics (k=1) Ranked by Information Retained (bits) ===")
    print(f"{'Rank':>4s} | {'Metric':10s} | {'InfoBits':>8s} | {'AmbigBits':>9s} | {'Unique%':>8s} | {'#Distinct':>9s} | {'NaN%':>6s}")
    print("-" * 72)
    for rank, r in enumerate(single_ranking[:15], 1):
        print(f"{rank:4d} | {r['metric']:10s} | {r['info_bits']:8.3f} | {r['mean_ambiguity_bits']:9.3f} | "
              f"{r['unique_preimage_frac']*100:7.2f}% | {r['n_distinct_values']:9d} | {r['nan_frac']*100:5.1f}%")

    print("\n=== Bottom 5 Single Metrics (k=1, Most Underdetermined) ===")
    for rank, r in enumerate(single_ranking[-5:], len(single_ranking) - 4):
        print(f"{rank:4d} | {r['metric']:10s} | {r['info_bits']:8.3f} | {r['mean_ambiguity_bits']:9.3f} | "
              f"{r['unique_preimage_frac']*100:7.2f}% | {r['n_distinct_values']:9d} | {r['nan_frac']*100:5.1f}%")

    # Per-family global metric fingerprints (means/stds of eco_5)
    eco5_idx = [METRICS.index(m) for m in METRIC_SUBSETS["eco_5"]]
    family_fingerprints = {}
    for fam, arr in by_fam.items():
        gvecs = np.array([[compute_metrics(ls)[m] for m in METRIC_SUBSETS["eco_5"]] for ls in arr], dtype=np.float64)
        family_fingerprints[fam] = {
            m: dict(mean=round(float(np.nanmean(gvecs[:, j])), 4), sd=round(float(np.nanstd(gvecs[:, j])), 4))
            for j, m in enumerate(METRIC_SUBSETS["eco_5"])
        }

    scale_results = window_scale_comparison(all_ls, rng, n_samples=800)

    report = dict(
        n_maps=len(all_ls),
        size=args.size,
        families=list(NLM_FAMILIES),
        elapsed_seconds=round(time.time() - t0, 2),
        window_5x5_identifiability=subset_results,
        single_metric_ranking=single_ranking,
        window_scale_effective_dim=scale_results,
        family_global_eco5_fingerprints=family_fingerprints,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Phase 3 identifiability report to {args.out} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
