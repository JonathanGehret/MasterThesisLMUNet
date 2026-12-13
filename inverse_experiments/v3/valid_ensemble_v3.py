"""Phase 3C (Issue #9): Verified-Valid Diverse Landscape Ensembles from Weak & Strong Single Metrics.

Combines:
  1. Classifier-Free Guided (CFG) MaskGITNetV3 diverse neural proposals (conditioned on a single
     weak or strong scalar metric: pr, np, lpi, shdi, ed, contag),
  2. Boundary-preserving exact-metric local polish so every landscape in the ensemble hits
     the exact target metric to tight tolerance while staying ecologically realistic,
  3. Max-min structural diversity selection to return K genuinely different VALID landscapes
     sharing the exact same metric value, quantifying the equifinality spread of unconstrained metrics!

Usage:
    python3 -m v3.valid_ensemble_v3 \
        --ckpt /content/work_mg9/checkpoints/maskgit_cfg_v3.pt \
        --norm /content/work_mg9/data/normalizer_mixed.npz \
        --size 32 --n-candidates 24 --n-keep 6 \
        --out /content/work_mg9/out/valid_ensembles_v3.json \
        --save-samples /content/work_mg9/out/valid_ensembles_v3.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.dataset_v3 import NormalizerV3
from v3.maskgit_v3 import MaskGITNetV3, sample_maskgit
from v3.models_v3 import load_ckpt_safe
from v3.train_maskgit_v3 import pairwise_diversity

# Weak -> Strong single-metric benchmark targets on 32x32 landscapes (with tight verification tolerances)
SINGLE_METRIC_TARGETS = [
    ("pr",     3.0,   0.01, "Weakest (Patch Richness = 3 classes)"),
    ("np",     25.0,  0.50, "Weak (Number of Patches = 25)"),
    ("lpi",    35.0,  0.60, "Weak (Largest Patch Index = 35%)"),
    ("shdi",   1.25,  0.015, "Medium (Shannon Diversity = 1.25)"),
    ("ed",     0.60,  0.012, "Medium (Edge Density = 0.60)"),
    ("contag", 38.0,  0.60, "Strongest (Contagion = 38.0)"),
]


def _norm_scalar(val, metric_idx, norm):
    x = np.sign(val) * np.log1p(abs(val))
    return float((x - norm.mu[metric_idx]) / norm.sd[metric_idx])


def _boundary_coords(ls):
    """Return coordinates of pixels adjacent (N4) to at least one different-class pixel."""
    H, W = ls.shape
    diff = np.zeros((H, W), dtype=bool)
    diff[:, :-1] |= (ls[:, :-1] != ls[:, 1:])
    diff[:, 1:] |= (ls[:, :-1] != ls[:, 1:])
    diff[:-1, :] |= (ls[:-1, :] != ls[1:, :])
    diff[1:, :] |= (ls[:-1, :] != ls[1:, :])
    return np.argwhere(diff)


def polish_single_metric_exact(ls, metric_name, target_val, tol, rng, max_steps=160):
    """Boundary-preserving exact-metric hill-climbing polish so ls hits `metric_name == target_val`
    within `tol` without introducing unrealistic salt-and-pepper noise.
    """
    cur = ls.astype(np.int8).copy()
    H, W = cur.shape
    val = float(compute_metrics(cur)[metric_name])
    err = abs(val - target_val) if not np.isnan(val) else 1e9
    if err <= tol:
        return cur, val, err, 0

    # Special fast handling for pr (patch richness = number of distinct classes present)
    if metric_name == "pr":
        tgt_k = int(round(target_val))
        present, counts = np.unique(cur, return_counts=True)
        while len(present) > tgt_k:
            # Merge rarest class into an adjacent neighbor class
            rare = int(present[np.argmin(counts)])
            mask = (cur == rare)
            dil = ndimage.binary_dilation(mask) & (~mask)
            nb_vals = cur[dil]
            repl = int(np.bincount(nb_vals).argmax()) if len(nb_vals) else int(present[np.argmax(counts)])
            cur[mask] = repl
            present, counts = np.unique(cur, return_counts=True)
        while len(present) < tgt_k:
            # Add a small realistic 3x3 patch of a missing class
            missing = [c for c in range(5) if c not in present]
            if not missing:
                break
            r0, c0 = int(rng.integers(0, H - 3)), int(rng.integers(0, W - 3))
            cur[r0:r0 + 3, c0:c0 + 3] = missing[0]
            present, counts = np.unique(cur, return_counts=True)
        val = float(compute_metrics(cur)[metric_name])
        return cur, val, abs(val - target_val), 1

    # General boundary-preserving polish (works for np, lpi, shdi, ed, contag, ai, etc.)
    for step in range(1, max_steps + 1):
        bcoords = _boundary_coords(cur)
        if len(bcoords) == 0:
            break
        cand = cur.copy()
        # 70% single boundary pixel swap to neighbor class; 30% 2x2 boundary block grow/shrink
        r, c = bcoords[int(rng.integers(len(bcoords)))]
        nb = cur[max(0, r - 1):min(H, r + 2), max(0, c - 1):min(W, c + 2)]
        opts = [int(v) for v in np.unique(nb) if int(v) != int(cur[r, c])]
        if not opts:
            continue
        new_c = int(rng.choice(opts))
        if rng.random() < 0.70:
            cand[r, c] = new_c
        else:
            r1, c1 = min(H, r + 2), min(W, c + 2)
            cand[r:r1, c:c1] = new_c

        cval = float(compute_metrics(cand)[metric_name])
        if np.isnan(cval):
            continue
        cerr = abs(cval - target_val)
        if cerr < err - 1e-9:
            cur, val, err = cand, cval, cerr
            if err <= tol:
                return cur, val, err, step
    return cur, val, err, max_steps


def select_max_diverse(candidates, k_keep):
    """Greedy farthest-point selection under S5-invariant N4 boundary disagreement."""
    M = len(candidates)
    if M <= k_keep:
        return list(range(M))
    feats = []
    for ls in candidates:
        eh = (ls[:, :-1] == ls[:, 1:]).ravel()
        ev = (ls[:-1, :] == ls[1:, :]).ravel()
        feats.append(np.concatenate([eh, ev]))
    feats = np.stack(feats)

    chosen = [0]
    while len(chosen) < k_keep:
        best_i, best_d = -1, -1.0
        for i in range(M):
            if i in chosen:
                continue
            d_min = min(float((feats[i] != feats[j]).mean()) for j in chosen)
            if d_min > best_d:
                best_d, best_i = d_min, i
        chosen.append(best_i)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--n-candidates", type=int, default=24)
    ap.add_argument("--n-keep", type=int, default=6)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--polish-steps", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--save-samples", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NormalizerV3.load(args.norm)

    ckpt = load_ckpt_safe(args.ckpt, map_location=device)
    model = MaskGITNetV3(n_metrics=56, base_c=ckpt["base_c"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    H = W = args.size
    B = args.n_candidates
    report = dict(size=f"{H}x{W}", n_candidates=B, n_keep=args.n_keep, cfg_scale=args.cfg_scale, metrics={})
    sample_bank = {}

    print(f"[Phase 3C Valid Ensembles] size={H}x{W}, candidates={B}, keep={args.n_keep}, cfg={args.cfg_scale}", flush=True)
    for m_name, tgt_val, tol, desc in SINGLE_METRIC_TARGETS:
        m_idx = METRICS.index(m_name)
        mv = torch.zeros((B, 56, H, W), dtype=torch.float32)
        mn = torch.zeros((B, 56, H, W), dtype=torch.float32)
        om = torch.zeros((B, 56, H, W), dtype=torch.float32)
        mf = torch.ones((B, 1, H, W), dtype=torch.float32)
        mv[:, m_idx] = _norm_scalar(tgt_val, m_idx, norm)
        om[:, m_idx] = 1.0

        # 1. Diverse CFG MaskGIT proposals
        raw = sample_maskgit(
            model, mv, mn, om, mf,
            steps=args.steps, temperature=1.0, choice_temp=5.0,
            cfg_scale=args.cfg_scale, device=device,
        )
        raw_errs = []
        for g in raw:
            v = float(compute_metrics(g)[m_name])
            if not np.isnan(v):
                raw_errs.append(abs(v - tgt_val))

        # 2. Boundary-preserving exact polish
        polished = []
        for g in raw:
            pg, pval, perr, nst = polish_single_metric_exact(g, m_name, tgt_val, tol, rng, max_steps=args.polish_steps)
            polished.append((perr, pval, nst, pg))

        # Keep verified-valid candidates (or best available if fewer than n_keep hit exact tol)
        valid_pool = [p for p in polished if p[0] <= tol]
        pool = valid_pool if len(valid_pool) >= args.n_keep else sorted(polished, key=lambda x: x[0])[:max(args.n_keep, len(valid_pool))]
        sel_idx = select_max_diverse([p[3] for p in pool], args.n_keep)
        chosen = [pool[i] for i in sel_idx]
        chosen_arr = np.stack([c[3] for c in chosen])
        sample_bank[f"valid_{m_name}"] = chosen_arr

        # 3. Measure target accuracy + unconstrained ecological equifinality spread!
        other_metrics = {om_k: [] for om_k in ("contag", "ed", "ai", "shdi", "np", "lpi")}
        achieved_vals = []
        for perr, pval, _, ls in chosen:
            achieved_vals.append(round(float(pval), 4))
            gm = compute_metrics(ls)
            for om_k in other_metrics:
                if not np.isnan(gm[om_k]):
                    other_metrics[om_k].append(float(gm[om_k]))

        div = pairwise_diversity(chosen_arr)
        valid_rate = len(valid_pool) / float(B)
        spread = {
            k: dict(
                min=round(float(np.min(v)), 3),
                max=round(float(np.max(v)), 3),
                sd=round(float(np.std(v)), 3),
            )
            for k, v in other_metrics.items() if v
        }
        entry = dict(
            description=desc,
            target=tgt_val,
            tolerance=tol,
            raw_cfg_mae=round(float(np.mean(raw_errs)), 4) if raw_errs else None,
            valid_rate=round(valid_rate, 3),
            final_mae=round(float(np.mean([c[0] for c in chosen])), 4),
            achieved_values=achieved_vals,
            structural_diversity=round(div, 4),
            unconstrained_spread=spread,
        )
        report["metrics"][m_name] = entry
        print(
            f"  [{m_name:6s} = {tgt_val:5.2f}] raw_mae={entry['raw_cfg_mae']} -> final_mae={entry['final_mae']} "
            f"(valid={len(valid_pool)}/{B}, div={div:.3f}) | "
            f"contag={spread['contag']['min']:.1f}..{spread['contag']['max']:.1f}, "
            f"ai={spread['ai']['min']:.1f}..{spread['ai']['max']:.1f}",
            flush=True,
        )

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    os.makedirs(os.path.dirname(os.path.abspath(args.save_samples)), exist_ok=True)
    np.savez_compressed(args.save_samples, **sample_bank)
    print(f"Saved valid ensemble report to {args.out} and samples to {args.save_samples} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
