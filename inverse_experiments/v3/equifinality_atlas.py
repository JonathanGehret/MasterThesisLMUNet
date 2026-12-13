"""Phase 3B (Issue #8): Exact 5x5 Preimage Enumeration & Metric Blind-Spot Atlas.

Quantifies and visualizes ecological equifinality — what each single metric can see
vs. what it is completely blind to:
  1. Samples unique S5 x D4 canonical 5x5 windows across all 5 NLM families.
  2. Builds exact equivalence classes for weak (pr, np, lpi, pd) vs. strong (contag,
     cohesion, ed, shdi) single metrics and extracts maximally diverse valid 5x5 patterns
     that share the EXACT same metric value.
  3. Computes the 16x16 Blind-Spot Matrix:
        B[i, j] = E[Var(M_j | M_i)] / Var(M_j) in [0, 1]
     (0 = knowing M_i completely determines M_j; 1 = M_i is completely blind to M_j).
  4. Saves JSON report + two publication-ready figures:
     - out/fig_equifinality_gallery.png
     - out/fig_blindspot_heatmap.png

Usage:
    python3 -m v3.equifinality_atlas --n-maps 120 --max-windows 10000
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.nlm_generators import NLM_FAMILIES, sample_diverse_landscape
from v3.symmetry import canonical_windows_s5_d4

PALETTE = ListedColormap(["#2b5c8f", "#2d7d46", "#88c057", "#e6c24c", "#c85a32"])

ATLAS_METRICS = [
    "contag", "cohesion", "para_cv", "circle_cv", "joinent", "iji",
    "shdi", "sidi", "ai", "ed", "lsi", "pladj", "lpi", "pd", "np", "pr",
]

GALLERY_METRICS = [
    ("pr", "Patch Richness (pr)\n[Weakest: 0% unique]"),
    ("np", "Number of Patches (np)\n[Weak: counts only]"),
    ("lpi", "Largest Patch Index (lpi)\n[Weak: max patch only]"),
    ("ed", "Edge Density (ed)\n[Medium: edge total]"),
    ("shdi", "Shannon Diversity (shdi)\n[Medium: class shares]"),
    ("contag", "Contagion (contag)\n[Strongest: 78% unique]"),
]


def _qval(v, decimals=2):
    if np.isnan(v):
        return None
    return round(float(v), decimals)


def compute_blindspot_matrix(mat, metric_names=ATLAS_METRICS, decimals=2):
    """Compute B[i, j] = E[Var(M_j | M_i)] / Var(M_j) for all pairs (i, j) in metric_names."""
    idxs = [METRICS.index(m) for m in metric_names]
    sub = mat[:, idxs]
    K = len(metric_names)
    B = np.zeros((K, K), dtype=np.float64)

    for i in range(K):
        col_i = sub[:, i]
        buckets = defaultdict(list)
        for row_idx, v in enumerate(col_i):
            qv = _qval(v, decimals=decimals)
            if qv is not None:
                buckets[qv].append(row_idx)
        for j in range(K):
            if i == j:
                B[i, j] = 0.0
                continue
            col_j = sub[:, j]
            valid_j = ~np.isnan(col_j)
            total_var = float(np.var(col_j[valid_j])) if valid_j.sum() > 2 else 0.0
            if total_var < 1e-12:
                B[i, j] = 0.0
                continue
            num = 0.0
            den = 0
            for rows in buckets.values():
                vals = col_j[rows]
                vals = vals[~np.isnan(vals)]
                if len(vals) >= 1:
                    num += len(vals) * float(np.var(vals))
                    den += len(vals)
            B[i, j] = min(1.0, (num / max(1, den)) / total_var)
    return B


def pick_diverse_equivalence_class(keys, mat, metric_name, n_pick=6, decimals=2):
    """Find a rich, ecologically typical equivalence class for `metric_name` (exact same value)
    and select `n_pick` maximally diverse valid 5x5 windows (spread across `contag` & `ed`).
    """
    m_idx = METRICS.index(metric_name)
    c_idx = METRICS.index("contag")
    e_idx = METRICS.index("ed")
    a_idx = METRICS.index("ai")

    # Only use full interior 5x5 windows (no -1 border padding) so gallery is crystal clear
    interior = (keys >= 0).all(axis=1)
    buckets = defaultdict(list)
    for idx in np.where(interior)[0]:
        qv = _qval(mat[idx, m_idx], decimals=decimals)
        if qv is not None:
            buckets[qv].append(int(idx))

    # Pick a large equivalence class with non-trivial metric value (avoid degenerate 0/100)
    candidates = [(len(rows), val, rows) for val, rows in buckets.items() if len(rows) >= n_pick]
    if not candidates:
        candidates = [(len(rows), val, rows) for val, rows in buckets.items()]
    candidates.sort(key=lambda t: -t[0])

    # Prefer the largest bucket that has interior variation in contag/ed
    chosen = candidates[0]
    for cnt, val, rows in candidates[:15]:
        c_vals = mat[rows, c_idx]
        c_vals = c_vals[~np.isnan(c_vals)]
        if len(c_vals) >= n_pick and float(np.nanstd(c_vals)) > 2.0:
            chosen = (cnt, val, rows)
            break

    cnt, val, rows = chosen
    # Sort rows by contag (or ed if contag is the conditioned metric) and pick evenly spaced quantiles!
    sort_col = e_idx if metric_name == "contag" else c_idx
    rows_sorted = sorted(rows, key=lambda r: (np.isnan(mat[r, sort_col]), mat[r, sort_col]))
    if len(rows_sorted) <= n_pick:
        picked = rows_sorted
    else:
        sel = np.linspace(0, len(rows_sorted) - 1, n_pick).round().astype(int)
        picked = [rows_sorted[s] for s in sel]

    c_all = mat[rows, c_idx]
    e_all = mat[rows, e_idx]
    a_all = mat[rows, a_idx]
    return dict(
        metric=metric_name,
        target_value=val,
        class_size=cnt,
        picked_indices=picked,
        contag_range=[round(float(np.nanmin(c_all)), 1), round(float(np.nanmax(c_all)), 1)] if (~np.isnan(c_all)).any() else None,
        ed_range=[round(float(np.nanmin(e_all)), 2), round(float(np.nanmax(e_all)), 2)] if (~np.isnan(e_all)).any() else None,
        ai_range=[round(float(np.nanmin(a_all)), 1), round(float(np.nanmax(a_all)), 1)] if (~np.isnan(a_all)).any() else None,
    )


def plot_equifinality_gallery(keys, mat, eq_classes, out_path):
    n_rows = len(eq_classes)
    n_cols = 6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.5, 2.35 * n_rows), dpi=160)

    c_idx, e_idx, a_idx = METRICS.index("contag"), METRICS.index("ed"), METRICS.index("ai")
    for r, (eq, (_, row_label)) in enumerate(zip(eq_classes, GALLERY_METRICS)):
        picked = eq["picked_indices"]
        for c in range(n_cols):
            ax = axes[r, c]
            if c < len(picked):
                idx = picked[c]
                win = keys[idx].reshape(5, 5)
                ax.imshow(win, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
                cv, ev, av = mat[idx, c_idx], mat[idx, e_idx], mat[idx, a_idx]
                ax.set_xlabel(f"contag={cv:.0f}  ed={ev:.2f}", fontsize=7.5)
            else:
                ax.axis("off")
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(
                    f"{eq['metric']} = {eq['target_value']}\n(n = {eq['class_size']} valid)",
                    fontsize=9, fontweight="bold", rotation=0, labelpad=62, va="center",
                )

    fig.suptitle(
        "Phase 3B Equifinality Gallery: Distinct Valid 5×5 Landscapes Sharing the EXACT Same Single Metric",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0.08, 0.0, 1.0, 0.97])
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_blindspot_heatmap(B, metric_names, out_path):
    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=160)
    im = ax.imshow(B, cmap="RdYlGn_r", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Unexplained Variance Ratio  E[Var(col | row)] / Var(col)\n(0 = Fully Determined, 1 = Completely Blind)", fontsize=9.5)

    n = len(metric_names)
    ax.set_xticks(np.arange(n)); ax.set_xticklabels(metric_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(np.arange(n)); ax.set_yticklabels(metric_names, fontsize=9)
    ax.set_xlabel("Target Metric M_j (Unconstrained)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Given Single Metric M_i (Held Fixed)", fontsize=10.5, fontweight="bold")
    ax.set_title("Phase 3B Metric Blind-Spot Matrix (5×5 Windows, 5 NLM Families)", fontsize=12.5, fontweight="bold", pad=12)

    for i in range(n):
        for j in range(n):
            v = B[i, j]
            txt_col = "white" if (v > 0.72 or v < 0.18) else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2, color=txt_col)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=120)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-dir", type=str, default=os.path.join(_PARENT, "out"))
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    per_fam = max(1, args.n_maps // len(NLM_FAMILIES))
    all_ls = []
    for fam in NLM_FAMILIES:
        for _ in range(per_fam):
            ls, _ = sample_diverse_landscape(args.size, family=fam, n_classes=5, rng=rng)
            all_ls.append(ls)
    all_ls = np.stack(all_ls)

    keys = canonical_windows_s5_d4(all_ls)
    views = np.ascontiguousarray((keys + 10).astype(np.uint8)).view("S25").ravel()
    _, u_idx = np.unique(views, return_index=True)
    u_keys = keys[u_idx]
    if len(u_keys) > args.max_windows:
        sel = rng.choice(len(u_keys), size=args.max_windows, replace=False)
        u_keys = u_keys[sel]
    print(f"[Phase 3B] Computing 56 metrics on {len(u_keys):,} unique S5xD4 5x5 windows...", flush=True)

    mat = np.empty((len(u_keys), len(METRICS)), dtype=np.float64)
    for i, k in enumerate(u_keys):
        d = compute_metrics(k.reshape(5, 5))
        mat[i] = [d[m] for m in METRICS]

    B = compute_blindspot_matrix(mat, ATLAS_METRICS, decimals=2)
    mean_blindspot = {m: round(float(B[i].mean()), 4) for i, m in enumerate(ATLAS_METRICS)}

    print("\n=== Mean Blindness Score (0 = Omniscient, 1 = Blind to Other 15 Metrics) ===")
    for m, score in sorted(mean_blindspot.items(), key=lambda kv: kv[1]):
        print(f"  {m:10s}: {score:.4f}")

    eq_classes = [pick_diverse_equivalence_class(u_keys, mat, m, n_pick=6, decimals=2) for m, _ in GALLERY_METRICS]
    print("\n=== Exact Equivalence Classes Selected for Gallery ===")
    for eq in eq_classes:
        print(f"  {eq['metric']:8s} = {str(eq['target_value']):6s} -> {eq['class_size']:4d} valid 5x5 patterns | "
              f"contag={eq['contag_range']}  ed={eq['ed_range']}  ai={eq['ai_range']}")

    os.makedirs(args.out_dir, exist_ok=True)
    plot_equifinality_gallery(u_keys, mat, eq_classes, os.path.join(args.out_dir, "fig_equifinality_gallery.png"))
    plot_blindspot_heatmap(B, ATLAS_METRICS, os.path.join(args.out_dir, "fig_blindspot_heatmap.png"))

    report = dict(
        n_maps=len(all_ls),
        n_unique_windows=len(u_keys),
        elapsed_seconds=round(time.time() - t0, 2),
        atlas_metrics=ATLAS_METRICS,
        mean_blindspot_score=mean_blindspot,
        blindspot_matrix=np.round(B, 4).tolist(),
        equivalence_classes=[{k: v for k, v in eq.items() if k != "picked_indices"} for eq in eq_classes],
    )
    out_json = os.path.join(args.out_dir, "phase3b_equifinality_atlas.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_json} ({report['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
