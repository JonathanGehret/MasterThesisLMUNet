"""Generate clean visual figures for Inverse v3 benchmarks, 1-metric identifiability,
and MaskGIT (k=1..56 + 64x64 spatial gradient) landscape samples.

Usage:
    python3 -m v3.visualize_results
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import compute_metrics

# Ecological 5-class land-cover palette (water, forest, grass, crop, urban/bare)
PALETTE = ListedColormap(["#2b5c8f", "#2d7d46", "#88c057", "#e6c24c", "#c85a32"])


def plot_maskgit_gallery(samples_path, out_path):
    d = np.load(samples_path)
    gt = d["ground_truth"]  # (2, 32, 32)
    grad = d["gradient_64x64"]  # (4, 64, 64)

    fig = plt.figure(figsize=(16, 11.5), dpi=160)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.35], hspace=0.38, wspace=0.18)

    # Row 0: Ground truth 0 + reconstructions/samples conditioned on different # of metrics
    row0 = [
        ("Ground Truth\n(32×32)", gt[0]),
        ("Full 56 Dense\n(sample 1)", d["dense_56"][0, 0]),
        ("1-Metric Dense\ncontag", d["dense_1m_contag"][0, 0]),
        ("1-Metric Dense\ncohesion", d["dense_1m_cohesion"][0, 0]),
        ("1-Metric Dense\ned", d["dense_1m_ed"][0, 0]),
        ("1-Metric Dense\nshdi", d["dense_1m_shdi"][0, 0]),
    ]
    for col, (title, arr) in enumerate(row0):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(arr, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
        m = compute_metrics(arr)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"contag={m['contag']:.0f}  ed={m['ed']:.2f}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 1: Diverse samples from 5-metric global (eco_5) & 1-metric global scalar (contag)
    row1 = [
        ("Ground Truth\n(target for row)", gt[1]),
        ("Global eco_5\nSample A", d["global_eco5"][1, 0]),
        ("Global eco_5\nSample B", d["global_eco5"][1, 1]),
        ("Global eco_5\nSample C", d["global_eco5"][1, 2]),
        ("Global 1-Metric\ncontag (A)", d["global_1m_contag"][1, 0]),
        ("Global 1-Metric\ncontag (B)", d["global_1m_contag"][1, 1]),
    ]
    for col, (title, arr) in enumerate(row1):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(arr, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
        m = compute_metrics(arr)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"contag={m['contag']:.0f}  ai={m['ai']:.0f}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 2: 64x64 Spatial Gradient (Left fragmented -> Right connected), 4 diverse samples
    gs_bot = gs[2, :].subgridspec(1, 4, wspace=0.16)
    for i in range(4):
        ax = fig.add_subplot(gs_bot[0, i])
        arr = grad[i]
        ax.imshow(arr, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
        ax.axvline(31.5, color="white", linestyle="--", linewidth=1.0, alpha=0.8)
        ml = compute_metrics(arr[:, :32])
        mr = compute_metrics(arr[:, 32:])
        ax.set_title(f"64×64 Spatial Gradient — Sample {i + 1}", fontsize=10, fontweight="bold")
        ax.set_xlabel(
            f"Left: contag={ml['contag']:.0f}, ai={ml['ai']:.0f}  →  Right: contag={mr['contag']:.0f}, ai={mr['ai']:.0f}",
            fontsize=8,
        )
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        "Phase 3 MaskGITNetV3 (k = 1..56, 5 NLM Families) — Generated Landscapes",
        fontsize=14, fontweight="bold", y=0.98,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_benchmarks_and_identifiability(out_dir, out_path):
    # Prefer full-scale A100 evals if available, else fall back to fast evals
    def _load_eval(sz):
        p_full = os.path.join(out_dir, f"eval{sz}_v3_full.json")
        p_fast = os.path.join(out_dir, f"eval{sz}_v3_fixed.json")
        return json.load(open(p_full if os.path.exists(p_full) else p_fast))["summary"]

    e32, e64, e128 = _load_eval(32), _load_eval(64), _load_eval(128)
    ident = json.load(open(os.path.join(out_dir, "phase3_identifiability.json")))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel A: v2 vs v3 (full) exact layout (%)
    ax = axes[0]
    sizes = ["32×32", "64×64", "128×128"]
    x = np.arange(len(sizes))
    w = 0.20
    v2 = [86.5, 53.3, 25.0]
    v3_old = [e["exact_input"]["v3_net_old_decode"]["exact_layout"] * 100 for e in (e32, e64, e128)]
    v3_neu = [e["exact_input"]["neural_refined"]["exact_layout"] * 100 for e in (e32, e64, e128)]
    v3_best = [
        max(
            e["exact_input"]["v3_net_old_decode"]["exact_layout"],
            e["exact_input"]["potts_map"]["exact_layout"],
            e["exact_input"]["neural_refined"]["exact_layout"],
            e["exact_input"]["hybrid_exact16"]["exact_layout"],
        ) * 100
        for e in (e32, e64, e128)
    ]

    b1 = ax.bar(x - 1.5 * w, v2, w, label="v2 baseline", color="#8c96a0")
    b2 = ax.bar(x - 0.5 * w, v3_old, w, label="v3 Net + decode_avg", color="#5b9bd5")
    b3 = ax.bar(x + 0.5 * w, v3_neu, w, label="v3 + Potts/Neural", color="#2e7d32")
    b4 = ax.bar(x + 1.5 * w, v3_best, w, label="v3 Best (Full)", color="#1b4f72")
    for bars in (b1, b2, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(sizes, fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Exact Layout Recovery (%)")
    ax.set_title("A. Inverse v3 (Full, A100) vs. v2 Baseline", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Identifiability curve across metric subsets + #1 single metric
    ax = axes[1]
    sub = ident["window_5x5_identifiability"]
    single = ident["single_metric_ranking"]
    labels = ["56\n(all)", "20\n(top)", "10\n(eco)", "5\n(eco)", "3\n(eco)", "1\n(contag)", "1\n(median)"]
    med_single = single[len(single) // 2]["unique_preimage_frac"] * 100
    uniq_vals = [
        sub["all_56"]["unique_preimage_frac"] * 100,
        sub["top_20"]["unique_preimage_frac"] * 100,
        sub["eco_10"]["unique_preimage_frac"] * 100,
        sub["eco_5"]["unique_preimage_frac"] * 100,
        sub["eco_3"]["unique_preimage_frac"] * 100,
        single[0]["unique_preimage_frac"] * 100,
        med_single,
    ]
    colors = ["#1b4f72", "#2874a6", "#2e86c1", "#3498db", "#5dade2", "#d35400", "#a93226"]
    bars = ax.bar(np.arange(len(labels)), uniq_vals, color=colors, width=0.62)
    for bar, val in zip(bars, uniq_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Unique 5×5 Preimage (%)")
    ax.set_title("B. Identifiability Phase Transition", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Top 10 single metrics (k=1) by unique preimage %
    ax = axes[2]
    top10 = single[:10][::-1]
    names = [r["metric"] for r in top10]
    vals = [r["unique_preimage_frac"] * 100 for r in top10]
    y = np.arange(len(names))
    bars = ax.barh(y, vals, color="#2e7d32", alpha=0.88)
    for bar, val in zip(bars, vals):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 92)
    ax.set_xlabel("Unique 5×5 Window Preimage (%)")
    ax.set_title("C. Top 10 Single Metrics (k = 1)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_valid_ensembles_32x32(out_dir, out_path):
    npz_path = os.path.join(out_dir, "valid_ensembles_v3.npz")
    json_path = os.path.join(out_dir, "valid_ensembles_v3.json")
    if not (os.path.exists(npz_path) and os.path.exists(json_path)):
        return
    d = np.load(npz_path)
    meta = json.load(open(json_path))["metrics"]
    order = ["pr", "lpi", "shdi", "ed", "contag"]
    n_rows, n_cols = len(order), 6

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14.0, 2.35 * n_rows), dpi=160)
    for r, m in enumerate(order):
        arrs = d[f"valid_{m}"]
        info = meta[m]
        for c in range(n_cols):
            ax = axes[r, c]
            ls = arrs[c]
            ax.imshow(ls, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
            gm = compute_metrics(ls)
            val_str = f"{m}={gm[m]:.2f}" if m in ("ed", "shdi") else f"{m}={gm[m]:.1f}"
            ax.set_xlabel(f"{val_str}\ncontag={gm['contag']:.0f}  ai={gm['ai']:.0f}", fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(
                    f"Target:\n{m} = {info['target']}\n(div = {info['structural_diversity']:.2f})",
                    fontsize=9, fontweight="bold", rotation=0, labelpad=58, va="center",
                )

    fig.suptitle(
        "Phase 3C Verified-Valid 32×32 Ensembles: Diverse Landscapes Hitting the EXACT Same Single Metric",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0.07, 0.0, 1.0, 0.97])
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def _align_classes(pred, true, k=5):
    """Align arbitrary class permutation of `pred` to `true` via Hungarian matching for clean visual comparison."""
    from scipy.optimize import linear_sum_assignment
    cm = np.zeros((k, k), dtype=np.int64)
    for a in range(k):
        for b in range(k):
            cm[a, b] = int(((pred == a) & (true == b)).sum())
    r_ind, c_ind = linear_sum_assignment(-cm)
    lut = np.arange(k, dtype=np.int8)
    for a, b in zip(r_ind, c_ind):
        lut[a] = b
    return lut[pred]


def plot_real_satellite_reconstruction(out_dir, out_path):
    npz_path = os.path.join(out_dir, "real_landcover_samples.npz")
    if not os.path.exists(npz_path):
        return
    d = np.load(npz_path)
    specs = [
        ("podlasie_ccilc_32x32", "Europe: ESA CCI-LC Podlasie (32×32)"),
        ("podlasie_ccilc_64x64", "Europe: ESA CCI-LC Podlasie (64×64)"),
        ("augusta_nlcd_32x32",   "USA: USGS NLCD Augusta (32×32)"),
        ("augusta_nlcd_64x64",   "USA: USGS NLCD Augusta (64×64)"),
    ]
    specs = [(k, lbl) for k, lbl in specs if f"{k}_true" in d]
    n_rows = len(specs)
    fig, axes = plt.subplots(n_rows, 6, figsize=(14.5, 2.55 * n_rows), dpi=160)
    if n_rows == 1:
        axes = axes[None, :]

    for r, (key, label) in enumerate(specs):
        trues = d[f"{key}_true"]
        preds = d[f"{key}_exact16"]
        n_show = min(3, len(trues))
        for j in range(3):
            ax_t = axes[r, 2 * j]
            ax_p = axes[r, 2 * j + 1]
            if j < n_show:
                t = trues[j]
                p = _align_classes(preds[j], t)
                acc = float((p == t).mean()) * 100.0
                ax_t.imshow(t, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
                ax_p.imshow(p, cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
                ax_t.set_title(f"Real Patch {j + 1}", fontsize=8.5, fontweight="bold")
                ax_p.set_title(f"Zero-Shot Rec ({acc:.1f}% px)", fontsize=8.5, fontweight="bold",
                               color="#1b7f37" if acc >= 99.5 else "#222222")
            else:
                ax_t.axis("off"); ax_p.axis("off")
            ax_t.set_xticks([]); ax_t.set_yticks([])
            ax_p.set_xticks([]); ax_p.set_yticks([])
        axes[r, 0].set_ylabel(label, fontsize=8.5, fontweight="bold", rotation=0, labelpad=88, va="center")

    fig.suptitle(
        "Phase 4 Zero-Shot Real Satellite Land-Cover Reconstruction (Trained Only on Synthetic NLMs)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0.11, 0.0, 1.0, 0.97])
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    out_dir = os.path.join(_PARENT, "out")
    plot_maskgit_gallery(
        os.path.join(out_dir, "maskgit_samples_v3.npz"),
        os.path.join(out_dir, "fig_maskgit_samples.png"),
    )
    plot_benchmarks_and_identifiability(
        out_dir,
        os.path.join(out_dir, "fig_v3_benchmarks_and_identifiability.png"),
    )
    plot_valid_ensembles_32x32(
        out_dir,
        os.path.join(out_dir, "fig_valid_ensembles_32x32.png"),
    )
    plot_real_satellite_reconstruction(
        out_dir,
        os.path.join(out_dir, "fig_real_satellite_reconstruction.png"),
    )
