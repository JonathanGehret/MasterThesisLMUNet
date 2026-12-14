"""Phase 3 / Issue #11: Interactive Ecological Landscape Generator (Gradio UI).

Wraps `MaskGITNetV3` (Classifier-Free Guided discrete masked generator, k=1..56) and
boundary-preserving exact-metric polish (`valid_ensemble_v3.py`) in a two-tab web UI:
  - Tab 1: Single / Multi-Metric Sliders -> generate 4 diverse landscapes + exact metric table + CSV export
  - Tab 2: Spatial Gradient Painter (Left vs. Right targets) -> generate 64x64 / 128x128 gradient landscapes

Usage:
    python3 -m v3.demo_gradio --ckpt checkpoints/maskgit_cfg_v3.pt --norm data/normalizer_mixed.npz --share
"""
import argparse
import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.dataset_v3 import NormalizerV3
from v3.maskgit_v3 import MaskGITNetV3, sample_maskgit
from v3.models_v3 import load_ckpt_safe
from v3.valid_ensemble_v3 import polish_single_metric_exact

PALETTE = ListedColormap(["#2b5c8f", "#2d7d46", "#88c057", "#e6c24c", "#c85a32"])
SLIDER_METRICS = ("contag", "ed", "shdi", "ai", "lpi", "pr")


def _norm_scalar(val, metric_idx, norm):
    x = np.sign(val) * np.log1p(abs(val))
    return float((x - norm.mu[metric_idx]) / norm.sd[metric_idx])


def _render_grid_figure(samples, titles, split_line=False):
    n = len(samples)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.8 * rows), dpi=140)
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(samples[i], cmap=PALETTE, vmin=0, vmax=4, interpolation="nearest")
            if split_line:
                ax.axvline(samples[i].shape[1] / 2.0 - 0.5, color="white", linestyle="--", lw=1.2, alpha=0.85)
            ax.set_title(titles[i], fontsize=9.5, fontweight="bold")
        else:
            ax.axis("off")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return fig


def _export_csv(arr, prefix="landscape"):
    fd, path = tempfile.mkstemp(prefix=f"{prefix}_", suffix=".csv")
    os.close(fd)
    np.savetxt(path, arr.astype(np.int32), fmt="%d", delimiter=",")
    return path


def build_demo(model, norm, device):
    import gradio as gr

    def generate_from_metrics(
        use_contag, v_contag,
        use_ed, v_ed,
        use_shdi, v_shdi,
        use_ai, v_ai,
        use_lpi, v_lpi,
        use_pr, v_pr,
        size, n_samples, cfg_scale, do_polish, seed,
    ):
        rng = np.random.default_rng(int(seed))
        torch.manual_seed(int(seed))
        B, H, W = int(n_samples), int(size), int(size)
        mv = torch.zeros((B, 56, H, W), dtype=torch.float32)
        mn = torch.zeros((B, 56, H, W), dtype=torch.float32)
        om = torch.zeros((B, 56, H, W), dtype=torch.float32)
        mf = torch.ones((B, 1, H, W), dtype=torch.float32)

        active = []
        for flag, m, val in (
            (use_contag, "contag", v_contag),
            (use_ed, "ed", v_ed),
            (use_shdi, "shdi", v_shdi),
            (use_ai, "ai", v_ai),
            (use_lpi, "lpi", v_lpi),
            (use_pr, "pr", v_pr),
        ):
            if flag:
                idx = METRICS.index(m)
                mv[:, idx] = _norm_scalar(float(val), idx, norm)
                om[:, idx] = 1.0
                active.append((m, float(val)))

        samples = sample_maskgit(
            model, mv, mn, om, mf,
            steps=20, temperature=1.0, choice_temp=4.5,
            cfg_scale=float(cfg_scale), device=device,
        )

        # Optional boundary-preserving exact polish when a single metric is selected
        if do_polish and len(active) == 1:
            m_name, tgt = active[0]
            tol = 0.01 if m_name == "pr" else (0.015 if m_name in ("ed", "shdi") else 0.6)
            polished = []
            for s in samples:
                ps, _, _, _ = polish_single_metric_exact(s, m_name, tgt, tol, rng, max_steps=120)
                polished.append(ps)
            samples = np.stack(polished)

        rows = []
        titles = []
        for i, ls in enumerate(samples):
            gm = compute_metrics(ls)
            rows.append([
                f"Sample {i + 1}",
                round(float(gm["contag"]), 2) if not np.isnan(gm["contag"]) else None,
                round(float(gm["ed"]), 3),
                round(float(gm["shdi"]), 3),
                round(float(gm["ai"]), 2) if not np.isnan(gm["ai"]) else None,
                round(float(gm["lpi"]), 2),
                int(gm["pr"]),
            ])
            titles.append(f"Sample {i + 1}\ncontag={gm['contag']:.1f}  ed={gm['ed']:.2f}  ai={gm['ai']:.0f}")

        fig = _render_grid_figure(samples, titles, split_line=False)
        csv_path = _export_csv(samples[0], prefix="lmunet_sample1")
        return fig, rows, csv_path

    def generate_gradient(
        l_contag, r_contag, l_ed, r_ed, l_ai, r_ai,
        size, n_samples, cfg_scale, seed,
    ):
        torch.manual_seed(int(seed))
        B, H, W = int(n_samples), int(size), int(size)
        mv = torch.zeros((B, 56, H, W), dtype=torch.float32)
        mn = torch.zeros((B, 56, H, W), dtype=torch.float32)
        om = torch.zeros((B, 56, H, W), dtype=torch.float32)
        mf = torch.ones((B, 1, H, W), dtype=torch.float32)
        alpha = torch.linspace(0.0, 1.0, W).view(1, 1, W)

        for m, vl, vr in (("contag", l_contag, r_contag), ("ed", l_ed, r_ed), ("ai", l_ai, r_ai)):
            idx = METRICS.index(m)
            nl = _norm_scalar(float(vl), idx, norm)
            nr = _norm_scalar(float(vr), idx, norm)
            mv[:, idx] = (1.0 - alpha) * nl + alpha * nr
            om[:, idx] = 1.0

        samples = sample_maskgit(
            model, mv, mn, om, mf,
            steps=22, temperature=1.0, choice_temp=4.5,
            cfg_scale=float(cfg_scale), device=device,
        )

        rows, titles = [], []
        for i, ls in enumerate(samples):
            gl = compute_metrics(ls[:, :W // 2])
            gr = compute_metrics(ls[:, W // 2:])
            rows.append([
                f"Sample {i + 1}",
                f"{gl['contag']:.1f} → {gr['contag']:.1f}",
                f"{gl['ed']:.2f} → {gr['ed']:.2f}",
                f"{gl['ai']:.1f} → {gr['ai']:.1f}",
            ])
            titles.append(f"Sample {i + 1}\nL: contag={gl['contag']:.0f}, ai={gl['ai']:.0f} → R: {gr['contag']:.0f}, {gr['ai']:.0f}")

        fig = _render_grid_figure(samples, titles, split_line=True)
        csv_path = _export_csv(samples[0], prefix="lmunet_gradient1")
        return fig, rows, csv_path

    with gr.Blocks(title="LMUNet Ecological Landscape Generator") as demo:
        gr.Markdown(
            "# LMUNet Ecological Landscape Generator (`MaskGITNetV3`)\n"
            "Generate diverse, valid 5-class ecological landscapes from **1 to 6 target metrics** "
            "or **smooth left-to-right spatial gradients**, verified with exact `landscapemetrics` formulas."
        )

        with gr.Tab("Single / Multi-Metric Sliders"):
            with gr.Row():
                with gr.Column(scale=1):
                    use_contag = gr.Checkbox(label="Use Contagion (contag)", value=True)
                    v_contag = gr.Slider(5, 80, value=38, step=1, label="contag (0–100)")
                    use_ed = gr.Checkbox(label="Use Edge Density (ed)", value=False)
                    v_ed = gr.Slider(0.1, 1.3, value=0.60, step=0.02, label="ed (edges/cell)")
                    use_shdi = gr.Checkbox(label="Use Shannon Diversity (shdi)", value=False)
                    v_shdi = gr.Slider(0.3, 1.6, value=1.25, step=0.05, label="shdi")
                    use_ai = gr.Checkbox(label="Use Aggregation Index (ai)", value=False)
                    v_ai = gr.Slider(30, 96, value=75, step=1, label="ai (0–100)")
                    use_lpi = gr.Checkbox(label="Use Largest Patch Index (lpi)", value=False)
                    v_lpi = gr.Slider(10, 80, value=35, step=1, label="lpi (%)")
                    use_pr = gr.Checkbox(label="Use Patch Richness (pr)", value=False)
                    v_pr = gr.Slider(2, 5, value=3, step=1, label="pr (classes)")
                    with gr.Row():
                        size = gr.Dropdown([32, 64], value=32, label="Grid Size")
                        n_samples = gr.Slider(1, 6, value=4, step=1, label="# Samples")
                    with gr.Row():
                        cfg_scale = gr.Slider(1.0, 3.5, value=2.0, step=0.1, label="CFG Scale")
                        do_polish = gr.Checkbox(label="Exact 1-metric polish", value=True)
                        seed = gr.Number(value=42, precision=0, label="Seed")
                    btn1 = gr.Button("Generate Landscapes", variant="primary")
                with gr.Column(scale=2):
                    out_plot1 = gr.Plot(label="Generated Landscapes")
                    out_tbl1 = gr.Dataframe(
                        headers=["Sample", "contag", "ed", "shdi", "ai", "lpi", "pr"],
                        label="Exact Achieved Metrics",
                    )
                    out_csv1 = gr.File(label="Download Sample 1 as CSV (R / QGIS ready)")
            btn1.click(
                generate_from_metrics,
                inputs=[
                    use_contag, v_contag, use_ed, v_ed, use_shdi, v_shdi,
                    use_ai, v_ai, use_lpi, v_lpi, use_pr, v_pr,
                    size, n_samples, cfg_scale, do_polish, seed,
                ],
                outputs=[out_plot1, out_tbl1, out_csv1],
            )

        with gr.Tab("Spatial Gradient Painter (Left → Right)"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Left Half Targets (e.g. Fragmented)")
                    l_contag = gr.Slider(5, 80, value=25, step=1, label="Left contag")
                    l_ed = gr.Slider(0.1, 1.3, value=1.00, step=0.05, label="Left ed")
                    l_ai = gr.Slider(30, 96, value=45, step=1, label="Left ai")
                    gr.Markdown("### Right Half Targets (e.g. Connected)")
                    r_contag = gr.Slider(5, 80, value=45, step=1, label="Right contag")
                    r_ed = gr.Slider(0.1, 1.3, value=0.25, step=0.05, label="Right ed")
                    r_ai = gr.Slider(30, 96, value=88, step=1, label="Right ai")
                    with gr.Row():
                        g_size = gr.Dropdown([64, 128], value=64, label="Grid Size")
                        g_n = gr.Slider(1, 4, value=4, step=1, label="# Samples")
                        g_cfg = gr.Slider(1.0, 3.5, value=2.0, step=0.1, label="CFG Scale")
                        g_seed = gr.Number(value=7, precision=0, label="Seed")
                    btn2 = gr.Button("Generate Spatial Gradient", variant="primary")
                with gr.Column(scale=2):
                    out_plot2 = gr.Plot(label="Generated Spatial Gradient Landscapes")
                    out_tbl2 = gr.Dataframe(
                        headers=["Sample", "contag (L → R)", "ed (L → R)", "ai (L → R)"],
                        label="Left vs. Right Achieved Metrics",
                    )
                    out_csv2 = gr.File(label="Download Sample 1 as CSV (R / QGIS ready)")
            btn2.click(
                generate_gradient,
                inputs=[l_contag, r_contag, l_ed, r_ed, l_ai, r_ai, g_size, g_n, g_cfg, g_seed],
                outputs=[out_plot2, out_tbl2, out_csv2],
            )
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to MaskGITNetV3 .pt checkpoint")
    ap.add_argument("--norm", type=str, required=True, help="Path to NormalizerV3 .npz")
    ap.add_argument("--share", action="store_true", help="Create public Gradio share URL (ideal for Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NormalizerV3.load(args.norm)
    ckpt = load_ckpt_safe(args.ckpt, map_location=device)
    model = MaskGITNetV3(n_metrics=56, base_c=ckpt["base_c"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    demo = build_demo(model, norm, device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
