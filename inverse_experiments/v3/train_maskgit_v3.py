"""Phase 3 (Issue #6): Train Conditional MaskGIT Landscape Generator on Colab GPU.

Trains a single unified MaskGITNetV3 with random metric-channel & spatial dropout so it can:
  - Reconstruct exact landscapes from all 56 dense metrics
  - Generate diverse landscapes from sparse subsets (3-20 chosen ecological metrics)
  - Generate landscapes from global scalar targets or spatial gradients

Supports both single-family (randomcluster) and multi-family (Phase 4 diverse NLMs) datasets!

Usage:
    python3 -m v3.train_maskgit_v3 \
        --train32 data/train32.npz --train64 data/train64.npz \
        --val data/test32.npz --norm data/normalizer_v3.npz \
        --epochs 40 --base-c 96 --out checkpoints/maskgit_v3.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS, compute_metrics
from v3.dataset_v3 import NormalizerV3
from v3.identifiability_sweep import METRIC_SUBSETS
from v3.maskgit_v3 import (
    MaskGITNetV3,
    build_training_conditioning,
    maskgit_cosine_mask,
    random_s5_permute_torch,
    sample_maskgit,
)
from v3.symmetry import apply_d4_spatial_torch


def pairwise_diversity(samples):
    """Mean normalized S5-invariant pairwise disagreement across generated samples (M, H, W).
    Uses adjacent-pair (N4) boundary indicator disagreement so class permutation never inflates diversity.
    """
    M = len(samples)
    if M < 2:
        return 0.0
    # Label-invariant structural fingerprint: horizontal + vertical same-class edges
    feats = []
    for ls in samples:
        eh = (ls[:, :-1] == ls[:, 1:]).ravel()
        ev = (ls[:-1, :] == ls[1:, :]).ravel()
        feats.append(np.concatenate([eh, ev]))
    feats = np.stack(feats)
    dists = []
    for i in range(M):
        for j in range(i + 1, M):
            dists.append(float((feats[i] != feats[j]).mean()))
    return float(np.mean(dists))


@torch.no_grad()
def evaluate_maskgit_generation(model, L_val, M_val, norm, device, n_eval=8, n_samples=4):
    """Evaluate both (a) eco_5 global metric fidelity and (b) sample diversity on validation maps."""
    eco5 = METRIC_SUBSETS["eco_5"]
    eco5_idx = [METRICS.index(m) for m in eco5]
    x_all = torch.from_numpy(norm(M_val[:n_eval]))
    B, _, H, W = x_all.shape

    abs_errs = {m: [] for m in eco5}
    divs = []
    for i in range(B):
        # Compute target global eco_5 metrics from exact ground-truth landscape
        tgt_global = compute_metrics(L_val[i])
        # Build global conditioning tensor replicated n_samples times
        val = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        nan = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        obs = torch.zeros((n_samples, 56, H, W), dtype=torch.float32)
        mode = torch.ones((n_samples, 1, H, W), dtype=torch.float32)
        valid_i = (1.0 - x_all[i, 56:]).clamp(min=0.0)
        for c in eco5_idx:
            denom = valid_i[c].sum().clamp(min=1.0)
            mv = (x_all[i, c] * valid_i[c]).sum() / denom
            val[:, c] = mv
            obs[:, c] = 1.0

        gen = sample_maskgit(model, val, nan, obs, mode, steps=16, temperature=1.0, choice_temp=4.5, device=device)
        divs.append(pairwise_diversity(gen))
        for g in gen:
            gm = compute_metrics(g)
            for m in eco5:
                if not (np.isnan(tgt_global[m]) or np.isnan(gm[m])):
                    abs_errs[m].append(abs(gm[m] - tgt_global[m]))

    return dict(
        mean_diversity=round(float(np.mean(divs)), 4),
        eco5_mae={m: round(float(np.mean(v)), 4) if v else None for m, v in abs_errs.items()},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train32", type=str, required=True)
    ap.add_argument("--train64", type=str, default="")
    ap.add_argument("--val", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--base-c", type=int, default=96)
    ap.add_argument("--bs32", type=int, default=32)
    ap.add_argument("--bs64", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"[MaskGITNetV3] device={device} amp={use_amp} base_c={args.base_c}", flush=True)

    norm = NormalizerV3.load(args.norm)
    eco_presets = [[METRICS.index(m) for m in METRIC_SUBSETS[k]] for k in ("eco_3", "eco_5", "eco_10", "top_20")]
    single_pool = [METRICS.index(m) for m in ("contag", "shdi", "ai", "ed", "pd", "sidi", "lsi", "iji", "joinent", "condent", "pladj", "cohesion")]

    datasets = []
    for path, bs in ((args.train32, args.bs32), (args.train64, args.bs64)):
        if path and os.path.exists(path):
            d = np.load(path)
            datasets.append(dict(L=d["landscapes"], M=d["metrics"], bs=bs))

    dv = np.load(args.val)
    L_val, M_val = dv["landscapes"][:32], dv["metrics"][:32]

    model = MaskGITNetV3(n_metrics=56, base_c=args.base_c).to(device)
    print(f"[MaskGITNetV3] Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    batch_specs = [(si, b) for si, ds in enumerate(datasets) for b in range(len(ds["L"]) // ds["bs"])]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(batch_specs), pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for ep in range(args.epochs):
        model.train()
        order = np.random.permutation(len(batch_specs))
        perms = [np.random.permutation(len(ds["L"])) for ds in datasets]
        t0, tot_loss = time.time(), 0.0

        for bi in order:
            si, b = batch_specs[bi]
            ds = datasets[si]
            bs = ds["bs"]
            idx = perms[si][b * bs:(b + 1) * bs]

            x = torch.from_numpy(norm(ds["M"][idx]))
            L_tgt = torch.from_numpy(ds["L"][idx].astype(np.int64))

            # D4 spatial augmentation + random S5 class permutation
            g = int(np.random.randint(8))
            if g != 0:
                x = apply_d4_spatial_torch(x, g)
                L_tgt = apply_d4_spatial_torch(L_tgt, g)
            L_tgt = random_s5_permute_torch(L_tgt)

            mv, mn, om, mf = build_training_conditioning(x, eco_preset_indices=eco_presets, single_metric_pool=single_pool)
            mv, mn, om, mf = mv.to(device), mn.to(device), om.to(device), mf.to(device)
            L_tgt = L_tgt.to(device)
            tokens_in, is_masked = maskgit_cosine_mask(L_tgt)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                logits = model(tokens_in, mv, mn, om, mf)
                loss = F.cross_entropy(logits.permute(0, 2, 3, 1)[is_masked], L_tgt[is_masked])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())

        dt = time.time() - t0
        if (ep + 1) % 5 == 0 or (ep + 1) == args.epochs:
            stats = evaluate_maskgit_generation(model, L_val, M_val, norm, device)
            print(f"ep {ep + 1:02d}/{args.epochs} loss={tot_loss / len(batch_specs):.4f} "
                  f"div={stats['mean_diversity']:.4f} eco5_mae={stats['eco5_mae']} ({dt:.1f}s)", flush=True)
            torch.save(dict(base_c=args.base_c, epoch=ep + 1, stats=stats, state_dict=model.state_dict()), args.out)
        else:
            print(f"ep {ep + 1:02d}/{args.epochs} loss={tot_loss / len(batch_specs):.4f} ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
