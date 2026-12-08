"""Train ForwardNetV3 on deduplicated S5 x D4 canonical 5x5 windows (Colab GPU).

Key upgrades over forward2.py (v2):
- Deduplicates windows jointly under S5 x D4 (up to 960x symmetry collapse!) — no need
  for the network to waste capacity memorizing rotations/flips/label permutations.
- 3x loss weighting on the 16 label-identity metrics (Step 0 discovery).
- GPU mixed precision (AMP) + large batch training (4096-8192) -> ~20-40x faster on L4/A100.

Usage:
    python3 -m v3.train_forward_v3 \
        --train data/train32_v3.npz data/train64_v3.npz \
        --val data/test32_v3.npz \
        --norm data/normalizer_v3.npz \
        --epochs 40 --width 512 --blocks 8 --bs 8192 \
        --out checkpoints/forward_v3.pt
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

from v3.dataset_v3 import NormalizerV3
from v3.models_v3 import ForwardNetV3, canonical_windows_to_onehot6, forward_v3_loss, load_ckpt_safe
from v3.symmetry import LABEL_METRIC_IDX, canonical_windows_s5_d4


def _dedup_s5_d4(k, m):
    v = np.ascontiguousarray((k + 10).astype(np.uint8)).view("S25").ravel()
    _, idx = np.unique(v, return_index=True)
    return k[idx], m[idx]


def collect_unique_s5_d4_windows(paths, chunk_maps=400):
    """Extract all distinct S5 x D4 canonical 5x5 windows and their 56 exact metrics."""
    keys_all, targets_all = [], []
    for p in paths:
        d = np.load(p, mmap_mode="r")
        L, M = d["landscapes"], d["metrics"]
        for s in range(0, len(L), chunk_maps):
            L_sub = np.asarray(L[s:s + chunk_maps], dtype=np.int8)
            M_sub = np.asarray(M[s:s + chunk_maps], dtype=np.float16)
            k = canonical_windows_s5_d4(L_sub)
            m = M_sub.transpose(0, 2, 3, 1).reshape(-1, M_sub.shape[1])
            k, m = _dedup_s5_d4(k, m)
            keys_all.append(k)
            targets_all.append(m)
        k, m = _dedup_s5_d4(np.concatenate(keys_all), np.concatenate(targets_all))
        keys_all, targets_all = [k], [m]
    return keys_all[0], targets_all[0]


def evaluate_forward(model, L_val, M_val, norm, device="cuda"):
    X_val = norm(M_val)
    V_true = torch.from_numpy(X_val[:, :56])
    N_true = torch.from_numpy(X_val[:, 56:])
    V_pred, NL_pred = model.predict_maps_batch(L_val, device=device)

    mask = N_true < 0.5
    r2_all = []
    r2_16 = []
    idx16 = set(LABEL_METRIC_IDX)
    for k in range(56):
        mk = mask[:, k]
        if mk.sum() > 10:
            y = V_true[:, k][mk]
            yh = V_pred[:, k][mk]
            val = 1.0 - ((y - yh) ** 2).sum().item() / (((y - y.mean()) ** 2).sum().item() + 1e-12)
            r2_all.append(val)
            if k in idx16:
                r2_16.append(val)

    err = (V_pred - V_true).abs() * mask
    nan_ok = (NL_pred > 0).float() == N_true
    win_ok_01 = ((err < 0.01).all(1) & nan_ok.all(1)).float().mean().item()
    win16_ok_05 = ((err[:, LABEL_METRIC_IDX] < 0.05).all(1) & nan_ok[:, LABEL_METRIC_IDX].all(1)).float().mean().item()
    nan_acc_16 = nan_ok[:, LABEL_METRIC_IDX].float().mean().item()
    return dict(
        mean_r2=round(float(np.mean(r2_all)), 5),
        median_r2=round(float(np.median(r2_all)), 5),
        min_r2=round(float(np.min(r2_all)), 5),
        mean_r2_16=round(float(np.mean(r2_16)), 5),
        min_r2_16=round(float(np.min(r2_16)), 5),
        nan_acc_16=round(nan_acc_16, 5),
        win_all_within_0p01sd=round(win_ok_01, 4),
        win16_within_0p05sd=round(win16_ok_05, 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--label-weight", type=float, default=3.0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--val-maps", type=int, default=100)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"[ForwardNetV3] device={device} amp={use_amp}", flush=True)

    norm = NormalizerV3.load(args.norm)
    t0 = time.time()
    K, Mw = collect_unique_s5_d4_windows(args.train)
    V_np, N_np = norm.normalize_windows(Mw)
    K_t = torch.from_numpy(K)  # keep int8 on CPU RAM, transfer batches to GPU
    V_t = torch.from_numpy(V_np)
    N_t = torch.from_numpy(N_np)
    print(f"[ForwardNetV3] Unique S5xD4 windows: {len(K):,} ({time.time() - t0:.1f}s)", flush=True)

    d_val = np.load(args.val)
    L_val = d_val["landscapes"][:args.val_maps]
    M_val = d_val["metrics"][:args.val_maps]

    model = ForwardNetV3(width=args.width, n_blocks=args.blocks).to(device)
    if args.resume and os.path.exists(args.resume):
        ckpt = load_ckpt_safe(args.resume, map_location=device)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(sd)
        print(f"[ForwardNetV3] Resumed weights from {args.resume}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ForwardNetV3] Parameters: {n_params:,}", flush=True)

    n_batches = max(1, len(K) // args.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * n_batches, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_min_r2_16 = -1e9

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(K))
        t1 = time.time()
        tot_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * args.bs:(b + 1) * args.bs]
            x = canonical_windows_to_onehot6(K_t[idx].to(device, non_blocking=True))
            vt = V_t[idx].to(device, non_blocking=True)
            nt = N_t[idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                vp, nlp = model(x)
                loss = forward_v3_loss(vp, nlp, vt, nt, label_weight=args.label_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())

        dt = time.time() - t1
        if (ep + 1) % 2 == 0 or ep == 0 or (ep + 1) == args.epochs:
            stats = evaluate_forward(model, L_val, M_val, norm, device=device)
            print(f"ep {ep + 1:02d}/{args.epochs} loss={tot_loss / n_batches:.5f} "
                  f"R2(all)={stats['mean_r2']:.4f}/med={stats['median_r2']:.4f}/min={stats['min_r2']:.4f} "
                  f"R2(16)={stats['mean_r2_16']:.4f}/min={stats['min_r2_16']:.4f} "
                  f"win16<0.05sd={stats['win16_within_0p05sd']:.4f} ({dt:.1f}s)", flush=True)
            ckpt_obj = dict(
                width=args.width,
                n_blocks=args.blocks,
                epoch=ep + 1,
                stats=stats,
                state_dict=model.state_dict(),
            )
            torch.save(ckpt_obj, args.out)
            if stats["min_r2_16"] > best_min_r2_16:
                best_min_r2_16 = stats["min_r2_16"]
                best_path = args.out.replace(".pt", "_best.pt")
                torch.save(ckpt_obj, best_path)
        else:
            print(f"ep {ep + 1:02d}/{args.epochs} loss={tot_loss / n_batches:.5f} ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
