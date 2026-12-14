"""Train ResidualRefinerV3 (Phase 2B Path B — Syndrome-Guided Neural Error Corrector).

Trains a U-Net to fix the last 1-6 residual mistakes on a draft landscape by feeding
(draft_onehot, target_metrics, ForwardNetV3(draft), residual, 16-metric syndrome beacon)
directly into a 5-class per-pixel correction head.

Training corruptions mimic the exact mistakes seen after InverseNetV3 + Potts MAP decoding:
  - 1 to 4 shape-preserving single-patch relabels
  - 1 adjacent 2-patch label swap
  - 1 to 4 boundary single-pixel flips
  - 15% clean (no-op) maps so the refiner learns NEVER to break an already-correct map!

Usage:
    python3 -m v3.train_refiner_v3 \
        --train32 data/train32_v3.npz \
        --train64 data/train64_v3.npz \
        --val data/test32_v3.npz \
        --norm data/normalizer_v3.npz \
        --forward checkpoints/forward_v3_best.pt \
        --epochs 25 --out checkpoints/refiner_v3.pt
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

from v3.dataset_v3 import NormalizerV3
from v3.decoder_v3 import _patch_boxes_and_adj
from v3.models_v3 import ForwardNetV3, ResidualRefinerV3, build_refiner_features, load_ckpt_safe
from v3.symmetry import apply_d4_spatial_np


def corrupt_landscape(ls, rng):
    """Inject realistic residual decoding errors while preserving most of the map (~95-99.5%)."""
    H, W = ls.shape
    out = ls.copy()
    if rng.random() < 0.15:
        return out  # identity example: must stay untouched!

    pid, n_p, cells, _, p_cls, adj8 = _patch_boxes_and_adj(ls)
    small = [q for q in range(n_p) if 1 <= len(cells[q]) <= max(30, H // 2)]
    rng.shuffle(small)

    # 1. Single-patch relabels (1..3 on 32x32, 1..5 on 64x64)
    n_relabel = int(rng.integers(1, 4 if H <= 32 else 6))
    used = set()
    done = 0
    for q in small:
        if done >= n_relabel:
            break
        if q in used or any(u in used for u in adj8[q]):
            continue
        forb = {int(p_cls[u]) for u in adj8[q]}
        opts = [c for c in range(5) if c != int(p_cls[q]) and c not in forb]
        if not opts:
            # Occasionally allow a merge error too so refiner can also fix wrong merges
            opts = [c for c in range(5) if c != int(p_cls[q])]
        nc = int(rng.choice(opts))
        for rr, cc in cells[q]:
            out[rr, cc] = nc
        used.add(q)
        done += 1

    # 2. 40% chance: adjacent 2-patch label swap
    if rng.random() < 0.40:
        for q in small:
            if q in used:
                continue
            for u in adj8[q]:
                if u in used or len(cells[u]) > 40:
                    continue
                ca, cb = int(p_cls[q]), int(p_cls[u])
                if ca == cb:
                    continue
                for rr, cc in cells[q]:
                    out[rr, cc] = cb
                for rr, cc in cells[u]:
                    out[rr, cc] = ca
                used.add(q)
                used.add(u)
                break
            else:
                continue
            break

    # 3. 35% chance: 1-3 boundary pixel flips (shape error)
    if rng.random() < 0.35:
        n_px = int(rng.integers(1, 4))
        for _ in range(n_px):
            rr, cc = int(rng.integers(H)), int(rng.integers(W))
            nb = out[max(0, rr - 1):min(H, rr + 2), max(0, cc - 1):min(W, cc + 2)]
            uniq = [int(v) for v in np.unique(nb) if int(v) != int(out[rr, cc])]
            if uniq:
                out[rr, cc] = int(rng.choice(uniq))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train32", type=str, required=True)
    ap.add_argument("--train64", type=str, default="")
    ap.add_argument("--val", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--forward", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--base-c", type=int, default=96)
    ap.add_argument("--bs32", type=int, default=32)
    ap.add_argument("--bs64", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--error-boost", type=float, default=10.0)
    ap.add_argument("--steps-per-ep", type=int, default=150)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--val-maps", type=int, default=100)
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"[ResidualRefinerV3] device={device} amp={use_amp}", flush=True)

    norm = NormalizerV3.load(args.norm)
    fckpt = load_ckpt_safe(args.forward, map_location=device)
    fwd = ForwardNetV3(width=fckpt["width"], n_blocks=fckpt["n_blocks"]).to(device)
    fwd.load_state_dict(fckpt["state_dict"])
    fwd.eval()

    datasets = []
    for path, bs in ((args.train32, args.bs32), (args.train64, args.bs64)):
        if path and os.path.exists(path):
            d = np.load(path)
            datasets.append(dict(L=d["landscapes"], M=d["metrics"], bs=bs))

    dv = np.load(args.val)
    L_val = dv["landscapes"][:args.val_maps]
    M_val = dv["metrics"][:args.val_maps]
    # Fixed corrupted validation set
    val_rng = np.random.default_rng(999)
    C_val = np.stack([corrupt_landscape(l, val_rng) for l in L_val])
    X_val_exact = torch.from_numpy(norm(M_val))
    FV_val, FNL_val = fwd.predict_maps_batch(C_val, device=device)

    model = ResidualRefinerV3(c_in=342, base_c=args.base_c).to(device)
    print(f"[ResidualRefinerV3] Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # Cap batches per epoch so ForwardNetV3 on-the-fly corruptions stay brisk (~1 min/ep on L4)
    steps_per_ep = min(args.steps_per_ep, sum(len(ds["L"]) // ds["bs"] for ds in datasets))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_fix_rate = -1.0

    for ep in range(args.epochs):
        model.train()
        t0, tot_loss = time.time(), 0.0
        for _ in range(steps_per_ep):
            ds = datasets[int(rng.integers(len(datasets)))]
            bs = ds["bs"]
            idx = rng.integers(len(ds["L"]), size=bs)
            L_true = ds["L"][idx]
            M_true = ds["M"][idx]

            # Random D4 augmentation on true map + metrics
            g = int(rng.integers(8))
            if g != 0:
                L_true = apply_d4_spatial_np(L_true, g)
                M_true = apply_d4_spatial_np(M_true, g)

            L_corr = np.stack([corrupt_landscape(l, rng) for l in L_true])
            tx = torch.from_numpy(norm(M_true))
            # Half the batch uses ForwardNetV3(L_true) as target so refiner works on predicted metrics too!
            h = bs // 2
            tx[h:] = fwd.predict_inverse_input(L_true[h:], device=device)

            fv, fnl = fwd.predict_maps_batch(L_corr, device=device)
            feats = build_refiner_features(L_corr, tx, fv, fnl).to(device, non_blocking=True)
            y_true = torch.from_numpy(L_true.astype(np.int64)).to(device, non_blocking=True)
            y_corr = torch.from_numpy(L_corr.astype(np.int64)).to(device, non_blocking=True)

            # Weight corrupted pixels strongly so model actively fixes errors instead of copying draft
            w_px = torch.where(y_true != y_corr, args.error_boost, 1.0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                logits = model(feats)
                ce = F.cross_entropy(logits, y_true, reduction="none")
                loss = (ce * w_px).sum() / w_px.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())

        # Validate: what fraction of corrupted pixels are fixed, and what fraction of maps become 100% exact?
        model.eval()
        with torch.no_grad():
            preds = []
            for s in range(0, len(C_val), 32):
                f_b = build_refiner_features(
                    C_val[s:s + 32], X_val_exact[s:s + 32], FV_val[s:s + 32], FNL_val[s:s + 32]
                ).to(device)
                with torch.amp.autocast(device_type=device, enabled=use_amp):
                    preds.append(model(f_b).argmax(1).cpu().numpy())
            P_val = np.concatenate(preds, axis=0)
        corr_mask = C_val != L_val
        fix_px = float((P_val[corr_mask] == L_val[corr_mask]).mean()) if corr_mask.any() else 1.0
        keep_px = float((P_val[~corr_mask] == L_val[~corr_mask]).mean())
        exact_maps = float((P_val == L_val).all(axis=(1, 2)).mean())
        print(f"ep {ep + 1:02d}/{args.epochs} loss={tot_loss / steps_per_ep:.4f} "
              f"fix_err_px={fix_px:.4f} keep_ok_px={keep_px:.5f} exact_maps={exact_maps:.3f} "
              f"({time.time() - t0:.1f}s)", flush=True)

        ckpt_obj = dict(
            base_c=args.base_c,
            epoch=ep + 1,
            stats=dict(fix_px=fix_px, keep_px=keep_px, exact_maps=exact_maps),
            state_dict=model.state_dict(),
        )
        torch.save(ckpt_obj, args.out)
        if exact_maps > best_fix_rate:
            best_fix_rate = exact_maps
            torch.save(ckpt_obj, args.out.replace(".pt", "_best.pt"))


if __name__ == "__main__":
    main()
