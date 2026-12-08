"""Train InverseNetV3 (Multi-Scale Residual U-Net) on Colab GPU.

Key upgrades over train2.py (v2):
- Multi-scale Residual U-Net + Dilated Bottleneck (`base_c=128`, GroupNorm + SiLU).
- Exact 8-way D4 random rotation & flip augmentation on every training batch!
- Distance & boundary-weighted focal BCE loss (targets hard corner pairs directly).
- Trains on exact+noise metrics AND pre-cached ForwardNetV3 predicted metrics (so zero
  CPU canonicalization bottleneck inside the training loop!).

Usage:
    python3 -m v3.train_inverse_v3 \
        --train32 data/train32_v3.npz \
        --train64 data/train64_v3.npz \
        --val data/test32_v3.npz \
        --norm data/normalizer_v3.npz \
        --forward checkpoints/forward_v3_best.pt \
        --epochs 50 --base-c 128 --out checkpoints/inverse_v3.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from v3.dataset_v3 import NormalizerV3
from v3.models_v3 import ForwardNetV3, InverseNetV3, inverse_affinity_loss, load_ckpt_safe
from v3.symmetry import (
    OFFSET_DIST,
    affinity_targets_np,
    apply_d4_affinities_torch,
    apply_d4_spatial_torch,
)


def load_forward_v3(path, device):
    ckpt = load_ckpt_safe(path, map_location=device)
    model = ForwardNetV3(width=ckpt["width"], n_blocks=ckpt["n_blocks"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def precompute_forward_inputs(fwd_model, L_np, device, batch_maps=128):
    """Precompute ForwardNetV3 predictions once on GPU and store as float16 values + bool NaN mask
    in RAM so InverseNetV3 GPU epochs run at full speed without CPU window overhead!
    """
    N, H, W = L_np.shape
    v_out = np.empty((N, 56, H, W), dtype=np.float16)
    n_out = np.empty((N, 56, H, W), dtype=np.bool_)
    t0 = time.time()
    for s in range(0, N, batch_maps):
        V, NL = fwd_model.predict_maps_batch(L_np[s:s + batch_maps], device=device)
        nan = (NL > 0)
        v_clean = (V * (~nan).float()).numpy().astype(np.float16)
        v_out[s:s + batch_maps] = v_clean
        n_out[s:s + batch_maps] = nan.numpy()
    print(f"   Precomputed ForwardNetV3 predictions for {N} ({H}x{W}) maps in {time.time() - t0:.1f}s", flush=True)
    return v_out, n_out


def batch_targets_torch(L_batch):
    ts = [affinity_targets_np(l) for l in L_batch]
    T = torch.from_numpy(np.stack([a for a, _ in ts]))
    K = torch.from_numpy(np.stack([b for _, b in ts]))
    return T, K


@torch.no_grad()
def evaluate_inverse(model, L_val, M_val, fwd_val_v, fwd_val_n, norm, device):
    model.eval()
    T, K = batch_targets_torch(L_val)
    T, K = T.to(device), K.to(device)
    d1 = torch.as_tensor(OFFSET_DIST == 1, device=device).view(1, -1, 1, 1)
    dfar = torch.as_tensor(OFFSET_DIST >= 2, device=device).view(1, -1, 1, 1)

    xe = torch.from_numpy(norm(M_val)).to(device)
    xp = torch.cat([
        torch.from_numpy(fwd_val_v.astype(np.float32)),
        torch.from_numpy(fwd_val_n.astype(np.float32)),
    ], dim=1).to(device)

    out = {}
    for tag, x in (("exact", xe), ("pred", xp)):
        # Evaluate in chunks of 32
        preds = []
        for s in range(0, len(x), 32):
            with torch.amp.autocast(device_type=device, enabled=(device == "cuda")):
                preds.append(model(x[s:s + 32]).float())
        logits = torch.cat(preds, dim=0)
        ok = (logits > 0) == (T > 0.5)
        out[f"{tag}_acc_all"] = float(ok[K].float().mean().item())
        out[f"{tag}_acc_d1"] = float(ok[K & d1].float().mean().item())
        out[f"{tag}_acc_far"] = float(ok[K & dfar].float().mean().item())
        # Exact all-pairs-right rate (strictest raw metric before decoding!)
        per_map_ok = (ok | ~K).all(dim=(1, 2, 3))
        out[f"{tag}_all_pairs_ok"] = float(per_map_ok.float().mean().item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train32", type=str, required=True)
    ap.add_argument("--train64", type=str, default="")
    ap.add_argument("--val", type=str, required=True)
    ap.add_argument("--norm", type=str, required=True)
    ap.add_argument("--forward", type=str, default="", help="Path to ForwardNetV3 checkpoint")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--base-c", type=int, default=128)
    ap.add_argument("--bs32", type=int, default=64)
    ap.add_argument("--bs64", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise-sd", type=float, default=0.25)
    ap.add_argument("--focal-gamma", type=float, default=1.5)
    ap.add_argument("--boundary-boost", type=float, default=3.0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--val-maps", type=int, default=200)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"[InverseNetV3] device={device} amp={use_amp} base_c={args.base_c}", flush=True)

    norm = NormalizerV3.load(args.norm)
    fwd = load_forward_v3(args.forward, device) if args.forward and os.path.exists(args.forward) else None

    datasets = []
    for path, bs in ((args.train32, args.bs32), (args.train64, args.bs64)):
        if not path or not os.path.exists(path):
            continue
        d = np.load(path)
        L, M = d["landscapes"], d["metrics"]
        fv, fn = precompute_forward_inputs(fwd, L, device) if fwd is not None else (None, None)
        datasets.append(dict(L=L, M=M, fv=fv, fn=fn, bs=bs))

    dv = np.load(args.val)
    L_val, M_val = dv["landscapes"][:args.val_maps], dv["metrics"][:args.val_maps]
    if fwd is not None:
        fv_val, fn_val = precompute_forward_inputs(fwd, L_val, device)
    else:
        xv = norm(M_val)
        fv_val, fn_val = xv[:, :56].astype(np.float16), (xv[:, 56:] > 0.5)

    model = InverseNetV3(c_in=112, base_c=args.base_c).to(device)
    if args.resume and os.path.exists(args.resume):
        ckpt = load_ckpt_safe(args.resume, map_location=device)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(sd)
        print(f"[InverseNetV3] Resumed weights from {args.resume}", flush=True)

    print(f"[InverseNetV3] Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    batch_specs = [(si, b) for si, ds in enumerate(datasets) for b in range(len(ds["L"]) // ds["bs"])]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(batch_specs), pct_start=0.08
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_far = -1.0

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

            # Half exact metrics (with random noise), half ForwardNetV3 predicted metrics
            x = torch.from_numpy(norm(ds["M"][idx]))
            # Keep 20% completely clean, 30% exact + random noise, 50% forward-predicted
            n_clean = max(1, bs // 5)
            n_half = bs // 2
            if args.noise_sd > 0:
                noise_scale = args.noise_sd * torch.rand(n_half - n_clean, 1, 1, 1)
                x[n_clean:n_half, :56] += noise_scale * torch.randn_like(x[n_clean:n_half, :56])
            if ds["fv"] is not None:
                x[n_half:, :56] = torch.from_numpy(ds["fv"][idx[n_half:]].astype(np.float32))
                x[n_half:, 56:] = torch.from_numpy(ds["fn"][idx[n_half:]].astype(np.float32))

            T, K = batch_targets_torch(ds["L"][idx])

            # Exact 8-way D4 symmetry augmentation on the whole batch!
            g = int(np.random.randint(8))
            if g != 0:
                x = apply_d4_spatial_torch(x, g)
                T = apply_d4_affinities_torch(T, g)
                K = apply_d4_affinities_torch(K, g)

            x = x.to(device, non_blocking=True)
            T = T.to(device, non_blocking=True)
            K = K.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                logits = model(x)
                loss = inverse_affinity_loss(
                    logits, T, K,
                    focal_gamma=args.focal_gamma,
                    boundary_boost=args.boundary_boost,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())

        dt = time.time() - t0
        stats = evaluate_inverse(model, L_val, M_val, fv_val, fn_val, norm, device)
        print(f"ep {ep + 1:02d}/{args.epochs} loss={tot_loss / len(batch_specs):.5f} "
              f"exact(all={stats['exact_acc_all']:.5f} far={stats['exact_acc_far']:.5f} maps={stats['exact_all_pairs_ok']:.3f}) "
              f"pred(all={stats['pred_acc_all']:.5f} far={stats['pred_acc_far']:.5f} maps={stats['pred_all_pairs_ok']:.3f}) "
              f"({dt:.1f}s)", flush=True)

        ckpt_obj = dict(
            base_c=args.base_c,
            epoch=ep + 1,
            stats=stats,
            state_dict=model.state_dict(),
        )
        torch.save(ckpt_obj, args.out)
        score = 0.5 * (stats["exact_acc_far"] + stats["pred_acc_far"])
        if score > best_far:
            best_far = score
            torch.save(ckpt_obj, args.out.replace(".pt", "_best.pt"))


if __name__ == "__main__":
    main()
