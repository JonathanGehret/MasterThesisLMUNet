"""Phase 1 & 2B GPU neural architectures for Inverse v3.

1. ForwardNetV3:
   Operates directly on S5 x D4 canonicalized 5x5 windows (collapsing 960x symmetry
   redundancy by construction!). Deep Pre-Norm Residual MLP -> 56 values + 56 NaN logits.

2. InverseNetV3:
   Multi-scale Residual U-Net + Dilated Bottleneck (GroupNorm + SiLU, size-agnostic)
   predicting 40 pairwise same-class affinity logits. Trained with distance/boundary-weighted
   focal BCE + full D4 augmentation, and supports exact 8x D4 Test-Time Augmentation (TTA).

3. ResidualRefinerV3:
   Syndrome-guided U-Net taking (draft_onehot, target, forward(draft), residual, 16-metric
   error beacon) -> direct 5-class per-pixel logit corrections over 2-3 iterative passes.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .symmetry import (
    LABEL_METRIC_IDX,
    OFFSETS,
    OFFSET_DIST,
    apply_d4_affinities_torch,
    apply_d4_spatial_torch,
    canonical_windows_s5_d4,
    d4_inverse,
)


# ---------------------------------------------------------------------------
# 1. ForwardNetV3 (S5 x D4 Canonical Pre-Norm ResMLP)
# ---------------------------------------------------------------------------
def canonical_windows_to_onehot6(k_int8):
    """k_int8: (B, 25) int8/long in {-1, 0, 1, 2, 3, 4} -> (B, 150) float32 one-hot.
    Channel 0 = outside (-1), channels 1..5 = canonical classes 0..4.
    """
    k = k_int8.long() if isinstance(k_int8, torch.Tensor) else torch.as_tensor(k_int8, dtype=torch.long)
    shifted = (k + 1).clamp(0, 5)  # -1 -> 0, 0..4 -> 1..5
    return F.one_hot(shifted, num_classes=6).reshape(k.shape[0], -1).float()


def load_ckpt_safe(path, map_location="cpu"):
    """Load PyTorch checkpoint safely across PyTorch 2.0–2.8+ (weights_only default changed in 2.6)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class ResMLPBlock(nn.Module):
    def __init__(self, width, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = F.silu(self.fc1(self.norm(x)))
        h = self.fc2(self.drop(h))
        return x + h


class ForwardNetV3(nn.Module):
    """Exact S5 x D4 invariant forward model: canonical 5x5 window -> 56 metrics + 56 NaN logits."""

    def __init__(self, width=512, n_blocks=8, n_metrics=56, dropout=0.0):
        super().__init__()
        self.width = width
        self.n_blocks = n_blocks
        self.n_metrics = n_metrics
        self.inp = nn.Linear(25 * 6, width)
        self.blocks = nn.ModuleList([ResMLPBlock(width, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 2 * n_metrics)

    def forward(self, oh6_flat):
        """oh6_flat: (B, 150) float -> (values (B, 56), nan_logits (B, 56))."""
        h = self.inp(oh6_flat)
        for blk in self.blocks:
            h = blk(h)
        o = self.out(F.silu(self.out_norm(h)))
        return o[:, :self.n_metrics], o[:, self.n_metrics:]

    @torch.no_grad()
    def predict_maps_batch(self, L_np, device="cuda", chunk=65536, amp=True):
        """Run on a batch of discrete landscapes L_np (B, H, W) int8 -> (V, N_logits) (B, 56, H, W).
        Deduplicates S5 x D4 canonical windows across the batch so repeated patches run once!
        """
        self.eval()
        L_np = np.asarray(L_np, dtype=np.int8)
        if L_np.ndim == 2:
            L_np = L_np[None]
        B, H, W = L_np.shape
        keys = canonical_windows_s5_d4(L_np, chunk_windows=max(50_000, H * W))  # (B*H*W, 25)
        views = np.ascontiguousarray((keys + 10).astype(np.uint8)).view("S25").ravel()
        _, u_idx, inv = np.unique(views, return_index=True, return_inverse=True)
        u_keys = keys[u_idx]

        U = len(u_keys)
        v_u = torch.empty((U, self.n_metrics), dtype=torch.float32)
        nl_u = torch.empty((U, self.n_metrics), dtype=torch.float32)

        dev = torch.device(device)
        use_amp = amp and dev.type == "cuda"
        for s in range(0, U, chunk):
            x = canonical_windows_to_onehot6(u_keys[s:s + chunk]).to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                vo, nlo = self(x)
            v_u[s:s + chunk] = vo.float().cpu()
            nl_u[s:s + chunk] = nlo.float().cpu()

        inv_t = torch.from_numpy(inv)
        V = v_u[inv_t].view(B, H, W, self.n_metrics).permute(0, 3, 1, 2).contiguous()
        NL = nl_u[inv_t].view(B, H, W, self.n_metrics).permute(0, 3, 1, 2).contiguous()
        return V, NL

    @torch.no_grad()
    def predict_inverse_input(self, L_np, device="cuda", chunk=65536, amp=True):
        """Return (B, 112, H, W) float32 tensor in InverseNetV3 input format."""
        V, NL = self.predict_maps_batch(L_np, device=device, chunk=chunk, amp=amp)
        nan = (NL > 0).float()
        return torch.cat([V * (1.0 - nan), nan], dim=1)


def forward_v3_loss(v_pred, nl_pred, v_tgt, n_tgt, label_weight=3.0, delta=0.15):
    """Weighted Huber + NaN BCE loss focusing extra capacity on the 16 label-identity metrics."""
    w = torch.ones(v_pred.shape[1], device=v_pred.device, dtype=v_pred.dtype)
    w[LABEL_METRIC_IDX] = float(label_weight)
    mask = (n_tgt < 0.5).float()
    val_err = F.huber_loss(v_pred, v_tgt, reduction="none", delta=delta) * mask * w[None, :]
    val_loss = val_err.sum() / (mask * w[None, :]).sum().clamp(min=1.0)
    nan_err = F.binary_cross_entropy_with_logits(nl_pred, n_tgt, reduction="none") * w[None, :]
    nan_loss = nan_err.sum() / (v_pred.shape[0] * w.sum())
    return val_loss + nan_loss


# ---------------------------------------------------------------------------
# 2. InverseNetV3 (Multi-Scale Residual U-Net + Dilated Bottleneck)
# ---------------------------------------------------------------------------
class GNResBlock(nn.Module):
    def __init__(self, c, dilation=1, groups=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(groups, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class InverseNetV3(nn.Module):
    """Multi-scale Residual U-Net mapping 112 metric/NaN maps -> 40 pairwise affinity logits.
    Uses GroupNorm so batch-size/map-size transfer (32x32 -> 64x64 -> 128x128) is rock-solid.
    """

    def __init__(self, c_in=112, base_c=128, c_out=len(OFFSETS)):
        super().__init__()
        self.c_in = c_in
        self.base_c = base_c
        self.c_out = c_out
        c1, c2, c3 = base_c, base_c * 2, base_c * 3

        self.stem = nn.Conv2d(c_in, c1, 3, padding=1)
        self.enc1 = nn.Sequential(GNResBlock(c1, 1), GNResBlock(c1, 2))

        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(GNResBlock(c2, 1), GNResBlock(c2, 2))

        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bot = nn.Sequential(
            GNResBlock(c3, 1),
            GNResBlock(c3, 2),
            GNResBlock(c3, 4),
            GNResBlock(c3, 1),
        )

        self.up1 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.fuse1 = nn.Conv2d(c2 * 2, c2, 1, bias=False)
        self.dec1 = nn.Sequential(GNResBlock(c2, 1), GNResBlock(c2, 2))

        self.up0 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.fuse0 = nn.Conv2d(c1 * 2, c1, 1, bias=False)
        self.dec0 = nn.Sequential(GNResBlock(c1, 1), GNResBlock(c1, 2), GNResBlock(c1, 1))

        self.head = nn.Sequential(
            nn.GroupNorm(8, c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c_out, 1),
        )

    def forward(self, x):
        H, W = x.shape[-2], x.shape[-1]
        pad_h = (4 - H % 4) % 4
        pad_w = (4 - W % 4) % 4
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        b = self.bot(self.down2(e2))

        d1 = self.dec1(self.fuse1(torch.cat([self.up1(b), e2], dim=1)))
        d0 = self.dec0(self.fuse0(torch.cat([self.up0(d1), e1], dim=1)))
        out = self.head(d0)
        if pad_h or pad_w:
            out = out[..., :H, :W]
        return out


def inverse_affinity_loss(logits, target, mask, focal_gamma=0.0, boundary_boost=2.0):
    """Distance- & boundary-weighted BCE loss (optionally focal when focal_gamma > 0).

    Uses calibrated BCE (focal_gamma=0.0 by default) so predicted probabilities stay sharp
    (>0.98 on clear interiors) and log-odds remain well-calibrated for Potts MAP decoding.
    - Distance-1 boundary pairs (target == 0) get boundary_boost weight for sharp outlines.
    - Distance-2..4 pairs get mild up-weighting (1.35x..2.05x) for disconnected-patch corners.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if focal_gamma > 0:
        pt = torch.exp(-bce)
        focal = (1.0 - pt).pow(focal_gamma)
    else:
        focal = 1.0

    dist = torch.as_tensor(OFFSET_DIST, device=logits.device, dtype=bce.dtype).view(1, -1, 1, 1)
    # dist 1 -> 1.0 (or boundary_boost on boundaries), dist 2 -> 1.35, dist 3 -> 1.70, dist 4 -> 2.05
    w = (1.0 + 0.35 * (dist - 1.0)).expand_as(bce)
    is_boundary_n8 = (dist == 1.0) & (target < 0.5)
    w = torch.where(is_boundary_n8, torch.full_like(w, float(boundary_boost)), w)

    m = mask.float()
    loss_num = (bce * focal * w * m).sum()
    loss_den = (w * m).sum().clamp(min=1.0)
    return loss_num / loss_den


@torch.no_grad()
def predict_affinities_tta(model, x, device="cuda", use_tta=True, amp=True):
    """x: (B, 112, H, W) float32 -> averaged probabilities (B, 40, H, W) numpy float32.
    When use_tta=True, averages across all 8 exact D4 symmetries (rotations + flips).
    """
    model.eval()
    dev = torch.device(device)
    use_amp = amp and dev.type == "cuda"
    x = x.to(dev)
    if not use_tta:
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            p = torch.sigmoid(model(x)).float()
        return p.cpu().numpy()

    acc = None
    for g in range(8):
        xg = apply_d4_spatial_torch(x, g)
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            pg = torch.sigmoid(model(xg)).float()
        p_back = apply_d4_affinities_torch(pg, d4_inverse(g))
        acc = p_back if acc is None else (acc + p_back)
    return (acc / 8.0).cpu().numpy()


# ---------------------------------------------------------------------------
# 3. ResidualRefinerV3 (Phase 2B Path B — Syndrome-Guided Neural Error Corrector)
# ---------------------------------------------------------------------------
def build_refiner_features(draft_ls, target_x, fwd_v, fwd_nl):
    """Build 342-channel syndrome-rich input tensor for ResidualRefinerV3.

    Args:
        draft_ls: (B, H, W) long/int8 draft discrete landscape
        target_x: (B, 112, H, W) float32 (target_val [56] + target_nan [56])
        fwd_v:    (B, 56, H, W) float32 ForwardNetV3 predicted values on draft_ls
        fwd_nl:   (B, 56, H, W) float32 ForwardNetV3 predicted NaN logits on draft_ls
    Returns:
        feats:    (B, 342, H, W) float32
    """
    L_t = torch.as_tensor(draft_ls, dtype=torch.long, device=target_x.device)
    oh = F.one_hot(L_t.clamp(0, 4), 5).permute(0, 3, 1, 2).float()  # (B, 5, H, W)

    tv, tn = target_x[:, :56], target_x[:, 56:]
    pv = fwd_v.to(target_x.device)
    pn = torch.sigmoid(fwd_nl.to(target_x.device))

    mask = 1.0 - tn
    res_v = (tv - pv) * mask
    res_n = tn - pn

    # 16-metric syndrome beacon (1 channel): lights up directly over label errors!
    idx16 = LABEL_METRIC_IDX
    beacon = (
        F.huber_loss(pv[:, idx16], tv[:, idx16], reduction="none", delta=0.1) * mask[:, idx16]
        + (tn[:, idx16] - pn[:, idx16]).abs()
    ).sum(dim=1, keepdim=True)

    return torch.cat([oh, tv, tn, pv * (1.0 - (pn > 0.5).float()), pn, res_v, res_n, beacon], dim=1)


class ResidualRefinerV3(nn.Module):
    """Syndrome-guided U-Net: predicts 5-class pixel logits directly in the draft's label frame."""

    def __init__(self, c_in=342, base_c=96, n_classes=5):
        super().__init__()
        self.c_in = c_in
        self.base_c = base_c
        self.n_classes = n_classes
        c1, c2, c3 = base_c, base_c * 2, base_c * 3

        self.stem = nn.Conv2d(c_in, c1, 3, padding=1)
        self.enc1 = nn.Sequential(GNResBlock(c1, 1), GNResBlock(c1, 2))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(GNResBlock(c2, 1), GNResBlock(c2, 2))
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bot = nn.Sequential(GNResBlock(c3, 1), GNResBlock(c3, 2), GNResBlock(c3, 4))

        self.up1 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.fuse1 = nn.Conv2d(c2 * 2, c2, 1, bias=False)
        self.dec1 = nn.Sequential(GNResBlock(c2, 1), GNResBlock(c2, 2))

        self.up0 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.fuse0 = nn.Conv2d(c1 * 2, c1, 1, bias=False)
        self.dec0 = nn.Sequential(GNResBlock(c1, 1), GNResBlock(c1, 2))

        self.head = nn.Sequential(
            nn.GroupNorm(8, c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, n_classes, 1),
        )
        # Learnable skip prior from the draft one-hot so initial output starts near the draft!
        self.draft_skip = nn.Parameter(torch.tensor(3.0))

    def forward(self, feats):
        H, W = feats.shape[-2], feats.shape[-1]
        pad_h = (4 - H % 4) % 4
        pad_w = (4 - W % 4) % 4
        if pad_h or pad_w:
            feats = F.pad(feats, (0, pad_w, 0, pad_h), mode="replicate")

        draft_oh = feats[:, :self.n_classes]
        e1 = self.enc1(self.stem(feats))
        e2 = self.enc2(self.down1(e1))
        b = self.bot(self.down2(e2))
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(b), e2], dim=1)))
        d0 = self.dec0(self.fuse0(torch.cat([self.up0(d1), e1], dim=1)))
        logits = self.draft_skip * draft_oh + self.head(d0)
        if pad_h or pad_w:
            logits = logits[..., :H, :W]
        return logits


@torch.no_grad()
def refine_iterative_neural(draft_ls, target_x, fwd_model, refiner_model, steps=2, device="cuda", amp=True):
    """Run ResidualRefinerV3 iteratively (pure neural, zero exact formulas).
    Keeps each step only if ForwardNetV3's 16-metric global loss does not worsen!
    """
    refiner_model.eval()
    dev = torch.device(device)
    use_amp = amp and dev.type == "cuda"
    cur = draft_ls.astype(np.int8).copy()
    if not isinstance(target_x, torch.Tensor):
        tx = torch.from_numpy(np.asarray(target_x, dtype=np.float32)).unsqueeze(0)
    else:
        tx = target_x.detach().cpu().float()
        if tx.ndim == 3:
            tx = tx.unsqueeze(0)

    def fwd_loss16(ls_np):
        v, nl = fwd_model.predict_maps_batch(ls_np[None], device=device, amp=amp)
        tv, tn = tx[:, :56], tx[:, 56:]
        idx = LABEL_METRIC_IDX
        mask = (tn[:, idx] < 0.5).float()
        l = (F.huber_loss(v[:, idx], tv[:, idx], reduction="none", delta=0.1) * mask).sum() + \
            F.binary_cross_entropy_with_logits(nl[:, idx], tn[:, idx], reduction="sum")
        return float(l.item()), v, nl

    best_loss, v, nl = fwd_loss16(cur)
    for _ in range(steps):
        feats = build_refiner_features(cur[None], tx, v, nl).to(dev)
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            logits = refiner_model(feats).float()
        cand = logits[0].argmax(dim=0).cpu().numpy().astype(np.int8)
        if np.array_equal(cand, cur):
            break
        cand_loss, cv, cnl = fwd_loss16(cand)
        if cand_loss < best_loss - 1e-4:
            cur, best_loss, v, nl = cand, cand_loss, cv, cnl
        else:
            break
    return cur
