"""Phase 3 (Issue #6): Conditional Discrete Masked Generator (MaskGIT) for Controllable
Landscape Generation from Full, Sparse, Global, or Spatially-Varying Target Metrics.

Single unified model supporting:
  - Full 56 dense metric maps (collapsing onto exact reconstructions)
  - Sparse subsets of 3-20 chosen ecological metrics (e.g. contag, ed, pd, shdi, ai)
  - Global scalar target metrics (broadcast spatially with mode_flag = 1)
  - Hand-drawn spatial gradients (e.g. fragmented on the left -> connected on the right)

Architecture:
  Size-agnostic GroupNorm Residual U-Net with dilated bottleneck taking:
    [6 one-hot tokens (0..4 + MASK=5), 56 metric values, 56 NaN flags,
     56 metric observation masks, 1 global-mode flag] = 175 channels
  -> 5-class per-pixel logits.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_v3 import GNResBlock
from .symmetry import apply_d4_spatial_torch

MASK_TOKEN = 5
N_CLASSES = 5


class MaskGITNetV3(nn.Module):
    """Conditional Masked Discrete Generator (MaskGIT) over 5-class landscapes."""

    def __init__(self, n_metrics=56, base_c=96, n_classes=N_CLASSES):
        super().__init__()
        self.n_metrics = n_metrics
        self.base_c = base_c
        self.n_classes = n_classes
        c_in = (n_classes + 1) + 3 * n_metrics + 1  # 6 + 168 + 1 = 175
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
        self.dec0 = nn.Sequential(GNResBlock(c1, 1), GNResBlock(c1, 2))
        self.head = nn.Sequential(
            nn.GroupNorm(8, c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, n_classes, 1),
        )

    def forward(self, tokens, metric_val, metric_nan, obs_mask, mode_flag):
        """
        Args:
            tokens:     (B, H, W) long in {0..4, 5=MASK}
            metric_val: (B, 56, H, W) float32 normalized values (0 where unobserved/NaN)
            metric_nan: (B, 56, H, W) float32 NaN mask (0 where unobserved)
            obs_mask:   (B, 56, H, W) float32 binary mask (1 where metric is conditioned on)
            mode_flag:  (B, 1, H, W) float32 (0 = dense 5x5 metrics, 1 = global/gradient targets)
        Returns:
            logits:     (B, 5, H, W) float32
        """
        oh = F.one_hot(tokens.clamp(0, self.n_classes), self.n_classes + 1).permute(0, 3, 1, 2).float()
        x = torch.cat([oh, metric_val * obs_mask, metric_nan * obs_mask, obs_mask, mode_flag], dim=1)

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
        logits = self.head(d0)
        if pad_h or pad_w:
            logits = logits[..., :H, :W]
        return logits


def build_training_conditioning(x_112, rng=None, eco_preset_indices=None, single_metric_pool=None, uncond_prob=0.10):
    """Apply random metric-channel & spatial-aggregation dropout for Regime C training (k=1..56).

    Per sample in batch (B, 112, H, W):
      - 10%: unconditional (obs=0) to enable Classifier-Free Guidance (CFG) at sampling time
      - 20%: single metric dense map (k = 1) — reverses 1 metric map -> landscape!
      - 18%: full 56 dense metrics (exact/near-exact inversion mode)
      - 22%: sparse subset of 2..20 dense metrics
      - 18%: global spatial-mean targets on 1..15 metrics (mode_flag=1, includes single scalar!)
      - 12%: left-right / top-bottom regional mean gradient on 1..10 metrics (mode_flag=1)
    """
    B, _, H, W = x_112.shape
    val = x_112[:, :56].clone()
    nan = x_112[:, 56:].clone()
    obs = torch.zeros((B, 56, H, W), dtype=x_112.dtype, device=x_112.device)
    mode = torch.zeros((B, 1, H, W), dtype=x_112.dtype, device=x_112.device)

    for i in range(B):
        u = float(np.random.random()) if rng is None else float(rng.random())
        if u < uncond_prob:
            # Unconditional (obs = 0, mode = 0) for Classifier-Free Guidance
            continue
        u = (u - uncond_prob) / max(1e-6, 1.0 - uncond_prob)
        if u < 0.22:
            # Single metric dense map (k = 1)
            if single_metric_pool and (np.random.random() < 0.55):
                col = int(single_metric_pool[int(np.random.randint(len(single_metric_pool)))])
            else:
                col = int(np.random.randint(56))
            obs[i, col] = 1.0
        elif u < 0.40:
            # Full 56 dense metrics
            obs[i] = 1.0
        elif u < 0.65:
            # Sparse dense subset (2..20 channels)
            if eco_preset_indices and (np.random.random() < 0.4):
                cols = eco_preset_indices[int(np.random.randint(len(eco_preset_indices)))]
            else:
                k = int(np.random.randint(2, 21))
                cols = np.random.choice(56, size=k, replace=False)
            obs[i, cols] = 1.0
        elif u < 0.85:
            # Global scalar target metrics (k=1..15, with 35% chance of k=1 single scalar!)
            if np.random.random() < 0.35:
                col = int(single_metric_pool[int(np.random.randint(len(single_metric_pool)))]) if single_metric_pool else int(np.random.randint(56))
                cols = np.array([col])
            else:
                k = int(np.random.randint(2, 16))
                cols = np.random.choice(56, size=k, replace=False)
            valid = (1.0 - nan[i, cols]).clamp(min=0.0)
            denom = valid.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
            mean_v = (val[i, cols] * valid).sum(dim=(1, 2), keepdim=True) / denom
            val[i, cols] = mean_v.expand(-1, H, W)
            nan[i, cols] = (valid.sum(dim=(1, 2), keepdim=True) < 1.0).float().expand(-1, H, W)
            obs[i, cols] = 1.0
            mode[i] = 1.0
        else:
            # Smooth 1D spatial gradient between left/right or top/bottom half averages (k=1..10)
            k = 1 if (np.random.random() < 0.35) else int(np.random.randint(2, 11))
            if k == 1 and single_metric_pool:
                cols = np.array([int(single_metric_pool[int(np.random.randint(len(single_metric_pool)))])])
            else:
                cols = np.random.choice(56, size=k, replace=False)
            valid = (1.0 - nan[i, cols]).clamp(min=0.0)
            horiz = (np.random.random() < 0.5)
            if horiz:
                mid = W // 2
                v1 = (val[i, cols, :, :mid] * valid[:, :, :mid]).sum(dim=(1, 2), keepdim=True) / valid[:, :, :mid].sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                v2 = (val[i, cols, :, mid:] * valid[:, :, mid:]).sum(dim=(1, 2), keepdim=True) / valid[:, :, mid:].sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                alpha = torch.linspace(0.0, 1.0, W, device=x_112.device, dtype=x_112.dtype).view(1, 1, W)
            else:
                mid = H // 2
                v1 = (val[i, cols, :mid, :] * valid[:, :mid, :]).sum(dim=(1, 2), keepdim=True) / valid[:, :mid, :].sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                v2 = (val[i, cols, mid:, :] * valid[:, mid:, :]).sum(dim=(1, 2), keepdim=True) / valid[:, mid:, :].sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                alpha = torch.linspace(0.0, 1.0, H, device=x_112.device, dtype=x_112.dtype).view(1, H, 1)
            val[i, cols] = (1.0 - alpha) * v1 + alpha * v2
            nan[i, cols] = 0.0
            obs[i, cols] = 1.0
            mode[i] = 1.0

    return val, nan, obs, mode


def maskgit_cosine_mask(L_true):
    """Apply MaskGIT cosine schedule masking to a batch of (B, H, W) long landscapes.

    Returns:
        tokens_masked: (B, H, W) long with masked pixels set to MASK_TOKEN (5)
        is_masked:     (B, H, W) bool
    """
    B, H, W = L_true.shape
    N = H * W
    u = torch.rand(B, device=L_true.device)
    # Cosine schedule: ratio of masked tokens in (0, 1]
    mask_ratio = torch.cos(u * (math.pi / 2.0)).clamp(min=1.0 / N, max=1.0)
    rand_scores = torch.rand((B, N), device=L_true.device)
    k_mask = (mask_ratio * N).ceil().long().clamp(1, N)

    tokens = L_true.reshape(B, N).clone()
    is_masked = torch.zeros((B, N), dtype=torch.bool, device=L_true.device)
    for i in range(B):
        idx = torch.topk(rand_scores[i], int(k_mask[i].item()), largest=True).indices
        tokens[i, idx] = MASK_TOKEN
        is_masked[i, idx] = True
    return tokens.view(B, H, W), is_masked.view(B, H, W)


def random_s5_permute_torch(L_batch):
    """Apply a random class permutation in S5 independently per sample in (B, H, W) long."""
    B = L_batch.shape[0]
    out = L_batch.clone()
    for i in range(B):
        perm = torch.randperm(N_CLASSES, device=L_batch.device)
        out[i] = perm[L_batch[i].clamp(0, N_CLASSES - 1)]
    return out


@torch.no_grad()
def sample_maskgit(
    model,
    metric_val,
    metric_nan,
    obs_mask,
    mode_flag,
    steps=18,
    temperature=1.0,
    choice_temp=4.5,
    cfg_scale=1.0,
    device="cuda",
    amp=True,
):
    """Iterative MaskGIT cosine-schedule decoding from all-MASK to discrete 5-class landscapes.

    Args:
        metric_val, metric_nan, obs_mask: (B, 56, H, W) float32 tensors
        mode_flag: (B, 1, H, W) float32 tensor
        steps: number of iterative unmasking steps
        temperature: sampling temperature for class categorical draw (0 = argmax)
        choice_temp: Gumbel noise scale for unmasking order (higher = more diverse samples)
        cfg_scale: Classifier-Free Guidance scale (1.0 = no CFG, 1.5..3.0 = sharper conditioning)
    Returns:
        landscapes: (B, H, W) numpy int8 in 0..4
    """
    model.eval()
    dev = torch.device(device)
    use_amp = amp and dev.type == "cuda"

    mv = metric_val.to(dev)
    mn = metric_nan.to(dev)
    om = obs_mask.to(dev)
    mf = mode_flag.to(dev)
    B, _, H, W = mv.shape
    N = H * W

    use_cfg = (cfg_scale is not None) and (abs(float(cfg_scale) - 1.0) > 1e-4)
    if use_cfg:
        z_mv = torch.zeros_like(mv)
        z_mn = torch.zeros_like(mn)
        z_om = torch.zeros_like(om)
        z_mf = torch.zeros_like(mf)

    tokens = torch.full((B, H, W), MASK_TOKEN, dtype=torch.long, device=dev)
    for t in range(1, steps + 1):
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            if use_cfg:
                logits_c = model(tokens, mv, mn, om, mf).float()
                logits_u = model(tokens, z_mv, z_mn, z_om, z_mf).float()
                logits = logits_u + float(cfg_scale) * (logits_c - logits_u)
            else:
                logits = model(tokens, mv, mn, om, mf).float()  # (B, 5, H, W)
        probs = F.softmax(logits / max(temperature, 1e-4), dim=1) if temperature > 0 else F.softmax(logits, dim=1)

        if temperature > 0 and t < steps:
            flat_p = probs.permute(0, 2, 3, 1).reshape(-1, N_CLASSES)
            sampled = torch.multinomial(flat_p, 1).view(B, H, W)
        else:
            sampled = logits.argmax(dim=1)

        # Confidence of chosen token
        conf = probs.gather(1, sampled.unsqueeze(1)).squeeze(1)  # (B, H, W)
        is_masked = (tokens == MASK_TOKEN)
        # Already-unmasked positions get infinite confidence so they stay locked
        conf = torch.where(is_masked, conf, torch.full_like(conf, 1e9))

        ratio_left = math.cos(0.5 * math.pi * (t / steps))
        n_keep_masked = int(round(N * ratio_left)) if t < steps else 0

        if n_keep_masked == 0:
            tokens = torch.where(is_masked, sampled, tokens)
            break

        # Add annealed Gumbel noise to confidence for diverse trajectories
        noise_scale = choice_temp * (1.0 - t / steps)
        if noise_scale > 0:
            u = torch.rand_like(conf).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            score = torch.log(conf.clamp(min=1e-6)) + noise_scale * gumbel
        else:
            score = torch.log(conf.clamp(min=1e-6))
        score = torch.where(is_masked, score, torch.full_like(score, 1e9))

        # Keep lowest n_keep_masked scores masked; unmask everything else
        flat_score = score.reshape(B, N)
        flat_tok = tokens.reshape(B, N)
        flat_samp = sampled.reshape(B, N)
        for i in range(B):
            thresh = torch.kthvalue(flat_score[i], n_keep_masked).values
            unmask = (flat_tok[i] == MASK_TOKEN) & (flat_score[i] > thresh)
            flat_tok[i, unmask] = flat_samp[i, unmask]
        tokens = flat_tok.view(B, H, W)

    return tokens.cpu().numpy().astype(np.int8)
