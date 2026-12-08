"""Exact S5 x D4 symmetry utilities for landscapes, 5x5 windows, and 40-offset affinities.

Verified in Step 0: all 56 lsm_l_* metrics are bit-exact invariant (max diff < 6e-14)
under both class permutations (S5, 120x) and 5x5 rotations/reflections (D4, 8x).
"""
import os
import sys
import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from lsm_metrics import METRICS

# Exact 40 half-plane offsets within one 5x5 window (|di|, |dj| <= 4)
OFFSETS = [(0, dj) for dj in range(1, 5)] + [
    (di, dj) for di in range(1, 5) for dj in range(-4, 5)
]
OFFSET_TO_IDX = {o: i for i, o in enumerate(OFFSETS)}
OFFSET_DIST = np.array([max(abs(di), abs(dj)) for di, dj in OFFSETS], dtype=np.int32)
N8_IDX = [OFFSET_TO_IDX[o] for o in [(0, 1), (1, -1), (1, 0), (1, 1)]]

# Step 0 Discovery: exactly these 16 metrics respond to disconnected-patch label flips;
# the other 40 metrics depend exclusively on patch outlines / shapes.
LABEL_METRICS = [
    "ai", "condent", "contag", "ent", "iji", "joinent",
    "msidi", "msiei", "mutinf", "pr", "prd", "relmutinf",
    "shdi", "shei", "sidi", "siei",
]
LABEL_METRIC_IDX = [METRICS.index(m) for m in LABEL_METRICS]
SHAPE_METRIC_IDX = [i for i, m in enumerate(METRICS) if m not in LABEL_METRICS]

# Precomputed D4 permutations of a flattened 5x5 window (8 symmetries: 4 rots x 2 flips)
def _build_d4_window_perms():
    grid = np.arange(25).reshape(5, 5)
    perms = []
    for rot in range(4):
        g = np.rot90(grid, rot)
        perms.append(g.ravel().copy())
        perms.append(np.fliplr(g).ravel().copy())
    return perms


D4_WIN_PERMS = _build_d4_window_perms()


# ---------------------------------------------------------------------------
# S5 x D4 canonicalization of 5x5 windows
# ---------------------------------------------------------------------------
def canonical_s5_flat(flat):
    """flat: (M, 25) int8 with -1 outside -> S5-canonical (M, 25) int8."""
    flat = np.asarray(flat, dtype=np.int8)
    out = np.full_like(flat, -1)
    nxt = np.zeros(len(flat), np.int8)
    mapping = np.full((len(flat), 5), -1, np.int8)
    rows = np.arange(len(flat))
    for k in range(25):
        v = flat[:, k]
        valid = v >= 0
        vv = np.where(valid, v, 0)
        m = mapping[rows, vv]
        new = valid & (m < 0)
        mapping[rows[new], vv[new]] = nxt[new]
        nxt[new] += 1
        out[:, k] = np.where(valid, mapping[rows, vv], -1)
    return out


def canonical_s5_d4_flat(views, chunk_windows=100_000):
    """views: (M, 25) int8 with -1 outside -> lexicographically minimal S5 x D4 canonical (M, 25) int8."""
    views = np.asarray(views, dtype=np.int8)
    M = len(views)
    best_all = np.empty((M, 25), dtype=np.int8)
    for s in range(0, M, chunk_windows):
        sub = views[s:s + chunk_windows]
        # Shift by +10 so -1 -> 9 and 0..4 -> 10..14 (no NUL bytes for S25 C memcmp)
        best = canonical_s5_flat(sub[:, D4_WIN_PERMS[0]])
        best_v = np.ascontiguousarray((best + 10).astype(np.uint8)).view("S25").ravel()
        for perm in D4_WIN_PERMS[1:]:
            cand = canonical_s5_flat(sub[:, perm])
            cand_v = np.ascontiguousarray((cand + 10).astype(np.uint8)).view("S25").ravel()
            better = cand_v < best_v
            if better.any():
                best[better] = cand[better]
                best_v = np.where(better, cand_v, best_v)
        best_all[s:s + chunk_windows] = best
    return best_all


def extract_windows(L):
    """L: (N, H, W) int8 -> sliding 5x5 windows (N*H*W, 25) int8 with -1 padding outside."""
    L = np.asarray(L, dtype=np.int8)
    if L.ndim == 2:
        L = L[None]
    N, H, W = L.shape
    pad = np.full((N, H + 4, W + 4), -1, dtype=np.int8)
    pad[:, 2:2 + H, 2:2 + W] = L
    return np.lib.stride_tricks.sliding_window_view(pad, (5, 5), axis=(1, 2)).reshape(-1, 25)


def canonical_windows_s5_d4(L, chunk_windows=100_000):
    """L: (N, H, W) or (H, W) int8 -> S5 x D4 canonical windows (N*H*W, 25) int8."""
    return canonical_s5_d4_flat(extract_windows(L), chunk_windows=chunk_windows)


# ---------------------------------------------------------------------------
# Exact D4 group transforms for 2D grids, metric maps, and 40-offset affinities
#
# Symmetry index g in 0..7:
#   rot = g // 2  (0, 1, 2, 3 counter-clockwise 90-degree rotations, np.rot90)
#   flip = g % 2  (0 = no flip, 1 = np.fliplr AFTER rotation)
# ---------------------------------------------------------------------------
def _rot90_vec(di, dj, rot):
    """How a displacement vector (di, dj) transforms under np.rot90(..., rot) on axes (-2, -1)."""
    # For np.rot90(A, 1): A'[r', c'] = A[c', W - 1 - r'], so (r, c) -> (W - 1 - c, r).
    # Thus delta (dr, dc) -> (-dc, dr) per CCW 90-deg rotation.
    for _ in range(rot % 4):
        di, dj = -dj, di
    return di, dj


def _d4_vec(di, dj, g):
    rot, flip = g // 2, g % 2
    di, dj = _rot90_vec(di, dj, rot)
    if flip:
        dj = -dj
    return di, dj


def d4_inverse(g):
    """Return g_inv in 0..7 such that apply_d4(apply_d4(x, g), g_inv) == x."""
    rot, flip = g // 2, g % 2
    if flip == 0:
        return (((-rot) % 4) * 2)
    # Reflections are self-inverse: (flip o rot)^2 = id
    return g


def apply_d4_spatial_np(arr, g):
    """Apply symmetry g in 0..7 to the last two spatial axes (..., H, W) of a NumPy array."""
    rot, flip = g // 2, g % 2
    out = np.rot90(arr, rot, axes=(-2, -1)) if rot else arr
    if flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def _build_d4_offset_table():
    """For each g in 0..7 and destination channel k_dst in 0..39:
    Determine which source channel k_src maps to k_dst, and whether its spatial
    grid must be shifted by (shift_r, shift_c) after spatial D4 transform.

    Derivation:
      Let A_src[k, r, c] = (L[r, c] == L[r + di, c + dj]).
      Let L' = g(L). For a pixel p' = g(p), the displacement (di, dj) becomes
      (di', dj') = d4_vec(di, dj, g), so L'[p'] == L'[p' + (di', dj')].
      - Case 1: (di', dj') is in OFFSETS as k_dst.
        Then A_dst[k_dst, p'] = A_src[k_src, p] = apply_d4(A_src[k_src], g)[p'].
        Shift = (0, 0).
      - Case 2: (-di', -dj') is in OFFSETS as k_dst (let (a, b) = (-di', -dj')).
        Then the pair {p', p' - (a, b)} is stored in A_dst[k_dst] at q' = p' - (a, b):
        A_dst[k_dst, q'] = (L'[q'] == L'[q' + (a, b)]) = (L'[p' - (a, b)] == L'[p'])
                         = apply_d4(A_src[k_src], g)[q' + (a, b)].
        So we read from spatially transformed source at (r' + a, c' + b)!
    """
    table = []
    for g in range(8):
        entries = [None] * len(OFFSETS)
        for k_src, (di, dj) in enumerate(OFFSETS):
            di2, dj2 = _d4_vec(di, dj, g)
            if (di2, dj2) in OFFSET_TO_IDX:
                k_dst = OFFSET_TO_IDX[(di2, dj2)]
                entries[k_dst] = (k_src, 0, 0)
            else:
                a, b = -di2, -dj2
                k_dst = OFFSET_TO_IDX[(a, b)]
                entries[k_dst] = (k_src, a, b)
        assert all(e is not None for e in entries)
        table.append(entries)
    return table


D4_OFFSET_TABLE = _build_d4_offset_table()


def apply_d4_affinities_np(aff, g):
    """Transform (..., 40, H, W) affinity map/probabilities/masks under symmetry g in 0..7.

    Guaranteed exact: apply_d4_affinities_np(affinity_targets(L), g) == affinity_targets(apply_d4_spatial_np(L, g))
    on all valid mask entries (and out-of-bounds entries are zeroed).
    """
    sp = apply_d4_spatial_np(aff, g)
    H, W = sp.shape[-2], sp.shape[-1]
    out = np.zeros_like(sp)
    for k_dst, (k_src, sr, sc) in enumerate(D4_OFFSET_TABLE[g]):
        if sr == 0 and sc == 0:
            out[..., k_dst, :, :] = sp[..., k_src, :, :]
        else:
            # dst[..., r, c] = src[..., r + sr, c + sc]
            r_dst_end = H - sr  # sr >= 0 always since (a, b) in OFFSETS has a >= 0
            if sc >= 0:
                out[..., k_dst, :r_dst_end, :W - sc] = sp[..., k_src, sr:, sc:]
            else:
                out[..., k_dst, :r_dst_end, -sc:] = sp[..., k_src, sr:, :W + sc]
    return out


def apply_d4_spatial_torch(t, g):
    """Apply symmetry g in 0..7 to last two spatial dims (..., H, W) of a PyTorch tensor."""
    import torch
    rot, flip = g // 2, g % 2
    out = torch.rot90(t, rot, dims=(-2, -1)) if rot else t
    if flip:
        out = torch.flip(out, dims=(-1,))
    return out


def apply_d4_affinities_torch(aff, g):
    """Transform (..., 40, H, W) affinity tensor under symmetry g in 0..7 (PyTorch)."""
    import torch
    sp = apply_d4_spatial_torch(aff, g)
    H, W = sp.shape[-2], sp.shape[-1]
    out = torch.zeros_like(sp)
    for k_dst, (k_src, sr, sc) in enumerate(D4_OFFSET_TABLE[g]):
        if sr == 0 and sc == 0:
            out[..., k_dst, :, :] = sp[..., k_src, :, :]
        else:
            r_dst_end = H - sr
            if sc >= 0:
                out[..., k_dst, :r_dst_end, :W - sc] = sp[..., k_src, sr:, sc:]
            else:
                out[..., k_dst, :r_dst_end, -sc:] = sp[..., k_src, sr:, :W + sc]
    return out


def affinity_targets_np(ls):
    """ls: (H, W) ints -> target (40, H, W) float32, mask (40, H, W) bool."""
    H, W = ls.shape
    tgt = np.zeros((len(OFFSETS), H, W), dtype=np.float32)
    msk = np.zeros((len(OFFSETS), H, W), dtype=bool)
    for k, (di, dj) in enumerate(OFFSETS):
        r1, c0, c1 = H - di, max(0, -dj), W - max(0, dj)
        tgt[k, :r1, c0:c1] = (ls[:r1, c0:c1] == ls[di:, c0 + dj:c1 + dj])
        msk[k, :r1, c0:c1] = True
    return tgt, msk
