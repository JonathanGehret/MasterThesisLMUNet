"""Step 0 Diagnostic: Measure the exact signal-to-noise ceiling, float16 rounding,
metric sensitivity, S5 x D4 symmetry compression, and landscape difficulty scaling.

Runs locally with pure NumPy + SciPy (no PyTorch required) before committing GPU time.

Usage:
    python3 inverse_experiments/diag_step0.py [--out inverse_experiments/out/diag_step0.json]
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from enumerate_preimages import canonical
from lsm_metrics import METRICS, compute_metrics
from run_experiment import random_cluster
from window_table import canonical_windows

OFFSETS = [(0, dj) for dj in range(1, 5)] + [
    (di, dj) for di in range(1, 5) for dj in range(-4, 5)
]


# ---------------------------------------------------------------------------
# Pure-NumPy Normalizer (matches inverse_model.Normalizer exactly)
# ---------------------------------------------------------------------------
class NumpyNormalizer:
    def fit(self, m):
        # m: (N, 56, H, W) float64/float32 with NaN
        x = self._log(m.astype(np.float64))
        with np.errstate(all="ignore"):
            self.mu = np.nanmean(x, axis=(0, 2, 3))
            self.sd = np.nanstd(x, axis=(0, 2, 3)) + 1e-6
        self.mu = np.nan_to_num(self.mu, nan=0.0)
        self.sd = np.nan_to_num(self.sd, nan=1.0)
        return self

    @staticmethod
    def _log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def normalize_vec(self, v):
        """v: (..., 56) float64 -> (z, nan_mask) both (..., 56)."""
        x = self._log(v.astype(np.float64))
        nan = np.isnan(x)
        z = (x - self.mu) / self.sd
        z = np.where(nan, 0.0, z)
        return z, nan


def _compute_vec64(win):
    with np.errstate(all="ignore"):
        d = compute_metrics(win)
    v = np.array([d[k] for k in METRICS], dtype=np.float64)
    v[np.isinf(v)] = np.nan
    return v


def _quantize_f16(v64):
    return np.clip(v64, -6e4, 6e4).astype(np.float16).astype(np.float64)


def _metric_maps64(ls):
    H, W = ls.shape
    pad = np.full((H + 4, W + 4), -1, dtype=np.int8)
    pad[2:H + 2, 2:W + 2] = ls
    out = np.empty((len(METRICS), H, W), dtype=np.float64)
    cache = {}
    for i in range(H):
        for j in range(W):
            w = pad[i:i + 5, j:j + 5]
            key = w.tobytes()
            v = cache.get(key)
            if v is None:
                v = _compute_vec64(w)
                cache[key] = v
            out[:, i, j] = v
    return out


def _gen_landscape(args):
    seed, size, p_override = args
    rng = np.random.default_rng(seed)
    p = float(p_override) if p_override is not None else float(rng.uniform(0.1, 0.6))
    ai = rng.dirichlet(np.ones(5))
    ls = canonical(random_cluster(size, p, ai, rng))
    return ls, p


def _gen_and_metrics(args):
    ls, p = _gen_landscape(args)
    m = _metric_maps64(ls)
    return ls, p, m


def patch_ids_8(ls):
    out = np.zeros(ls.shape, dtype=np.int32)
    n = 0
    for v in range(5):
        lab, k = ndimage.label(ls == v, np.ones((3, 3), dtype=int))
        if k:
            out[lab > 0] = lab[lab > 0] + n
            n += k
    return out  # 1..n


def _huber_np(diff, delta=0.1):
    a = np.abs(diff)
    return np.where(a < delta, 0.5 * a * a / delta, a - 0.5 * delta)


# ---------------------------------------------------------------------------
# Check 0: Verify exact S5 x D4 invariance of all 56 metrics
# ---------------------------------------------------------------------------
def check_symmetry_invariance(sample_ls):
    rng = np.random.default_rng(123)
    max_err = 0.0
    nan_mismatches = 0
    tested = 0
    for ls in sample_ls[:5]:
        H, W = ls.shape
        pad = np.full((H + 4, W + 4), -1, dtype=np.int8)
        pad[2:H + 2, 2:W + 2] = ls
        # Include both interior and border windows
        coords = [(0, 0), (0, 2), (2, 0), (H - 1, W - 1)] + [
            (int(rng.integers(H)), int(rng.integers(W))) for _ in range(36)
        ]
        for i, j in coords:
            w = pad[i:i + 5, j:j + 5]
            base = _compute_vec64(w)
            perm = rng.permutation(5).astype(np.int8)
            for rot in range(4):
                for flip in (False, True):
                    wt = np.rot90(w, rot)
                    if flip:
                        wt = np.fliplr(wt)
                    wt = np.where(wt >= 0, perm[np.maximum(wt, 0)], -1).astype(np.int8)
                    v = _compute_vec64(wt)
                    if not np.array_equal(np.isnan(base), np.isnan(v)):
                        nan_mismatches += 1
                    valid = ~np.isnan(base) & ~np.isnan(v)
                    if valid.any():
                        err = float(np.max(np.abs(base[valid] - v[valid])))
                        if err > max_err:
                            max_err = err
                    tested += 1
    return dict(
        transforms_tested=tested,
        max_abs_diff=max_err,
        nan_mismatches=nan_mismatches,
        exact_s5_d4_invariant=(nan_mismatches == 0 and max_err < 1e-10),
    )


# ---------------------------------------------------------------------------
# Check 1, 2, 3: Shape-preserving label flips on weakly-touching patch pairs
# ---------------------------------------------------------------------------
def analyze_patch_flips(landscapes_with_p, norm, max_flips_per_stratum=150):
    rng = np.random.default_rng(7)
    strata = {
        "ultra_weak_1_3": [],
        "weak_4_10": [],
        "medium_11_30": [],
        "strong_31_plus": [],
    }
    metric_changed_counts = np.zeros(len(METRICS), dtype=np.int64)
    metric_z_changes = [[] for _ in range(len(METRICS))]
    f16_collisions = 0
    f64_exact_zero = 0
    total_flips = 0
    win_cache = {}

    def get_vec(pad, i, j):
        w = pad[i:i + 5, j:j + 5]
        key = w.tobytes()
        v = win_cache.get(key)
        if v is None:
            v = _compute_vec64(w)
            win_cache[key] = v
        return v

    # Landscape structural difficulty stats by p
    difficulty_rows = []

    for ls, p_val in landscapes_with_p:
        H, W = ls.shape
        pid = patch_ids_8(ls)
        n_patches = int(pid.max())
        patch_cls = {}
        patch_cells = defaultdict(list)
        for r in range(H):
            for c in range(W):
                q = int(pid[r, c])
                patch_cells[q].append((r, c))
                patch_cls[q] = int(ls[r, c])

        # 8-adjacent patch graph (cannot share class without changing patch shapes!)
        adj8 = defaultdict(set)
        # Window-sharing disconnected patch pair counts (offsets with max(|di|,|dj|) in 2..4)
        pair_counts = defaultdict(int)
        for di, dj in OFFSETS:
            dist = max(abs(di), abs(dj))
            r1, c0, c1 = H - di, max(0, -dj), W - max(0, dj)
            a = pid[:r1, c0:c1].ravel()
            b = pid[di:, c0 + dj:c1 + dj].ravel()
            diff_m = a != b
            a, b = a[diff_m], b[diff_m]
            lo = np.minimum(a, b)
            hi = np.maximum(a, b)
            if dist == 1:
                for x, y in zip(lo.tolist(), hi.tolist()):
                    adj8[x].add(y)
                    adj8[y].add(x)
            else:
                for x, y in zip(lo.tolist(), hi.tolist()):
                    pair_counts[(x, y)] += 1

        # Remove pairs that are ALSO 8-adjacent (we only care about disconnected patch pairs)
        disconn_pairs = [
            (a, b, cnt)
            for (a, b), cnt in pair_counts.items()
            if b not in adj8[a]
        ]

        cnt_uw = sum(1 for _, _, c in disconn_pairs if 1 <= c <= 3)
        cnt_w = sum(1 for _, _, c in disconn_pairs if 4 <= c <= 10)
        difficulty_rows.append(dict(
            size=H, p=round(p_val, 3), n_patches=n_patches,
            disconn_window_pairs=len(disconn_pairs),
            ultra_weak_1_3_pairs=cnt_uw,
            weak_4_10_pairs=cnt_w,
        ))

        pad = np.full((H + 4, W + 4), -1, dtype=np.int8)
        pad[2:H + 2, 2:W + 2] = ls

        rng.shuffle(disconn_pairs)
        for a, b, cnt in disconn_pairs:
            if cnt <= 3:
                sname = "ultra_weak_1_3"
            elif cnt <= 10:
                sname = "weak_4_10"
            elif cnt <= 30:
                sname = "medium_11_30"
            else:
                sname = "strong_31_plus"
            if len(strata[sname]) >= max_flips_per_stratum:
                continue

            # Pick smaller patch to flip so we test realistic localized mistakes
            src, other = (a, b) if len(patch_cells[a]) <= len(patch_cells[b]) else (b, a)
            if len(patch_cells[src]) > 40:
                continue  # keep flips reasonably localized and fast

            c_src = patch_cls[src]
            c_other = patch_cls[other]
            forbidden = {patch_cls[u] for u in adj8[src]}

            if c_src != c_other:
                # Try false-merge: give src the label of other (if not 8-adjacent to c_other)
                if c_other in forbidden:
                    continue
                new_cls = c_other
                flip_kind = "false_merge"
            else:
                # Try false-split: give src another label not equal to c_src or 8-neighbors
                options = [c for c in range(5) if c != c_src and c not in forbidden]
                if not options:
                    continue
                new_cls = int(rng.choice(options))
                flip_kind = "false_split"

            # All windows touching src
            src_cells = patch_cells[src]
            other_set = set(patch_cells[other])
            affected_wins = {
                (i, j)
                for r, c in src_cells
                for i in range(max(0, r - 2), min(H, r + 3))
                for j in range(max(0, c - 2), min(W, c + 3))
            }
            # Subset of windows containing BOTH src and other
            shared_wins = {
                (i, j)
                for (i, j) in affected_wins
                if any((rr, cc) in other_set
                       for rr in range(max(0, i - 2), min(H, i + 3))
                       for cc in range(max(0, j - 2), min(W, j + 3)))
            }

            before_vecs = {ij: get_vec(pad, ij[0], ij[1]) for ij in affected_wins}
            for r, c in src_cells:
                pad[r + 2, c + 2] = new_cls
            after_vecs = {ij: get_vec(pad, ij[0], ij[1]) for ij in affected_wins}
            for r, c in src_cells:
                pad[r + 2, c + 2] = c_src

            # Compute exact float64 & float16 differences across affected and shared windows
            max_z_all = 0.0
            max_z_shared = 0.0
            huber_sum_all = 0.0
            huber_sum_shared = 0.0
            n_changed_wins_f64 = 0
            n_changed_wins_f16_ok = 0  # fails evaluate._ok (rtol=1e-3, atol=1e-3 on float16)
            nan_flips_all = 0
            nan_flips_shared = 0
            per_metric_max_z = np.zeros(len(METRICS), dtype=np.float64)

            for ij in affected_wins:
                v0, v1 = before_vecs[ij], after_vecs[ij]
                z0, n0 = norm.normalize_vec(v0)
                z1, n1 = norm.normalize_vec(v1)
                nan_diff = n0 != n1
                both_valid = (~n0) & (~n1)
                dz = np.where(both_valid, np.abs(z0 - z1), 0.0)
                per_metric_max_z = np.maximum(per_metric_max_z, dz)
                raw_diff = np.where(both_valid, np.abs(v0 - v1), 0.0)
                changed64 = bool(nan_diff.any() or (raw_diff > 1e-9).any())
                if changed64:
                    n_changed_wins_f64 += 1

                # Check float16 _ok collision (exact formula from repair.py / evaluate.py)
                q0, q1 = _quantize_f16(v0), _quantize_f16(v1)
                ok16 = bool((np.isclose(q0, q1, rtol=1e-3, atol=1e-3) | (np.isnan(q0) & np.isnan(q1))).all())
                if not ok16:
                    n_changed_wins_f16_ok += 1

                # Match forward2 / nn_polish loss scale: sum of huber(delta=0.1) over valid + nan flips
                # Note: in nn_polish, BCE on a flipped NaN with confident logit contributes ~1-5;
                # we track value Huber and NaN flips separately so both are transparent!
                hub = float(_huber_np(dz, delta=0.1).sum())
                nf = int(nan_diff.sum())
                mz = float(dz.max()) if dz.size else 0.0

                huber_sum_all += hub
                nan_flips_all += nf
                if mz > max_z_all:
                    max_z_all = mz
                if ij in shared_wins:
                    huber_sum_shared += hub
                    nan_flips_shared += nf
                    if mz > max_z_shared:
                        max_z_shared = mz

            total_flips += 1
            if n_changed_wins_f64 == 0:
                f64_exact_zero += 1
            elif n_changed_wins_f16_ok == 0:
                f16_collisions += 1

            for k in range(len(METRICS)):
                if per_metric_max_z[k] > 1e-6:
                    metric_changed_counts[k] += 1
                    metric_z_changes[k].append(float(per_metric_max_z[k]))

            strata[sname].append(dict(
                flip_kind=flip_kind,
                pair_count=cnt,
                src_area=len(src_cells),
                n_affected_wins=len(affected_wins),
                n_shared_wins=len(shared_wins),
                n_changed_wins_f64=n_changed_wins_f64,
                n_changed_wins_f16_ok=n_changed_wins_f16_ok,
                max_z_all=max_z_all,
                max_z_shared=max_z_shared,
                huber_sum_all=huber_sum_all,
                huber_sum_shared=huber_sum_shared,
                huber_per_affected_win=huber_sum_all / max(1, len(affected_wins)),
                huber_per_shared_win=huber_sum_shared / max(1, len(shared_wins)),
                nan_flips_all=nan_flips_all,
                nan_flips_shared=nan_flips_shared,
            ))

    def summarize_stratum(rows):
        if not rows:
            return {"n": 0}
        arr = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
        pcts = lambda a: {
            "min": round(float(np.min(a)), 5),
            "p10": round(float(np.percentile(a, 10)), 5),
            "p25": round(float(np.percentile(a, 25)), 5),
            "median": round(float(np.median(a)), 5),
            "p90": round(float(np.percentile(a, 90)), 5),
            "max": round(float(np.max(a)), 5),
        }
        return dict(
            n=len(rows),
            frac_exact_zero_f64=round(float((arr("n_changed_wins_f64") == 0).mean()), 4),
            frac_erased_by_f16_tol=round(float(((arr("n_changed_wins_f64") > 0) & (arr("n_changed_wins_f16_ok") == 0)).mean()), 4),
            frac_has_nan_flip_all=round(float((arr("nan_flips_all") > 0).mean()), 4),
            frac_has_nan_flip_shared=round(float((arr("nan_flips_shared") > 0).mean()), 4),
            max_z_all=pcts(arr("max_z_all")),
            max_z_shared=pcts(arr("max_z_shared")),
            huber_sum_all=pcts(arr("huber_sum_all")),
            huber_sum_shared=pcts(arr("huber_sum_shared")),
            huber_per_affected_win=pcts(arr("huber_per_affected_win")),
            huber_per_shared_win=pcts(arr("huber_per_shared_win")),
            # Compare against Forward v2 documented error floors:
            # Forward v2 per-window Huber loss on true landscapes ~ 0.00815 * 56 = 0.456 (sum over 56 metrics)
            # Wait: check loss_fn in gumbel_invert.py (mean over pixels & metrics or sum?)
            # We report raw numbers clearly and check thresholds directly in summary!
            frac_max_z_below_fwd2_median_rmse_0p073=round(float((arr("max_z_shared") < 0.073).mean()), 4),
            frac_max_z_below_fwd2_mean_rmse_0p139=round(float((arr("max_z_shared") < 0.139).mean()), 4),
            frac_max_z_below_fwd2_worst_rmse_0p394=round(float((arr("max_z_shared") < 0.394).mean()), 4),
        )

    per_metric_report = []
    for k, name in enumerate(METRICS):
        zs = metric_z_changes[k]
        per_metric_report.append(dict(
            metric=name,
            changed_frac=round(float(metric_changed_counts[k] / max(1, total_flips)), 4),
            median_z_when_changed=round(float(np.median(zs)), 4) if zs else 0.0,
            p90_z_when_changed=round(float(np.percentile(zs, 90)), 4) if zs else 0.0,
        ))
    per_metric_report.sort(key=lambda r: (-r["changed_frac"], -r["median_z_when_changed"]))

    return dict(
        total_flips=total_flips,
        f64_exact_zero_flips=f64_exact_zero,
        f16_collision_flips=f16_collisions,
        strata={k: summarize_stratum(v) for k, v in strata.items()},
        per_metric_signal=per_metric_report,
        n_metrics_ever_changing_for_label_flips=int(sum(1 for r in per_metric_report if r["changed_frac"] > 0)),
        n_metrics_zero_signal_for_label_flips=int(sum(1 for r in per_metric_report if r["changed_frac"] == 0)),
        difficulty_by_landscape=difficulty_rows,
    )


# ---------------------------------------------------------------------------
# Check 2B: float16 rounding distortion across all 56 metrics on normal data
# ---------------------------------------------------------------------------
def check_float16_distortion(M64_list, norm):
    M64 = np.stack(M64_list)  # (N, 56, H, W)
    M16 = _quantize_f16(M64)
    rows = []
    for k, name in enumerate(METRICS):
        a = M64[:, k]
        b = M16[:, k]
        valid = (~np.isnan(a)) & (~np.isnan(b))
        if not valid.any():
            rows.append(dict(metric=name, valid_frac=0.0, max_z_err=0.0, p99_z_err=0.0, overflow_clipped=0))
            continue
        za = (np.sign(a[valid]) * np.log1p(np.abs(a[valid])) - norm.mu[k]) / norm.sd[k]
        zb = (np.sign(b[valid]) * np.log1p(np.abs(b[valid])) - norm.mu[k]) / norm.sd[k]
        zerr = np.abs(za - zb)
        clipped = int((np.abs(a[valid]) > 6e4).sum())
        rows.append(dict(
            metric=name,
            valid_frac=round(float(valid.mean()), 4),
            max_z_err=round(float(zerr.max()), 6),
            p99_z_err=round(float(np.percentile(zerr, 99)), 6),
            overflow_clipped=clipped,
        ))
    rows.sort(key=lambda r: -r["max_z_err"])
    return rows


# ---------------------------------------------------------------------------
# Check 4: S5 vs S5 x D4 canonical window compression & 128x128 lookup coverage
# ---------------------------------------------------------------------------
def _canonical_s5_from_flat(flat):
    """flat: (M, 25) int8 with -1 outside -> S5-canonical (M, 25) int8."""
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


# Precompute the 8 D4 index permutations of a 5x5 grid
def _d4_perms():
    grid = np.arange(25).reshape(5, 5)
    perms = []
    for rot in range(4):
        g = np.rot90(grid, rot)
        perms.append(g.ravel().copy())
        perms.append(np.fliplr(g).ravel().copy())
    return perms


D4_PERMS = _d4_perms()


def canonical_windows_s5_d4(L, chunk_windows=100_000):
    """All 5x5 windows of L (N,H,W) canonicalized jointly under S5 x D4."""
    N, H, W = L.shape
    pad = np.full((N, H + 4, W + 4), -1, dtype=np.int8)
    pad[:, 2:2 + H, 2:2 + W] = L
    views = np.lib.stride_tricks.sliding_window_view(pad, (5, 5), axis=(1, 2)).reshape(-1, 25)
    M = len(views)
    best_all = np.empty((M, 25), dtype=np.int8)
    for s in range(0, M, chunk_windows):
        sub = views[s:s + chunk_windows]
        # Shift by +10 so -1 -> 9 and 0..4 -> 10..14 (no NUL bytes, so S25 compares all 25 bytes)
        best = _canonical_s5_from_flat(sub[:, D4_PERMS[0]])
        best_v = np.ascontiguousarray((best + 10).astype(np.uint8)).view("S25").ravel()
        for perm in D4_PERMS[1:]:
            cand = _canonical_s5_from_flat(sub[:, perm])
            cand_v = np.ascontiguousarray((cand + 10).astype(np.uint8)).view("S25").ravel()
            better = cand_v < best_v
            if better.any():
                best[better] = cand[better]
                best_v = np.where(better, cand_v, best_v)
        best_all[s:s + chunk_windows] = best
    return best_all


def _unique_byte_rows(arr):
    v = np.ascontiguousarray(arr).view(np.dtype((np.void, arr.shape[1]))).ravel()
    return np.unique(v)


def check_symmetry_compression(train_ls, test128_with_p):
    t0 = time.time()
    k_s5_tr = canonical_windows(train_ls)
    u_s5_tr = _unique_byte_rows(k_s5_tr)
    t1 = time.time()
    k_s5d4_tr = canonical_windows_s5_d4(train_ls)
    u_s5d4_tr = _unique_byte_rows(k_s5d4_tr)
    t2 = time.time()

    L128 = np.stack([ls for ls, _ in test128_with_p])
    k_s5_te = canonical_windows(L128)
    v_s5_te = np.ascontiguousarray(k_s5_te).view(np.dtype((np.void, 25))).ravel()
    cov_s5 = float(np.isin(v_s5_te, u_s5_tr).mean())

    k_s5d4_te = canonical_windows_s5_d4(L128)
    v_s5d4_te = np.ascontiguousarray(k_s5d4_te).view(np.dtype((np.void, 25))).ravel()
    in_s5d4 = np.isin(v_s5d4_te, u_s5d4_tr)
    cov_s5d4 = float(in_s5d4.mean())

    # Coverage split by landscape p
    H, W = L128.shape[1], L128.shape[2]
    per_map = []
    for idx, (_, p_val) in enumerate(test128_with_p):
        sl = slice(idx * H * W, (idx + 1) * H * W)
        c5 = float(np.isin(v_s5_te[sl], u_s5_tr).mean())
        c54 = float(in_s5d4[sl].mean())
        per_map.append(dict(p=round(p_val, 3), cov_s5=round(c5, 4), cov_s5_d4=round(c54, 4)))
    per_map.sort(key=lambda r: r["p"])

    return dict(
        n_train_maps_32=len(train_ls),
        total_train_windows=int(len(k_s5_tr)),
        distinct_s5=int(len(u_s5_tr)),
        distinct_s5_d4=int(len(u_s5d4_tr)),
        extra_d4_compression_ratio=round(len(u_s5_tr) / max(1, len(u_s5d4_tr)), 3),
        s5_time_s=round(t1 - t0, 2),
        s5_d4_time_s=round(t2 - t1, 2),
        test128_cov_s5=round(cov_s5, 4),
        test128_cov_s5_d4=round(cov_s5d4, 4),
        test128_miss_reduction_pct=round((1 - (1 - cov_s5d4) / max(1e-9, 1 - cov_s5)) * 100, 1),
        test128_by_p=per_map,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "out", "diag_step0.json"))
    args = ap.parse_args()

    t_start = time.time()
    print("[Step 0] 1/5 Generating landscapes & fitting Normalizer...", flush=True)
    with Pool(4) as pool:
        # 48 x 32x32 landscapes for normalizer + float16 audit (~49k windows)
        norm_data = pool.map(_gen_and_metrics, [(10000 + i, 32, None) for i in range(48)], chunksize=4)
    L_norm = [r[0] for r in norm_data]
    M_norm = [r[2] for r in norm_data]
    norm = NumpyNormalizer().fit(np.stack(M_norm))
    print(f"   Normalizer fitted on {len(L_norm)} 32x32 maps ({time.time() - t_start:.1f}s)", flush=True)

    print("[Step 0] 2/5 Checking exact S5 x D4 symmetry invariance of all 56 metrics...", flush=True)
    sym_res = check_symmetry_invariance(L_norm)
    print("  ", json.dumps(sym_res), flush=True)

    print("[Step 0] 3/5 Measuring exact signal-to-noise (Delta_min) & float16 rounding on patch flips...", flush=True)
    t1 = time.time()
    # Generate 24 x 64x64 + 12 x 128x128 landscapes spanning p in [0.1, 0.6]
    p_grid_64 = np.linspace(0.11, 0.59, 24)
    p_grid_128 = np.linspace(0.11, 0.59, 12)
    with Pool(4) as pool:
        ls64 = pool.map(_gen_landscape, [(20000 + i, 64, p) for i, p in enumerate(p_grid_64)], chunksize=2)
        ls128 = pool.map(_gen_landscape, [(30000 + i, 128, p) for i, p in enumerate(p_grid_128)], chunksize=1)
    flip_res = analyze_patch_flips(ls64 + ls128, norm, max_flips_per_stratum=150)
    f16_dist = check_float16_distortion(M_norm, norm)
    print(f"   Analyzed {flip_res['total_flips']} shape-preserving patch flips ({time.time() - t1:.1f}s)", flush=True)

    print("[Step 0] 4/5 Measuring S5 vs S5 x D4 window compression & 128x128 lookup coverage...", flush=True)
    t2 = time.time()
    with Pool(4) as pool:
        tr_list = pool.map(_gen_landscape, [(40000 + i, 32, None) for i in range(1200)], chunksize=20)
    tr32 = np.stack([ls for ls, _ in tr_list])
    comp_res = check_symmetry_compression(tr32, ls128)
    print(f"   Compression done ({time.time() - t2:.1f}s): S5={comp_res['distinct_s5']:,} -> "
          f"S5xD4={comp_res['distinct_s5_d4']:,} ({comp_res['extra_d4_compression_ratio']}x extra), "
          f"128x128 cov {comp_res['test128_cov_s5']:.3f} -> {comp_res['test128_cov_s5_d4']:.3f}", flush=True)

    print("[Step 0] 5/5 Benchmarking exact lsm_metrics.py speed on a 128x128 map...", flush=True)
    t3 = time.time()
    _ = _metric_maps64(ls128[len(ls128) // 2][0])  # cached per-unique-window in map
    dt_cached = time.time() - t3
    t4 = time.time()
    pad = np.full((132, 132), -1, dtype=np.int8)
    pad[2:130, 2:130] = ls128[len(ls128) // 2][0]
    for i in range(16):
        for j in range(128):
            _compute_vec64(pad[i:i + 5, j:j + 5])
    dt_uncached_est = (time.time() - t4) * 8.0
    speed_res = dict(
        map128_p=round(ls128[len(ls128) // 2][1], 3),
        full_128x128_uncached_est_s=round(dt_uncached_est, 2),
        full_128x128_inmap_cached_s=round(dt_cached, 2),
        windows_per_sec_uncached=round(16384 / dt_uncached_est, 1),
    )

    report = dict(
        total_runtime_s=round(time.time() - t_start, 1),
        symmetry_invariance=sym_res,
        patch_flip_snr=flip_res,
        float16_top10_distorted_metrics=f16_dist[:10],
        window_symmetry_compression=comp_res,
        exact_metric_speed=speed_res,
        forward_v2_reference_from_logs=dict(
            mean_r2=0.9806,
            median_r2=0.9946,
            min_r2=0.8450,
            implied_mean_rmse_sd=round(math.sqrt(1 - 0.9806), 4),
            implied_median_rmse_sd=round(math.sqrt(1 - 0.9946), 4),
            implied_worst_rmse_sd=round(math.sqrt(1 - 0.8450), 4),
            windows_all_metrics_within_0p01sd=0.0,
            gumbel_hard_wrong_beat_truth_frac=0.1875,
        ),
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Step 0] Saved full diagnostic report to {args.out} ({report['total_runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
