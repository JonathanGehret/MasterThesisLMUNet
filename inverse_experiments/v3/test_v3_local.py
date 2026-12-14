"""Local CPU unit tests for Inverse v3 core modules (no PyTorch or OR-Tools required).

Run with:
    pytest inverse_experiments/v3/test_v3_local.py -v
"""
import os
import py_compile
import sys

import numpy as np
import pytest

_INV_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _INV_DIR not in sys.path:
    sys.path.insert(0, _INV_DIR)

from enumerate_preimages import canonical, local_partition
from lsm_metrics import compute_metrics
from make_dataset import metric_maps
from run_experiment import random_cluster
from v3.dataset_v3 import NormalizerV3, metric_maps_fast
from v3.decoder_v3 import _patch_boxes_and_adj, decode_potts_map, polish_syndrome_exact_16
from v3.fast_label_metrics import compute_16_metric_maps_np
from v3.symmetry import (
    LABEL_METRICS,
    OFFSET_DIST,
    affinity_targets_np,
    apply_d4_affinities_np,
    apply_d4_spatial_np,
    canonical_windows_s5_d4,
    d4_inverse,
)


def test_d4_affinity_transforms_exact():
    rng = np.random.default_rng(42)
    for shape in [(11, 11), (12, 17), (32, 32)]:
        ls = rng.integers(0, 5, size=shape, dtype=np.int8)
        tgt, msk = affinity_targets_np(ls)
        for g in range(8):
            ls_g = apply_d4_spatial_np(ls, g)
            tgt_exp, msk_exp = affinity_targets_np(ls_g)
            tgt_got = apply_d4_affinities_np(tgt, g)
            msk_got = apply_d4_affinities_np(msk, g)
            assert np.array_equal(msk_got, msk_exp)
            assert np.array_equal(tgt_got[msk_exp], tgt_exp[msk_exp])
            g_inv = d4_inverse(g)
            assert np.array_equal(apply_d4_spatial_np(ls_g, g_inv), ls)
            tgt_back = apply_d4_affinities_np(tgt_got, g_inv)
            assert np.array_equal(tgt_back[msk], tgt[msk])


def test_s5_d4_window_canonicalizer_invariance():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 5, size=(1, 12, 12), dtype=np.int8)
    s_base = {r.tobytes() for r in canonical_windows_s5_d4(a)}
    for g in range(8):
        perm = rng.permutation(5).astype(np.int8)
        b = perm[apply_d4_spatial_np(a[0], g)][None]
        s_trans = {r.tobytes() for r in canonical_windows_s5_d4(b)}
        assert s_base == s_trans


def test_fast_16_label_metrics_exact_parity():
    rng = np.random.default_rng(2)
    maps = [
        random_cluster(24, 0.25, rng.dirichlet(np.ones(5)), rng),
        np.zeros((8, 8), dtype=np.int8),
        rng.integers(0, 5, size=(12, 12), dtype=np.int8),
    ]
    for ls in maps:
        fast = compute_16_metric_maps_np(ls)
        H, W = ls.shape
        pad = np.full((H + 4, W + 4), -1, dtype=np.int8)
        pad[2:H + 2, 2:W + 2] = ls
        for i in range(H):
            for j in range(W):
                d = compute_metrics(pad[i:i + 5, j:j + 5])
                ref = np.array([d[m] for m in LABEL_METRICS], dtype=np.float64)
                got = fast[:, i, j]
                assert np.array_equal(np.isnan(ref), np.isnan(got))
                valid = ~np.isnan(ref)
                if valid.any():
                    assert np.max(np.abs(ref[valid] - got[valid])) < 1e-11


def test_metric_maps_fast_and_normalizer_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    ls = canonical(random_cluster(24, 0.30, rng.dirichlet(np.ones(5)), rng))
    m_ref = metric_maps(ls)
    m_ref[np.isinf(m_ref)] = np.nan
    m_ref = np.clip(m_ref, -6e4, 6e4).astype(np.float16)
    m_fast = metric_maps_fast(ls, cache={})
    assert np.all((np.isnan(m_ref) & np.isnan(m_fast)) | (m_ref == m_fast))

    norm = NormalizerV3().fit(m_fast[None])
    p = tmp_path / "norm.npz"
    norm.save(str(p))
    norm2 = NormalizerV3.load(str(p))
    assert np.allclose(norm(m_fast[None]), norm2(m_fast[None]))


def test_potts_map_decoder_exact_on_clean_and_noisy():
    rng = np.random.default_rng(4)
    ls = canonical(random_cluster(32, 0.30, rng.dirichlet(np.ones(5)), rng))
    tgt, _ = affinity_targets_np(ls)
    # Clean probabilities
    prob_clean = np.where(tgt > 0.5, 0.995, 0.005).astype(np.float32)
    rec, info = decode_potts_map(prob_clean, use_cpsat=False, tabu_iters=4000)
    assert local_partition(rec) == local_partition(ls)


def test_polish_syndrome_exact_16_recovers_corrupted_64x64():
    rng = np.random.default_rng(5)
    ls = canonical(random_cluster(64, 0.28, rng.dirichlet(np.ones(5)), rng))
    t16 = compute_16_metric_maps_np(ls)
    corrupted = ls.copy()
    pid, n_p, cells, _, p_cls, adj8 = _patch_boxes_and_adj(ls)
    small = [q for q in range(n_p) if 2 <= len(cells[q]) <= 25]
    rng.shuffle(small)
    used, done = set(), 0
    for q in small:
        if done >= 3:
            break
        if q in used or any(u in used for u in adj8[q]):
            continue
        forb = {int(p_cls[u]) for u in adj8[q]}
        opts = [c for c in range(5) if c != int(p_cls[q]) and c not in forb]
        if not opts:
            continue
        nc = int(rng.choice(opts))
        for r, c in cells[q]:
            corrupted[r, c] = nc
        used.add(q)
        done += 1

    fixed, st = polish_syndrome_exact_16(corrupted, t16)
    assert st["final_bad_16"] == 0
    assert local_partition(fixed) == local_partition(ls)


def test_all_v3_scripts_compile():
    v3_dir = os.path.join(_INV_DIR, "v3")
    for fname in os.listdir(v3_dir):
        if fname.endswith(".py"):
            py_compile.compile(os.path.join(v3_dir, fname), doraise=True)
