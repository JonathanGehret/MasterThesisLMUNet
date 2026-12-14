"""Local unit tests for Phase 3 (Issue #6) and Phase 4 (Issue #7) modules.

Runs without PyTorch (tests all NumPy/SciPy NLM generators, real-raster remapping,
R parity case exporter, identifiability sweep, and py_compile on PyTorch MaskGIT files).
"""
import os
import py_compile
import sys
import tempfile

import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from v3.nlm_generators import (
    NLM_FAMILIES,
    load_categorical_raster_patches,
    remap_categorical_patch,
    sample_diverse_landscape,
)
from v3.r_parity_check import build_parity_cases, export_cases
from v3.identifiability_sweep import METRIC_SUBSETS, analyze_window_identifiability


def test_all_5_nlm_families_and_variable_classes():
    rng = np.random.default_rng(123)
    for fam in NLM_FAMILIES:
        for k in (2, 3, 5, 7):
            ls, meta = sample_diverse_landscape(24, family=fam, n_classes=k, rng=rng)
            assert ls.shape == (24, 24)
            assert ls.dtype == np.int8
            assert ls.min() >= 0 and ls.max() < k
            assert meta["family"] == fam
            assert meta["n_classes"] == k


def test_remap_and_load_categorical_raster_patches():
    # Simulated CORINE codes (e.g. 111, 211, 311, 312, 313, 512) -> remapped to 0..4
    rng = np.random.default_rng(7)
    codes = np.array([111, 211, 311, 312, 313, 512], dtype=np.int32)
    raster = rng.choice(codes, size=(48, 48))
    remapped, mapping = remap_categorical_patch(raster, max_classes=5)
    assert remapped.shape == (48, 48)
    assert remapped.min() >= 0 and remapped.max() <= 4
    assert len(mapping) == 6

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "corine_mock.npy")
        np.save(p, raster)
        patches = load_categorical_raster_patches(p, patch_size=16, max_classes=5, stride=16)
        assert patches.shape == (9, 16, 16)
        assert patches.dtype == np.int8
        assert patches.max() <= 4


def test_r_parity_export_cases():
    cases = build_parity_cases()
    assert len(cases) == 6
    assert "uniform_1class" in cases
    assert "checkerboard_2class" in cases
    with tempfile.TemporaryDirectory() as td:
        export_cases(td)
        for name in cases:
            assert os.path.exists(os.path.join(td, f"{name}_grid.csv"))
            assert os.path.exists(os.path.join(td, f"{name}_py.npz"))


def test_identifiability_analysis_monotonic():
    rng = np.random.default_rng(0)
    # Synthetic metric matrix where more metrics => strictly >= unique preimage fraction
    win_keys = np.zeros((200, 25), dtype=np.int8)
    mat = rng.integers(0, 5, size=(200, 56)).astype(np.float64)
    res = analyze_window_identifiability(win_keys, mat, subsets=METRIC_SUBSETS)
    assert res["all_56"]["unique_preimage_frac"] >= res["eco_5"]["unique_preimage_frac"]
    assert res["eco_5"]["unique_preimage_frac"] >= res["eco_3"]["unique_preimage_frac"]


def test_phase34_all_scripts_compile():
    v3_dir = os.path.dirname(os.path.abspath(__file__))
    files = [
        "nlm_generators.py",
        "r_parity_check.py",
        "identifiability_sweep.py",
        "maskgit_v3.py",
        "train_maskgit_v3.py",
        "eval_maskgit_v3.py",
        "sample_maskgit_v3.py",
        "run_colab_maskgit.py",
        "dataset_v3.py",
    ]
    for fn in files:
        py_compile.compile(os.path.join(v3_dir, fn), doraise=True)
