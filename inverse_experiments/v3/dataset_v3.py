"""Fast, Colab-friendly dataset generation & Normalizer for Inverse v3.

Improvements over make_dataset.py (v1/v2):
1. Cross-map S5 x D4 canonical window caching inside each worker -> 4x-6x faster generation!
2. Optional hard-regime oversampling (p in [0.20, 0.40], where Step 0 showed 3x-5x more
   patches and ultra-weak corner pairs) for TRAINING sets, while keeping TEST sets strictly
   uniform p in [0.1, 0.6] for apples-to-apples comparison against ccr-75f6124a-xta6ss.
3. Pure-NumPy NormalizerV3 saved cleanly as .npz (no pickle fragility across modules).

Usage:
    python3 -m v3.dataset_v3 --n 12000 --size 32 --seed 1 --out data/train32_v3.npz --hard-frac 0.5
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from enumerate_preimages import canonical
from lsm_metrics import METRICS, compute_metrics
from run_experiment import random_cluster
from v3.nlm_generators import NLM_FAMILIES, sample_diverse_landscape
from v3.symmetry import canonical_windows_s5_d4


# ---------------------------------------------------------------------------
# Pure-NumPy Normalizer (exact same transform as inverse_model.Normalizer)
# ---------------------------------------------------------------------------
class NormalizerV3:
    def __init__(self, mu=None, sd=None):
        self.mu = mu
        self.sd = sd

    @staticmethod
    def _log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, m, max_maps=2000):
        x = self._log(m[: min(len(m), max_maps)].astype(np.float32))
        with np.errstate(all="ignore"):
            self.mu = np.nanmean(x, axis=(0, 2, 3)).astype(np.float32)
            self.sd = (np.nanstd(x, axis=(0, 2, 3)) + 1e-6).astype(np.float32)
        self.mu = np.nan_to_num(self.mu, nan=0.0)
        self.sd = np.nan_to_num(self.sd, nan=1.0)
        return self

    def __call__(self, m):
        """m: (N, 56, H, W) float16/float32 with NaN -> (N, 112, H, W) float32."""
        x = self._log(m.astype(np.float32))
        nan = np.isnan(x)
        x = (x - self.mu[None, :, None, None]) / self.sd[None, :, None, None]
        x[nan] = 0.0
        return np.concatenate([x, nan.astype(np.float32)], axis=1)

    def normalize_windows(self, mw):
        """mw: (M, 56) float16/float32 -> (V (M, 56), N_mask (M, 56)) float32."""
        x = self._log(mw.astype(np.float32))
        nan = np.isnan(x)
        x = (x - self.mu[None, :]) / self.sd[None, :]
        x[nan] = 0.0
        return x, nan.astype(np.float32)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, mu=self.mu, sd=self.sd)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(mu=d["mu"].astype(np.float32), sd=d["sd"].astype(np.float32))


# ---------------------------------------------------------------------------
# Fast S5 x D4 cached metric map generator
# ---------------------------------------------------------------------------
_WIN_CACHE = {}
_WIN_CACHE_MAX = 400_000


def _compute_vec16(win_5x5):
    with np.errstate(all="ignore"):
        d = compute_metrics(win_5x5)
    v = np.array([d[k] for k in METRICS], dtype=np.float32)
    v[np.isinf(v)] = np.nan
    return np.clip(v, -6e4, 6e4).astype(np.float16)


def metric_maps_fast(ls, cache=None):
    """Compute (56, H, W) float16 exact metric maps using S5 x D4 canonical window caching."""
    H, W = ls.shape
    cdict = _WIN_CACHE if cache is None else cache
    keys = canonical_windows_s5_d4(ls[None], chunk_windows=H * W)  # (H*W, 25) int8
    # Deduplicate within this map first
    key_bytes = [row.tobytes() for row in keys]
    out = np.empty((H * W, len(METRICS)), dtype=np.float16)
    for idx, kb in enumerate(key_bytes):
        val = cdict.get(kb)
        if val is None:
            val = _compute_vec16(keys[idx].reshape(5, 5))
            if len(cdict) < _WIN_CACHE_MAX:
                cdict[kb] = val
        out[idx] = val
    return out.reshape(H, W, len(METRICS)).transpose(2, 0, 1)


def _worker_one(args):
    seed, size, hard_frac, family, n_classes = args
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 6)) if n_classes == 0 else int(n_classes)
    if family == "randomcluster" and k == 5:
        if hard_frac > 0.0 and rng.random() < hard_frac:
            p = float(rng.uniform(0.20, 0.40))
        else:
            p = float(rng.uniform(0.10, 0.60))
        ai = rng.dirichlet(np.ones(5))
        ls = canonical(random_cluster(size, p, ai, rng))
        fam_used = "randomcluster"
    else:
        ls_raw, meta = sample_diverse_landscape(size, family=family, n_classes=k, rng=rng)
        ls = canonical(ls_raw)
        p = float(meta.get("p", meta.get("hurst", meta.get("p_coarse", -1.0))))
        fam_used = meta["family"]
    m = metric_maps_fast(ls)
    return ls, m, np.float32(p), fam_used, np.int8(k)


def generate_dataset(n, size, seed, out_path, hard_frac=0.0, workers=None, family="randomcluster", n_classes=5):
    workers = workers or max(1, (os.cpu_count() or 2))
    t0 = time.time()
    tasks = [(seed * 1_000_000 + i, size, hard_frac, family, n_classes) for i in range(n)]
    with Pool(workers) as pool:
        res = pool.map(_worker_one, tasks, chunksize=max(1, min(16, n // (workers * 4) + 1)))
    landscapes = np.stack([r[0] for r in res])
    metrics = np.stack([r[1] for r in res])
    ps = np.array([r[2] for r in res], dtype=np.float32)
    fams = np.array([r[3] for r in res])
    ks = np.array([r[4] for r in res], dtype=np.int8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, landscapes=landscapes, metrics=metrics, p=ps, family=fams, n_classes=ks)
    dt = time.time() - t0
    print(f"Saved {out_path}: {n} maps ({size}x{size}, family={family}, k={n_classes}, hard_frac={hard_frac}) "
          f"in {dt:.1f}s ({n / dt:.1f} maps/s)", flush=True)
    return landscapes, metrics, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--hard-frac", type=float, default=0.0,
                    help="Fraction of maps sampled from hard p in [0.20, 0.40] (use 0.0 for test sets)")
    ap.add_argument("--family", type=str, default="randomcluster",
                    choices=list(NLM_FAMILIES) + ["mixed"],
                    help="NLM family (randomcluster, gaussianfield, fbm, mosaic, percolation, or mixed)")
    ap.add_argument("--n-classes", type=int, default=5,
                    help="Number of classes (2..5, or 0 for random k in {2,3,4,5})")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--save-normalizer", type=str, default="",
                    help="Optional path to fit and save NormalizerV3 .npz")
    args = ap.parse_args()
    _, metrics, _ = generate_dataset(
        args.n, args.size, args.seed, args.out,
        hard_frac=args.hard_frac, workers=args.workers or None,
        family=args.family, n_classes=args.n_classes,
    )
    if args.save_normalizer:
        norm = NormalizerV3().fit(metrics)
        norm.save(args.save_normalizer)
        print(f"Saved normalizer to {args.save_normalizer}", flush=True)


if __name__ == "__main__":
    main()
