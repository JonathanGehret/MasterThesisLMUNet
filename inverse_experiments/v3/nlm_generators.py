"""Phase 4 (Issue #7): Diverse Ecological NLM Generators & Real Land-Cover Patch Loader.

Provides 5 distinct Neutral Landscape Model (NLM) families matching R's NLMR conventions,
all supporting arbitrary grid sizes and variable class counts (k >= 2, default 5):
  1. randomcluster  — percolation-based random cluster NLM (original thesis family)
  2. gaussianfield  — spatially autocorrelated 2D Gaussian Random Field + quantile binning
  3. fbm            — 2D Fractional Brownian Motion (Hurst exponent H in [0.1, 0.9])
  4. mosaic         — Voronoi / mosaic tessellation from random germs
  5. percolation    — multi-scale hierarchical curdling / percolation

Also includes a real categorical raster loader (e.g., CORINE land-cover patches) that
remaps observed classes into 0..k-1 and tiles into square patches.
"""
import os
import sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

NLM_FAMILIES = ("randomcluster", "gaussianfield", "fbm", "mosaic", "percolation")


def _sample_weights(n_classes, rng, weights=None):
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        return w / w.sum()
    return rng.dirichlet(np.ones(n_classes, dtype=np.float64))


def _bin_continuous(field, n_classes, weights):
    """Quantile-bin a continuous 2D field into discrete classes 0..n_classes-1."""
    flat = field.ravel()
    order = np.argsort(flat, kind="mergesort")
    n = len(flat)
    cuts = np.round(np.cumsum(weights) * n).astype(np.int64)
    cuts[-1] = n
    out = np.empty(n, dtype=np.int8)
    prev = 0
    for c, hi in enumerate(cuts):
        out[order[prev:hi]] = c
        prev = hi
    return out.reshape(field.shape)


def nlm_randomcluster(size, p=None, n_classes=5, weights=None, rng=None):
    """Python port of NLMR::nlm_randomcluster (Saura & Martinez-Millan 2000) for variable k."""
    rng = np.random.default_rng() if rng is None else rng
    if p is None:
        p = float(rng.uniform(0.10, 0.60))
    w = _sample_weights(n_classes, rng, weights)
    mask = rng.random((size, size)) < p
    lab, n_comp = ndimage.label(mask)  # 4-connected clusters, matching NLMR
    out = np.full((size, size), -1, dtype=np.int8)
    if n_comp > 0:
        comp_cls = rng.choice(n_classes, size=n_comp, p=w).astype(np.int8)
        out[mask] = comp_cls[lab[mask] - 1]
    if (out < 0).all():
        out[rng.integers(size), rng.integers(size)] = rng.choice(n_classes, p=w)
    # Iteratively fill remaining cells by majority class of labelled 8-neighbours
    while (out < 0).any():
        nxt = out.copy()
        for r, c in zip(*np.where(out < 0)):
            nb = out[max(0, r - 1):r + 2, max(0, c - 1):c + 2].ravel()
            nb = nb[nb >= 0]
            if len(nb):
                vals, cnt = np.unique(nb, return_counts=True)
                nxt[r, c] = rng.choice(vals[cnt == cnt.max()])
        out = nxt
    return out


def nlm_gaussianfield(size, autocorr_range=None, n_classes=5, weights=None, rng=None):
    """2D spatially autocorrelated Gaussian Random Field + quantile binning."""
    rng = np.random.default_rng() if rng is None else rng
    if autocorr_range is None:
        autocorr_range = float(rng.uniform(1.0, max(2.5, size / 6.0)))
    w = _sample_weights(n_classes, rng, weights)
    noise = rng.standard_normal((size, size))
    field = ndimage.gaussian_filter(noise, sigma=autocorr_range, mode="reflect")
    # Tiny tie-breaking jitter so flat regions still split cleanly by quantiles
    field = field + 1e-9 * rng.standard_normal((size, size))
    return _bin_continuous(field, n_classes, w)


def nlm_fbm(size, hurst=None, n_classes=5, weights=None, rng=None):
    """2D Fractional Brownian Motion via FFT spectral power law S(f) ~ |f|^{-(2H+2)}."""
    rng = np.random.default_rng() if rng is None else rng
    if hurst is None:
        hurst = float(rng.uniform(0.10, 0.90))
    w = _sample_weights(n_classes, rng, weights)
    # Generate on padded grid to avoid periodic wrap-around artifacts
    pad = int(2 ** np.ceil(np.log2(max(32, size * 2))))
    fy = np.fft.fftfreq(pad)[:, None]
    fx = np.fft.fftfreq(pad)[None, :]
    freq2 = fx * fx + fy * fy
    beta = 2.0 * hurst + 2.0
    amp = np.zeros_like(freq2)
    nz = freq2 > 0
    amp[nz] = freq2[nz] ** (-beta / 4.0)

    white = rng.standard_normal((pad, pad))
    spec = np.fft.fft2(white) * amp
    field = np.fft.ifft2(spec).real[:size, :size]
    field = field + 1e-9 * rng.standard_normal((size, size))
    return _bin_continuous(field, n_classes, w)


def nlm_mosaic(size, n_germs=None, n_classes=5, weights=None, rng=None):
    """Voronoi / mosaic tessellation landscape from random germ points."""
    rng = np.random.default_rng() if rng is None else rng
    if n_germs is None:
        lo = max(6, (size * size) // 256)
        hi = max(lo + 4, (size * size) // 20)
        n_germs = int(rng.integers(lo, hi + 1))
    w = _sample_weights(n_classes, rng, weights)
    germs = rng.uniform(0.0, float(size), size=(n_germs, 2))
    germ_cls = rng.choice(n_classes, size=n_germs, p=w).astype(np.int8)

    yy, xx = np.mgrid[0:size, 0:size]
    pts = np.column_stack([yy.ravel() + 0.5, xx.ravel() + 0.5])
    _, nn = cKDTree(germs).query(pts, k=1)
    return germ_cls[nn].reshape(size, size)


def nlm_percolation(size, p_coarse=None, n_classes=5, weights=None, rng=None):
    """Multi-scale hierarchical curdling / percolation landscape."""
    rng = np.random.default_rng() if rng is None else rng
    w = _sample_weights(n_classes, rng, weights)
    if p_coarse is None:
        p_coarse = float(rng.uniform(0.35, 0.75))

    # Build 2-level coarse-to-fine curdled field
    c_size = max(4, size // 4)
    coarse = (rng.random((c_size, c_size)) < p_coarse).astype(np.float64)
    coarse_up = ndimage.zoom(coarse, size / c_size, order=1)[:size, :size]
    fine = rng.random((size, size))
    field = 0.6 * coarse_up + 0.4 * fine
    return _bin_continuous(field, n_classes, w)


def sample_diverse_landscape(size, family="mixed", n_classes=5, rng=None):
    """Sample a discrete landscape from any NLM family or uniformly from all 5 families.

    Returns:
        ls: (size, size) int8 in 0..n_classes-1
        meta: dict with family, n_classes, and generator parameters
    """
    rng = np.random.default_rng() if rng is None else rng
    fam = str(rng.choice(NLM_FAMILIES)) if family == "mixed" else family
    if fam == "randomcluster":
        p = float(rng.uniform(0.10, 0.60))
        ls = nlm_randomcluster(size, p=p, n_classes=n_classes, rng=rng)
        return ls, dict(family=fam, n_classes=n_classes, p=round(p, 4))
    if fam == "gaussianfield":
        r = float(rng.uniform(1.0, max(2.5, size / 6.0)))
        ls = nlm_gaussianfield(size, autocorr_range=r, n_classes=n_classes, rng=rng)
        return ls, dict(family=fam, n_classes=n_classes, autocorr_range=round(r, 4))
    if fam == "fbm":
        h = float(rng.uniform(0.10, 0.90))
        ls = nlm_fbm(size, hurst=h, n_classes=n_classes, rng=rng)
        return ls, dict(family=fam, n_classes=n_classes, hurst=round(h, 4))
    if fam == "mosaic":
        lo = max(6, (size * size) // 256)
        hi = max(lo + 4, (size * size) // 20)
        g = int(rng.integers(lo, hi + 1))
        ls = nlm_mosaic(size, n_germs=g, n_classes=n_classes, rng=rng)
        return ls, dict(family=fam, n_classes=n_classes, n_germs=g)
    if fam == "percolation":
        pc = float(rng.uniform(0.35, 0.75))
        ls = nlm_percolation(size, p_coarse=pc, n_classes=n_classes, rng=rng)
        return ls, dict(family=fam, n_classes=n_classes, p_coarse=round(pc, 4))
    raise ValueError(f"Unknown NLM family: {fam}. Expected one of {NLM_FAMILIES} or 'mixed'.")


def remap_categorical_patch(arr, max_classes=5, nodata_values=(-9999, -1, 0)):
    """Remap an arbitrary integer land-cover raster patch (e.g. CORINE) into 0..k-1.

    If more than `max_classes` distinct classes appear, merges the rarest tail classes
    into class `max_classes - 1`. Returns (remapped_int8, class_mapping_dict).
    """
    a = np.asarray(arr)
    vals, counts = np.unique(a, return_counts=True)
    order = np.argsort(-counts)
    vals = vals[order]
    mapping = {}
    out = np.zeros(a.shape, dtype=np.int8)
    for rank, v in enumerate(vals):
        tgt = min(rank, max_classes - 1) if max_classes is not None else rank
        mapping[int(v)] = int(tgt)
        out[a == v] = tgt
    return out, mapping


def load_categorical_raster_patches(path, patch_size=32, max_classes=5, stride=None):
    """Load a real categorical raster (.npy, .npz, .tif/.tiff, or .png) and tile into patches."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext == ".npz":
        d = np.load(path)
        key = "landscapes" if "landscapes" in d else list(d.keys())[0]
        arr = d[key]
    else:
        try:
            import rasterio
            with rasterio.open(path) as src:
                arr = src.read(1)
        except ImportError:
            from PIL import Image
            arr = np.array(Image.open(path))

    if arr.ndim == 3:
        # Already a stack of patches (N, H, W)
        patches = [remap_categorical_patch(p, max_classes=max_classes)[0] for p in arr]
        return np.stack(patches).astype(np.int8)

    H, W = arr.shape
    st = patch_size if stride is None else stride
    patches = []
    for r in range(0, H - patch_size + 1, st):
        for c in range(0, W - patch_size + 1, st):
            p, _ = remap_categorical_patch(arr[r:r + patch_size, c:c + patch_size], max_classes=max_classes)
            patches.append(p)
    if not patches:
        raise ValueError(f"Raster {path} ({H}x{W}) is smaller than patch_size={patch_size}")
    return np.stack(patches).astype(np.int8)
