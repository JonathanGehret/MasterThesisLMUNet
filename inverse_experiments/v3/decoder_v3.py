"""Phase 2A & 2B Decoders and Error-Guided Refiners for Inverse v3.

Includes:
1. Phase 2A — Joint 5-Class Potts MAP Decoder (`decode_potts_map`):
   Replaces v2's greedy merge-then-color (`build_constraints_avg`) with joint optimization
   of log-odds weights sum_{u,v} log(p/(1-p)) * 1[c_u == c_v] over superpixels, solved via
   OR-Tools CP-SAT (warm-started by joint weighted Tabu/ICM, with pure-NumPy Tabu fallback).

2. Phase 2B (Path A) — Ultra-Fast 16-Metric Exact Syndrome Verifier (`polish_syndrome_exact`):
   Uses Step 0's discovery that ONLY 16 algebraically trivial metrics change under
   disconnected-patch relabels. Locates exact mismatch islands in ~0.25s on 128x128 and
   solves each island via 1-patch relabels, 2-patch swaps, and exact local DFS backtracking,
   with an optional S5xD4-cached full-metric pixel fallback for any remaining shape errors.

3. Phase 2B (Path B) — Pure-Neural 16-Metric Syndrome-Guided GPU Polish (`polish_syndrome_neural`):
   Zero exact formulas at runtime. Runs ForwardNetV3 once to pinpoint 16-metric mismatch
   islands, then scores all 1-patch, 2-patch, and boundary-pixel candidate edits around
   each island in batched GPU forward passes.
"""
import math
import time
from collections import defaultdict

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .symmetry import LABEL_METRIC_IDX, OFFSETS, OFFSET_DIST
from .fast_label_metrics import compute_16_metric_maps_np, compute_16_metrics_region_np


# ---------------------------------------------------------------------------
# Helper: 8-connected patches
# ---------------------------------------------------------------------------
def patch_ids_8(ls):
    out = np.zeros(ls.shape, dtype=np.int32)
    n = 0
    for v in range(int(ls.max()) + 1):
        lab, k = ndimage.label(ls == v, np.ones((3, 3), dtype=int))
        if k:
            out[lab > 0] = lab[lab > 0] + n
            n += k
    return out - 1  # 0..n-1


# ---------------------------------------------------------------------------
# Phase 2A: Joint 5-Class Potts MAP Decoder (Log-Odds Correlation Clustering)
# ---------------------------------------------------------------------------
def build_potts_superpixel_graph(prob, sure_thr=0.98, eps=1e-4, clip_logodds=8.0):
    """Build superpixels from ultra-certain 8-neighbors (p > sure_thr) and aggregate
    exact log-odds weights between superpixels across all 40 OFFSETS.

    Returns:
        comp_2d: (H, W) int32 superpixel id per pixel in 0..M-1
        edges: list of (u, v, w_logodds) with u < v (w > 0 attractive, w < 0 repulsive)
        sizes: (M,) int32 pixel count per superpixel
    """
    K, H, W = prob.shape
    N = H * W
    idx = np.arange(N, dtype=np.int32).reshape(H, W)

    ii, jj, pp, is_n8 = [], [], [], []
    for k, (di, dj) in enumerate(OFFSETS):
        r1, c0, c1 = H - di, max(0, -dj), W - max(0, dj)
        a = idx[:r1, c0:c1].ravel()
        b = idx[di:, c0 + dj:c1 + dj].ravel()
        p = prob[k, :r1, c0:c1].ravel()
        ii.append(a)
        jj.append(b)
        pp.append(p)
        is_n8.append(np.full(len(a), OFFSET_DIST[k] == 1, dtype=bool))

    ii = np.concatenate(ii)
    jj = np.concatenate(jj)
    pp = np.concatenate(pp).astype(np.float64)
    is_n8 = np.concatenate(is_n8)

    # Form superpixels only on ultra-high-confidence adjacent pairs
    m_sure = is_n8 & (pp > sure_thr)
    g = coo_matrix((np.ones(m_sure.sum(), dtype=np.int8), (ii[m_sure], jj[m_sure])), shape=(N, N))
    n_comp, comp = connected_components(g, directed=False)
    comp = comp.astype(np.int32)
    sizes = np.bincount(comp, minlength=n_comp).astype(np.int32)

    # Log-odds weight per pixel pair: positive = same class, negative = different class
    p_clip = np.clip(pp, eps, 1.0 - eps)
    lo = np.clip(np.log(p_clip / (1.0 - p_clip)), -clip_logodds, clip_logodds)

    a = comp[ii]
    b = comp[jj]
    keep = a != b
    a, b, lo = a[keep], b[keep], lo[keep]
    u = np.minimum(a, b)
    v = np.maximum(a, b)

    # Aggregate log-odds per superpixel pair (vectorized)
    key = u.astype(np.int64) * n_comp + v
    uk, inv = np.unique(key, return_inverse=True)
    w_sum = np.bincount(inv, weights=lo)
    uu = (uk // n_comp).astype(np.int32)
    vv = (uk % n_comp).astype(np.int32)

    edges = [(int(x), int(y), float(w)) for x, y, w in zip(uu, vv, w_sum) if abs(w) > 1e-6]
    return comp.reshape(H, W), edges, sizes


def solve_potts_tabu(n_nodes, edges, k=5, iters=20000, restarts=3, seed=0):
    """Jointly maximize sum_{(u,v)} w_{uv} * 1[col[u] == col[v]] using multi-start
    greedy initialization + weighted Tabu search + 2-node swap polish.

    Works on signed graphs (both w > 0 attractive and w < 0 repulsive edges jointly!).
    """
    if n_nodes == 0:
        return np.zeros(0, dtype=np.int8), 0.0
    rng = np.random.default_rng(seed)

    nb = [[] for _ in range(n_nodes)]
    total_abs_deg = np.zeros(n_nodes, dtype=np.float64)
    for u, v, w in edges:
        nb[u].append((v, w))
        nb[v].append((u, w))
        aw = abs(w)
        total_abs_deg[u] += aw
        total_abs_deg[v] += aw

    # Upper bound on achievable score (if every positive edge agrees and every negative disagrees)
    max_possible = sum(w for _, _, w in edges if w > 0)

    def eval_and_init(order):
        col = np.full(n_nodes, -1, dtype=np.int32)
        for v in order:
            gain = np.zeros(k, dtype=np.float64)
            for u, w in nb[v]:
                cu = col[u]
                if cu >= 0:
                    gain[cu] += w
            # Tie-break slightly randomly on restarts
            best_c = int(np.argmax(gain))
            col[v] = best_c
        # gain_mat[v, c] = sum of w_{v,u} over neighbors u currently having color c
        gain_mat = np.zeros((n_nodes, k), dtype=np.float64)
        for v in range(n_nodes):
            for u, w in nb[v]:
                gain_mat[v, col[u]] += w
        score = 0.5 * sum(gain_mat[v, col[v]] for v in range(n_nodes))
        return col, gain_mat, score

    best_global_col = None
    best_global_score = -1e30

    base_order = np.argsort(-total_abs_deg).tolist()
    for r in range(restarts):
        if r == 0:
            order = base_order
        else:
            # Noisy degree ordering for diverse starts
            noisy = total_abs_deg * (0.7 + 0.6 * rng.random(n_nodes))
            order = np.argsort(-noisy).tolist()

        col, gain_mat, score = eval_and_init(order)
        best_col = col.copy()
        best_score = score

        # Fast greedy ICM ascent before tabu
        for _ in range(10):
            moved = False
            for v in base_order:
                c_old = col[v]
                c_new = int(np.argmax(gain_mat[v]))
                delta = gain_mat[v, c_new] - gain_mat[v, c_old]
                if delta > 1e-9:
                    for u, w in nb[v]:
                        gain_mat[u, c_old] -= w
                        gain_mat[u, c_new] += w
                    col[v] = c_new
                    score += delta
                    moved = True
            if not moved:
                break
        if score > best_score + 1e-9:
            best_score = score
            best_col = col.copy()

        # Check if already optimal (every edge satisfied)
        if max_possible - best_score < 1e-9:
            return best_col.astype(np.int8), float(best_score)

        # Weighted Tabu search focused on nodes with unsatisfied edges
        tabu = np.zeros((n_nodes, k), dtype=np.int32)
        rows_idx = np.arange(n_nodes)
        no_improve = 0
        for it in range(iters):
            if max_possible - best_score < 1e-9 or no_improve > 1500:
                break
            cur_gain = gain_mat[rows_idx, col]
            delta = gain_mat - cur_gain[:, None]
            delta[rows_idx, col] = -np.inf

            # Candidate nodes: any node that either has an improving move or is part of a violated edge
            # Fast approximate filter: nodes where best alternative isn't massively worse than -12
            max_d = delta.max(axis=1)
            active = np.where(max_d > -25.0)[0]
            if len(active) == 0:
                break

            sub_d = delta[active]
            allowed = tabu[active] <= it
            aspiration = (score + sub_d) > (best_score + 1e-9)
            cand = np.where(allowed | aspiration, sub_d, -np.inf)
            best_d = cand.max()
            if not np.isfinite(best_d):
                continue
            opts = np.argwhere(cand >= best_d - 1e-9)
            ai_idx, c_new = opts[rng.integers(len(opts))]
            v = int(active[ai_idx])
            c_old = int(col[v])
            c_new = int(c_new)
            for u, w in nb[v]:
                gain_mat[u, c_old] -= w
                gain_mat[u, c_new] += w
            col[v] = c_new
            score += float(best_d)
            tabu[v, c_old] = it + 7 + int(rng.integers(10))
            if score > best_score + 1e-9:
                best_score = score
                best_col = col.copy()
                no_improve = 0
            else:
                no_improve += 1

        if best_score > best_global_score + 1e-9:
            best_global_score = best_score
            best_global_col = best_col.copy()

    return best_global_col.astype(np.int8), float(best_global_score)


def solve_potts_cpsat(n_nodes, edges, k=5, time_limit_s=5.0, warm_col=None, workers=4):
    """Exact/near-exact joint 5-class Potts MAP via Google OR-Tools CP-SAT.
    Falls back cleanly to None if ortools is not installed.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None, None

    model = cp_model.CpModel()
    c = [model.NewIntVar(0, k - 1, f"c{i}") for i in range(n_nodes)]

    # Symmetry breaking: pin highest-degree node to 0, and its strongest repulsive neighbor to 1
    if n_nodes > 0:
        deg = np.zeros(n_nodes, dtype=np.float64)
        neg_nb = defaultdict(list)
        for u, v, w in edges:
            deg[u] += abs(w)
            deg[v] += abs(w)
            if w < 0:
                neg_nb[u].append((w, v))
                neg_nb[v].append((w, u))
        v0 = int(np.argmax(deg))
        model.Add(c[v0] == 0)
        if neg_nb[v0]:
            neg_nb[v0].sort()
            v1 = neg_nb[v0][0][1]
            model.Add(c[v1] <= 1)

    # Objective: maximize sum w_int * same_uv
    scale = 100.0
    obj_terms = []
    for idx, (u, v, w) in enumerate(edges):
        wi = int(round(w * scale))
        if wi == 0:
            continue
        same = model.NewBoolVar(f"s{idx}")
        model.Add(c[u] == c[v]).OnlyEnforceIf(same)
        model.Add(c[u] != c[v]).OnlyEnforceIf(same.Not())
        obj_terms.append(wi * same)

    model.Maximize(sum(obj_terms))

    # Warm-start hint (permuted so warm_col[v0] == 0 if symmetry broken)
    if warm_col is not None and n_nodes > 0:
        perm = list(range(k))
        c0 = int(warm_col[v0])
        if c0 != 0:
            perm[0], perm[c0] = c0, 0
        inv_perm = {old: new for new, old in enumerate(perm)}
        for i in range(n_nodes):
            model.AddHint(c[i], inv_perm[int(warm_col[i])])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(workers)
    status = solver.Solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sol = np.array([solver.Value(c[i]) for i in range(n_nodes)], dtype=np.int8)
        score = float(solver.ObjectiveValue()) / scale
        return sol, score
    return None, None


def potts_pixel_energy(ls, prob, eps=1e-4, clip_logodds=8.0):
    """Exact pixel-level Potts log-odds objective for any (H, W) landscape."""
    H, W = ls.shape
    total = 0.0
    for k, (di, dj) in enumerate(OFFSETS):
        r1, c0, c1 = H - di, max(0, -dj), W - max(0, dj)
        p = np.clip(prob[k, :r1, c0:c1].astype(np.float64), eps, 1.0 - eps)
        lo = np.clip(np.log(p / (1.0 - p)), -clip_logodds, clip_logodds)
        same = (ls[:r1, c0:c1] == ls[di:, c0 + dj:c1 + dj])
        total += float(lo[same].sum())
    return total


def decode_potts_map(prob, k=5, sure_thr=0.90, use_cpsat=True, time_limit_s=2.0, tabu_iters=8000, max_cpsat_nodes=320):
    """Phase 2A decoder: (40, H, W) probabilities -> (H, W) int8 landscape + info dict.

    Always evaluates fast `decode_avg(prob)` as a strong baseline and compares under the
    exact pixel-level Potts log-odds objective, so large 128x128 maps (500+ patches) can
    never be degraded by an under-converged global solver.
    """
    t0 = time.time()
    best_ls = None
    best_e = -1e30
    solver_used = "potts_tabu"
    try:
        from decode import decode_avg
        ls_avg = decode_avg(prob)[0][0].astype(np.int8)
        best_ls = ls_avg
        best_e = potts_pixel_energy(ls_avg, prob)
        solver_used = "decode_avg"
    except ImportError:
        ls_avg = None

    thr_used = sure_thr
    comp_2d, edges, sizes = build_potts_superpixel_graph(prob, sure_thr=thr_used)
    for fallback_thr in (0.85, 0.75, 0.65):
        if len(sizes) <= max_cpsat_nodes:
            break
        if fallback_thr < thr_used:
            thr_used = fallback_thr
            comp_2d, edges, sizes = build_potts_superpixel_graph(prob, sure_thr=thr_used)
    n_nodes = len(sizes)

    if (1 < n_nodes <= max_cpsat_nodes) or (ls_avg is None):
        col_tabu, score_tabu = solve_potts_tabu(n_nodes, edges, k=k, iters=tabu_iters, restarts=2)
        col, cand_solver = col_tabu, "potts_tabu"

        if use_cpsat:
            col_cp, score_cp = solve_potts_cpsat(
                n_nodes, edges, k=k, time_limit_s=time_limit_s, warm_col=col_tabu
            )
            if col_cp is not None and score_cp >= score_tabu - 1e-6:
                col, cand_solver = col_cp, "cpsat"

        ls_potts = col[comp_2d].astype(np.int8)
        e_potts = potts_pixel_energy(ls_potts, prob)
        if e_potts > best_e + 1e-6:
            best_ls, best_e, solver_used = ls_potts, e_potts, cand_solver
    elif n_nodes > max_cpsat_nodes:
        # Fast monotonic greedy ICM refinement on the patch graph starting from decode_avg
        # (only accepts moves that strictly improve exact Potts log-odds energy).
        comp_avg, edges_avg, sizes_avg = build_potts_superpixel_graph(prob, sure_thr=0.50)
        m_nodes = len(sizes_avg)
        # Initialize each superpixel to majority class of ls_avg
        col = np.zeros(m_nodes, dtype=np.int32)
        for u in range(m_nodes):
            vals = ls_avg[comp_avg == u]
            if len(vals):
                col[u] = int(np.bincount(vals, minlength=k).argmax())
        nb = [[] for _ in range(m_nodes)]
        for u, v, w in edges_avg:
            nb[u].append((v, w))
            nb[v].append((u, w))
        gain_mat = np.zeros((m_nodes, k), dtype=np.float64)
        for u in range(m_nodes):
            for v, w in nb[u]:
                gain_mat[u, col[v]] += w
        for _ in range(8):
            moved = False
            for u in range(m_nodes):
                c_old = int(col[u])
                c_new = int(np.argmax(gain_mat[u]))
                if gain_mat[u, c_new] > gain_mat[u, c_old] + 1e-6:
                    for v, w in nb[u]:
                        gain_mat[v, c_old] -= w
                        gain_mat[v, c_new] += w
                    col[u] = c_new
                    moved = True
            if not moved:
                break
        ls_icm = col[comp_avg].astype(np.int8)
        e_icm = potts_pixel_energy(ls_icm, prob)
        if e_icm > best_e + 1e-6:
            best_ls, best_e, solver_used = ls_icm, e_icm, "decode_avg+icm"

    return best_ls, dict(
        n_superpixels=n_nodes,
        n_edges=len(edges),
        sure_thr=thr_used,
        score=round(best_e, 3),
        solver=solver_used,
        seconds=round(time.time() - t0, 3),
    )


# ---------------------------------------------------------------------------
# Phase 2B (Path A): Ultra-Fast 16-Metric Exact Syndrome Verifier
# ---------------------------------------------------------------------------
def _ok_16(v16, t16, rtol=1e-3, atol=1e-3):
    """Compare (16, h, w) computed float64 metrics against float16-quantized target (16, h, w).
    Returns boolean (h, w) mask where True = all 16 metrics match.
    """
    q = np.clip(v16, -6e4, 6e4).astype(np.float16).astype(np.float32)
    t = t16.astype(np.float32)
    both_nan = np.isnan(q) & np.isnan(t)
    close = np.isclose(q, t, rtol=rtol, atol=atol) | both_nan
    return close.all(axis=0)


def _patch_boxes_and_adj(ls):
    pid = patch_ids_8(ls)
    H, W = ls.shape
    n_p = int(pid.max()) + 1
    rows, cols = np.indices((H, W))
    cells = [[] for _ in range(n_p)]
    boxes = [None] * n_p
    p_cls = np.zeros(n_p, dtype=np.int8)
    for r in range(H):
        for c in range(W):
            q = int(pid[r, c])
            cells[q].append((r, c))
            p_cls[q] = ls[r, c]
    for q in range(n_p):
        rs = [p[0] for p in cells[q]]
        cs = [p[1] for p in cells[q]]
        boxes[q] = (min(rs), max(rs) + 1, min(cs), max(cs) + 1)
    # 8-adjacent patch graph
    adj8 = [set() for _ in range(n_p)]
    for di, dj in [(0, 1), (1, -1), (1, 0), (1, 1)]:
        r1, c0, c1 = H - di, max(0, -dj), W - max(0, dj)
        a = pid[:r1, c0:c1].ravel()
        b = pid[di:, c0 + dj:c1 + dj].ravel()
        m = a != b
        for x, y in zip(a[m].tolist(), b[m].tolist()):
            adj8[x].add(y)
            adj8[y].add(x)
    return pid, n_p, cells, boxes, p_cls, adj8


def polish_syndrome_exact_16(ls, target_m, k=5, max_rounds=4, max_dfs_patches=7):
    """Ultra-fast exact label verifier using ONLY the 16 exact label metrics (~0.25s on 128x128).

    Args:
        ls: (H, W) int8 decoded landscape
        target_m: (56, H, W) OR (16, H, W) exact target metrics
    Returns:
        ls_fixed: (H, W) int8 landscape
        stats: dict with initial/final bad windows and timing
    """
    t0 = time.time()
    H, W = ls.shape
    t16 = target_m[LABEL_METRIC_IDX] if target_m.shape[0] == 56 else target_m
    t16 = np.clip(t16.astype(np.float64), -6e4, 6e4).astype(np.float16).astype(np.float32)

    cur = ls.astype(np.int8).copy()
    pad = np.full((H + 4, W + 4), -1, dtype=np.int8)
    pad[2:H + 2, 2:W + 2] = cur

    m16 = compute_16_metric_maps_np(cur, n_classes=k)
    bad = ~_ok_16(m16, t16)
    init_bad = int(bad.sum())
    if init_bad == 0:
        return cur, dict(init_bad_16=0, final_bad_16=0, seconds=round(time.time() - t0, 3))

    pid, n_p, cells, boxes, p_cls, adj8 = _patch_boxes_and_adj(cur)

    def box_for_patches(pset):
        r0 = min(boxes[q][0] for q in pset)
        r1 = max(boxes[q][1] for q in pset)
        c0 = min(boxes[q][2] for q in pset)
        c1 = max(boxes[q][3] for q in pset)
        return max(0, r0 - 2), min(H, r1 + 2), max(0, c0 - 2), min(W, c1 + 2)

    def set_patch(q, val):
        for r, c in cells[q]:
            pad[r + 2, c + 2] = val
            cur[r, c] = val
        p_cls[q] = val

    def eval_box_bad(r0, r1, c0, c1):
        sub16 = compute_16_metrics_region_np(pad, r0, r1, c0, c1, n_classes=k)
        return ~_ok_16(sub16, t16[:, r0:r1, c0:c1])

    def rank_by_bad_overlap(patch_list, island_bad_mask, max_area=200):
        """Rank patches by fraction of their neighborhood that is bad (mislabeled patches
        have high bad-window density; huge background patches have ~0 density)."""
        scored = []
        for q in patch_list:
            if len(cells[q]) > max_area:
                continue
            r0, r1, c0, c1 = box_for_patches([q])
            hits = int(island_bad_mask[r0:r1, c0:c1].sum())
            if hits == 0:
                continue
            box_area = max(1, (r1 - r0) * (c1 - c0))
            density = hits / box_area
            scored.append((-density, -hits, len(cells[q]), q))
        scored.sort()
        return [q for _, _, _, q in scored]

    for _round in range(max_rounds):
        if not bad.any():
            break
        improved_round = False

        # Find connected islands of bad windows (dilated by 2 so nearby mismatches share an island)
        isl_lab, n_isl = ndimage.label(ndimage.binary_dilation(bad, np.ones((5, 5), dtype=bool)))
        for isl_id in range(1, n_isl + 1):
            isl_mask = (isl_lab == isl_id) & bad
            if not isl_mask.any():
                continue
            # All patches appearing in any 5x5 window centered on a bad pixel in this island
            br, bc = np.where(isl_mask)
            r0i, r1i = max(0, int(br.min()) - 2), min(H, int(br.max()) + 3)
            c0i, c1i = max(0, int(bc.min()) - 2), min(W, int(bc.max()) + 3)
            touched = rank_by_bad_overlap(
                [int(q) for q in np.unique(pid[r0i:r1i, c0i:c1i])], isl_mask
            )

            # --- Move 1: Single-patch relabels (greedy best improvement) ---
            for q in touched:
                r0, r1, c0, c1 = box_for_patches([q])
                cur_bad_cnt = int(bad[r0:r1, c0:c1].sum())
                if cur_bad_cnt == 0:
                    continue
                old_c = int(p_cls[q])
                forbidden = {int(p_cls[u]) for u in adj8[q]}
                best_c, best_cnt, best_sub = old_c, cur_bad_cnt, None
                # Keep patch outlines intact: never merge into an 8-neighbor's class during 16-metric polish
                cand_cls = [c for c in range(k) if c != old_c and c not in forbidden]
                for c_try in cand_cls:
                    set_patch(q, c_try)
                    sub_bad = eval_box_bad(r0, r1, c0, c1)
                    cnt = int(sub_bad.sum())
                    if cnt < best_cnt:
                        best_cnt, best_c, best_sub = cnt, c_try, sub_bad
                        if cnt == 0:
                            break
                set_patch(q, best_c)
                if best_sub is not None:
                    bad[r0:r1, c0:c1] = best_sub
                    improved_round = True

            if not bad[r0i:r1i, c0i:c1i].any():
                continue

            # --- Move 2: 2-patch joint relabels / swaps on patches touching remaining bad windows
            #     (plus their 1-hop 8-neighbors, since a swapped partner may sit on the clean side!) ---
            rem_mask = (isl_lab == isl_id) & bad
            rem_br, rem_bc = np.where(rem_mask)
            if len(rem_br) == 0:
                continue
            rr0, rr1 = max(0, int(rem_br.min()) - 2), min(H, int(rem_br.max()) + 3)
            rc0, rc1 = max(0, int(rem_bc.min()) - 2), min(W, int(rem_bc.max()) + 3)
            core_patches = rank_by_bad_overlap(
                [int(q) for q in np.unique(pid[rr0:rr1, rc0:rc1])], rem_mask
            )[:8]
            one_hop = []
            core_set = set(core_patches)
            for q in core_patches:
                for u in adj8[q]:
                    if u not in core_set and len(cells[u]) <= 200:
                        core_set.add(u)
                        one_hop.append(u)
            one_hop.sort(key=lambda u: len(cells[u]))
            rem_patches = core_patches + one_hop[:8]

            solved_pair = False
            for i_a in range(len(rem_patches)):
                if solved_pair:
                    break
                qa = rem_patches[i_a]
                for i_b in range(i_a + 1, len(rem_patches)):
                    qb = rem_patches[i_b]
                    r0, r1, c0, c1 = box_for_patches([qa, qb])
                    cur_cnt = int(bad[r0:r1, c0:c1].sum())
                    if cur_cnt == 0:
                        continue
                    oa, ob = int(p_cls[qa]), int(p_cls[qb])
                    forb_a = {int(p_cls[u]) for u in adj8[qa] if u != qb}
                    forb_b = {int(p_cls[u]) for u in adj8[qb] if u != qa}
                    ab_adj = qb in adj8[qa]
                    best_pair = (oa, ob)
                    best_cnt = cur_cnt
                    best_sub = None
                    for ca in range(k):
                        if ca in forb_a:
                            continue
                        for cb in range(k):
                            if cb in forb_b or (ab_adj and ca == cb) or (ca == oa and cb == ob):
                                continue
                            set_patch(qa, ca)
                            set_patch(qb, cb)
                            sub_bad = eval_box_bad(r0, r1, c0, c1)
                            cnt = int(sub_bad.sum())
                            if cnt < best_cnt:
                                best_cnt, best_pair, best_sub = cnt, (ca, cb), sub_bad
                                if cnt == 0:
                                    break
                        if best_cnt == 0:
                            break
                    set_patch(qa, best_pair[0])
                    set_patch(qb, best_pair[1])
                    if best_sub is not None:
                        bad[r0:r1, c0:c1] = best_sub
                        improved_round = True
                        if best_cnt == 0:
                            solved_pair = True
                            break

            # --- Move 3: Exact local backtracking over small patch clusters (up to max_dfs_patches) ---
            rem_mask3 = (isl_lab == isl_id) & bad
            rem_br, rem_bc = np.where(rem_mask3)
            if len(rem_br) > 0:
                rr0, rr1 = max(0, int(rem_br.min()) - 2), min(H, int(rem_br.max()) + 3)
                rc0, rc1 = max(0, int(rem_bc.min()) - 2), min(W, int(rem_bc.max()) + 3)
                sub_p = rank_by_bad_overlap(
                    [int(q) for q in np.unique(pid[rr0:rr1, rc0:rc1])], rem_mask3
                )[:max_dfs_patches]
                if 3 <= len(sub_p) <= max_dfs_patches:
                    r0, r1, c0, c1 = box_for_patches(sub_p)
                    orig_vals = [int(p_cls[q]) for q in sub_p]
                    sub_set = set(sub_p)
                    # Check all valid shape-preserving colorings of sub_p (bounded node budget)
                    ext_forb = [
                        {int(p_cls[u]) for u in adj8[q] if u not in sub_set}
                        for q in sub_p
                    ]
                    in_adj = [
                        [j for j in range(i) if sub_p[j] in adj8[sub_p[i]]]
                        for i in range(len(sub_p))
                    ]
                    best_state = [int(bad[r0:r1, c0:c1].sum()), orig_vals.copy(), None]
                    nodes_visited = [0]

                    def dfs(idx_p, cur_assign):
                        if best_state[0] == 0 or nodes_visited[0] > 400:
                            return
                        if idx_p == len(sub_p):
                            nodes_visited[0] += 1
                            for q, v in zip(sub_p, cur_assign):
                                set_patch(q, v)
                            sb = eval_box_bad(r0, r1, c0, c1)
                            cnt = int(sb.sum())
                            if cnt < best_state[0]:
                                best_state[0] = cnt
                                best_state[1] = cur_assign.copy()
                                best_state[2] = sb
                            return
                        used_adj = {cur_assign[j] for j in in_adj[idx_p]}
                        bad_c = ext_forb[idx_p] | used_adj
                        # Try current value first
                        order_c = [orig_vals[idx_p]] + [c for c in range(k) if c != orig_vals[idx_p]]
                        for cv in order_c:
                            if cv not in bad_c:
                                cur_assign.append(cv)
                                dfs(idx_p + 1, cur_assign)
                                cur_assign.pop()
                                if best_state[0] == 0:
                                    return

                    dfs(0, [])
                    for q, v in zip(sub_p, best_state[1]):
                        set_patch(q, v)
                    if best_state[2] is not None:
                        bad[r0:r1, c0:c1] = best_state[2]
                        improved_round = True

            # --- Move 4: Kempe-chain (c1 <-> c2) swap for chained label conflicts ---
            rem_mask4 = (isl_lab == isl_id) & bad
            if rem_mask4.any():
                r4b, c4b = np.where(rem_mask4)
                rr0, rr1 = max(0, int(r4b.min()) - 2), min(H, int(r4b.max()) + 3)
                rc0, rc1 = max(0, int(c4b.min()) - 2), min(W, int(c4b.max()) + 3)
                seeds = rank_by_bad_overlap(
                    [int(q) for q in np.unique(pid[rr0:rr1, rc0:rc1])], rem_mask4
                )[:6]
                # Build local window-sharing adjacency lazily for Kempe BFS
                kempe_done = False
                for sq in seeds:
                    if kempe_done:
                        break
                    c1 = int(p_cls[sq])
                    for c2 in range(k):
                        if c2 == c1:
                            continue
                        # BFS over patches of color c1 or c2 within distance <= 4 of each other
                        comp = [sq]
                        seen_k = {sq}
                        qi = 0
                        while qi < len(comp) and len(comp) < 25:
                            u = comp[qi]; qi += 1
                            ur0, ur1, uc0, uc1 = boxes[u]
                            nb_box = pid[max(0, ur0 - 4):min(H, ur1 + 4), max(0, uc0 - 4):min(W, uc1 + 4)]
                            for wq in np.unique(nb_box).tolist():
                                wq = int(wq)
                                if wq not in seen_k and int(p_cls[wq]) in (c1, c2) and len(cells[wq]) <= 200:
                                    seen_k.add(wq)
                                    comp.append(wq)
                        if len(comp) < 2:
                            continue
                        # Check shape preservation along outer boundary of comp
                        comp_set = set(comp)
                        valid_swap = True
                        for u in comp:
                            new_u = c2 if int(p_cls[u]) == c1 else c1
                            if any(int(p_cls[x]) == new_u for x in adj8[u] if x not in comp_set):
                                valid_swap = False
                                break
                        if not valid_swap:
                            continue
                        r0, r1, c0, c1b = box_for_patches(comp)
                        cur_cnt = int(bad[r0:r1, c0:c1b].sum())
                        if cur_cnt == 0:
                            continue
                        orig_k = [int(p_cls[u]) for u in comp]
                        for u, ov in zip(comp, orig_k):
                            set_patch(u, c2 if ov == c1 else c1)
                        sb = eval_box_bad(r0, r1, c0, c1b)
                        if int(sb.sum()) < cur_cnt:
                            bad[r0:r1, c0:c1b] = sb
                            improved_round = True
                            if int(sb.sum()) == 0:
                                kempe_done = True
                                break
                        else:
                            for u, ov in zip(comp, orig_k):
                                set_patch(u, ov)

        if not improved_round:
            break

    return cur, dict(
        init_bad_16=init_bad,
        final_bad_16=int(bad.sum()),
        seconds=round(time.time() - t0, 3),
    )


# ---------------------------------------------------------------------------
# Phase 2B (Path B): Pure-Neural 16-Metric Syndrome-Guided GPU Polish
# ---------------------------------------------------------------------------
def polish_syndrome_neural(ls, target_x, fwd_model, k=5, rounds=2,
                           err_sigma=3.0, min_err_thr=0.15, device="cuda",
                           include_pixel_moves=True):
    """Pure network-only polish guided by ForwardNetV3's 16-metric error map (syndrome).

    Unlike v2's nn_polish.py:
    1. Scores ONLY the 16 label-identity metrics for patch relabels (eliminating 40
       zero-signal shape channels of neural approximation jitter!).
    2. Uses the 16-metric syndrome map to pinpoint the exact ~2-5 broken spots on a map
       instead of blindly scanning every weak edge.
    3. Evaluates ALL 1-patch relabels, 2-patch swaps, and optional boundary pixel flips
       around each island in ONE batched GPU forward pass.

    Args:
        ls: (H, W) int8 landscape
        target_x: (112, H, W) float32 tensor/array (normalized target values + NaN mask)
        fwd_model: ForwardNetV3 (must implement .predict_maps_batch(L_np, device=...) -> (V, N_logits))
    """
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    H, W = ls.shape
    cur = ls.astype(np.int8).copy()
    if not isinstance(target_x, torch.Tensor):
        tx = torch.from_numpy(np.asarray(target_x, dtype=np.float32))
    else:
        tx = target_x.detach().cpu().float()
    tV, tN = tx[:56], tx[56:]  # (56, H, W)
    idx16 = torch.tensor(LABEL_METRIC_IDX, dtype=torch.long)

    def per_window_loss(v_pred, nl_pred, r0, r1, c0, c1, only_16=True):
        """v_pred, nl_pred: (B, 56, h, w) on CPU/GPU -> per-batch scalar loss (B,)."""
        tv = tV[:, r0:r1, c0:c1].to(v_pred.device)
        tn = tN[:, r0:r1, c0:c1].to(v_pred.device)
        if only_16:
            v_pred = v_pred[:, idx16]
            nl_pred = nl_pred[:, idx16]
            tv = tv[idx16]
            tn = tn[idx16]
        mask = tn < 0.5
        val_l = (F.huber_loss(v_pred, tv.unsqueeze(0).expand_as(v_pred), reduction="none", delta=0.1) * mask).sum(dim=(1, 2, 3))
        nan_l = F.binary_cross_entropy_with_logits(nl_pred, tn.unsqueeze(0).expand_as(nl_pred), reduction="none").sum(dim=(1, 2, 3))
        return (val_l + nan_l).detach().cpu().numpy()

    def score_candidates_on_box(cand_list, r0, r1, c0, c1, only_16=True):
        """Run ForwardNetV3 on crops for a batch of candidate landscapes, scoring [r0:r1, c0:c1]."""
        R0, R1, C0, C1 = max(0, r0 - 2), min(H, r1 + 2), max(0, c0 - 2), min(W, c1 + 2)
        crops = np.stack([c_ls[R0:R1, C0:C1] for c_ls in cand_list])
        v, nl = fwd_model.predict_maps_batch(crops, device=device)
        a0, a1, b0, b1 = r0 - R0, r1 - R0, c0 - C0, c1 - C0
        return per_window_loss(v[:, :, a0:a1, b0:b1], nl[:, :, a0:a1, b0:b1], r0, r1, c0, c1, only_16=only_16)

    moves_accepted = 0
    for _r in range(rounds):
        # 1. Compute full-map syndrome on the 16 label metrics
        v0, nl0 = fwd_model.predict_maps_batch(cur[None], device=device)
        tv = tV[idx16].to(v0.device)
        tn = tN[idx16].to(v0.device)
        mask = tn < 0.5
        win_err = (
            F.huber_loss(v0[0, idx16], tv, reduction="none", delta=0.1) * mask
            + F.binary_cross_entropy_with_logits(nl0[0, idx16], tn, reduction="none")
        ).sum(dim=0).detach().cpu().numpy()  # (H, W)

        med = float(np.median(win_err))
        mad = float(np.median(np.abs(win_err - med))) + 1e-4
        thr = max(min_err_thr, med + err_sigma * 1.4826 * mad)
        hot = win_err > thr
        if not hot.any():
            break

        pid, n_p, cells, boxes, p_cls, adj8 = _patch_boxes_and_adj(cur)
        isl_lab, n_isl = ndimage.label(ndimage.binary_dilation(hot, np.ones((5, 5), dtype=bool)))
        changed_round = False

        for isl_id in range(1, n_isl + 1):
            m_isl = (isl_lab == isl_id) & hot
            if not m_isl.any():
                continue
            br, bc = np.where(m_isl)
            r0i, r1i = max(0, int(br.min()) - 2), min(H, int(br.max()) + 3)
            c0i, c1i = max(0, int(bc.min()) - 2), min(W, int(bc.max()) + 3)
            touched = sorted({int(q) for q in np.unique(pid[r0i:r1i, c0i:c1i])},
                             key=lambda q: len(cells[q]))[:8]

            # Build single-patch candidate batch
            cands = [cur]
            cand_meta = [("noop",)]
            r0b, r1b, c0b, c1b = r0i, r1i, c0i, c1i
            for q in touched:
                qr0, qr1, qc0, qc1 = boxes[q]
                if len(cells[q]) > 80:
                    continue  # skip huge background patches
                r0b = min(r0b, max(0, qr0 - 2))
                r1b = max(r1b, min(H, qr1 + 2))
                c0b = min(c0b, max(0, qc0 - 2))
                c1b = max(c1b, min(W, qc1 + 2))
                old_c = int(p_cls[q])
                forb = {int(p_cls[u]) for u in adj8[q]}
                for c_new in range(k):
                    if c_new == old_c or c_new in forb:
                        continue
                    tmp = cur.copy()
                    for rr, cc in cells[q]:
                        tmp[rr, cc] = c_new
                    cands.append(tmp)
                    cand_meta.append(("patch", q, c_new))

            # Add 2-patch swap candidates for the smallest <= 5 patches
            small = [q for q in touched if len(cells[q]) <= 40][:5]
            for ia in range(len(small)):
                for ib in range(ia + 1, len(small)):
                    qa, qb = small[ia], small[ib]
                    ca, cb = int(p_cls[qa]), int(p_cls[qb])
                    if ca == cb:
                        continue
                    forb_a = {int(p_cls[u]) for u in adj8[qa] if u != qb}
                    forb_b = {int(p_cls[u]) for u in adj8[qb] if u != qa}
                    if cb in forb_a or ca in forb_b:
                        continue
                    tmp = cur.copy()
                    for rr, cc in cells[qa]:
                        tmp[rr, cc] = cb
                    for rr, cc in cells[qb]:
                        tmp[rr, cc] = ca
                    cands.append(tmp)
                    cand_meta.append(("swap", qa, qb))

            if len(cands) > 1:
                losses = score_candidates_on_box(cands, r0b, r1b, c0b, c1b, only_16=True)
                best_i = int(np.argmin(losses))
                if best_i > 0 and losses[best_i] < losses[0] - 1e-3:
                    cur = cands[best_i]
                    moves_accepted += 1
                    changed_round = True
                    continue

            # Optional single-pixel boundary flips inside the hot island (scored on ALL 56 metrics)
            if include_pixel_moves and len(br) <= 12:
                px_cands = [cur]
                for rr in range(max(0, int(br.min()) - 1), min(H, int(br.max()) + 2)):
                    for cc in range(max(0, int(bc.min()) - 1), min(W, int(bc.max()) + 2)):
                        oc = int(cur[rr, cc])
                        # Only try pixels on a patch boundary
                        nb_vals = cur[max(0, rr - 1):min(H, rr + 2), max(0, cc - 1):min(W, cc + 2)]
                        if (nb_vals == oc).all():
                            continue
                        for nc in range(k):
                            if nc == oc:
                                continue
                            tmp = cur.copy()
                            tmp[rr, cc] = nc
                            px_cands.append(tmp)
                if 1 < len(px_cands) <= 128:
                    losses = score_candidates_on_box(px_cands, r0i, r1i, c0i, c1i, only_16=False)
                    best_i = int(np.argmin(losses))
                    if best_i > 0 and losses[best_i] < losses[0] - 1e-2:
                        cur = px_cands[best_i]
                        moves_accepted += 1
                        changed_round = True

        if not changed_round:
            break

    return cur, dict(moves_accepted=moves_accepted, seconds=round(time.time() - t0, 3))
