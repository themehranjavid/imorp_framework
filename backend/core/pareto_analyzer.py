"""
Module 10: Pareto Front Analyzer & Multi-Objective Performance Indicators
Exact implementations of:
  - Exact 3D Hypervolume (HV) via dimension-sweeping 2D staircase integration (fast & exact!)
  - Inverted Generational Distance (IGD) & Pareto-compliant IGD+
  - Spacing Metric (Schott, 1995)
  - Kendall Tau Distance (normalized [0, 1] and raw discordance count)
  - Population Diversity (mean normalized pairwise Kendall Tau distance on sampled/full pop)
  - Feasibility Rate
"""
from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np

from .nsga2_core import Individual, dominates


def extract_non_dominated_points(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Filter an (N, M) array of minimization objectives to unique non-dominated points (vectorized)."""
    if len(points) == 0:
        return np.empty((0, points.shape[1] if points.ndim == 2 else 3), dtype=np.float64)
    pts = np.unique(np.round(points, 12), axis=0)
    n = len(pts)
    if n <= 1:
        return pts
    # Vectorized dominance matrix: dom[j, i] = True iff pts[j] dominates pts[i]
    le = np.all(pts[:, np.newaxis, :] <= pts[np.newaxis, :, :] + eps, axis=2)
    lt = np.any(pts[:, np.newaxis, :] < pts[np.newaxis, :, :] - eps, axis=2)
    is_dom = np.any(le & lt, axis=0)
    return pts[~is_dom]


def _hv_2d(pts_2d: np.ndarray, ref_x: float, ref_y: float) -> float:
    """Exact 2D hypervolume for minimization wrt (ref_x, ref_y)."""
    valid = pts_2d[(pts_2d[:, 0] < ref_x) & (pts_2d[:, 1] < ref_y)]
    if len(valid) == 0:
        return 0.0
    order = np.argsort(valid[:, 0], kind="mergesort")
    sorted_pts = valid[order]
    hv = 0.0
    best_y = ref_y
    for i in range(len(sorted_pts)):
        x, y = float(sorted_pts[i, 0]), float(sorted_pts[i, 1])
        if y < best_y:
            next_x = float(sorted_pts[i + 1, 0]) if i + 1 < len(sorted_pts) else ref_x
            # Wait: standard sweep accumulates strips from best_y down to y across (ref_x - x)
            hv += (ref_x - x) * (best_y - y)
            best_y = y
    return hv


def compute_hypervolume(
    points: Sequence[Tuple[float, ...]] | np.ndarray,
    ref_point: Tuple[float, ...] = (1.1, 1.1, 1.1),
) -> float:
    """
    Exact Hypervolume computation for 2D or 3D minimization objectives.
    For 3D, sweeps along the 3rd objective z in ascending order and integrates
    exact 2D Pareto slices (x, y) between consecutive z levels up to ref_z.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)

    m = pts.shape[1]
    ref = np.asarray(ref_point, dtype=np.float64)
    mask = np.all(pts < ref, axis=1)
    pts = pts[mask]
    if len(pts) == 0:
        return 0.0

    pts = extract_non_dominated_points(pts)
    if len(pts) == 0:
        return 0.0

    if m == 2:
        return _hv_2d(pts, float(ref[0]), float(ref[1]))

    if m == 3:
        # Exact z-slice sweep
        order = np.argsort(pts[:, 2], kind="mergesort")
        pts = pts[order]
        hv = 0.0
        n = len(pts)
        for i in range(n):
            z_curr = float(pts[i, 2])
            z_next = float(pts[i + 1, 2]) if i + 1 < n else float(ref[2])
            dz = z_next - z_curr
            if dz > 1e-15:
                area_2d = _hv_2d(pts[: i + 1, :2], float(ref[0]), float(ref[1]))
                hv += area_2d * dz
        return float(hv)

    raise ValueError(f"Exact Hypervolume currently supports 2D and 3D objectives, got {m}D.")


def compute_igd(front: np.ndarray, reference_front: np.ndarray) -> float:
    """Inverted Generational Distance (IGD) — smaller is better."""
    if len(reference_front) == 0 or len(front) == 0:
        return float("inf")
    f = np.asarray(front, dtype=np.float64)
    r = np.asarray(reference_front, dtype=np.float64)
    # Pairwise Euclidean distance from each ref point to closest point in front
    diff = r[:, np.newaxis, :] - f[np.newaxis, :, :]
    dists = np.linalg.norm(diff, axis=2)
    return float(np.mean(np.min(dists, axis=1)))


def compute_igd_plus(front: np.ndarray, reference_front: np.ndarray) -> float:
    """
    Pareto-compliant IGD+ (Ishibuchi et al., 2015) for minimization:
    d+(r, a) = sqrt(sum_m max(a_m - r_m, 0)^2). Smaller is better.
    """
    if len(reference_front) == 0 or len(front) == 0:
        return float("inf")
    f = np.asarray(front, dtype=np.float64)
    r = np.asarray(reference_front, dtype=np.float64)
    diff = np.maximum(f[np.newaxis, :, :] - r[:, np.newaxis, :], 0.0)
    dists = np.linalg.norm(diff, axis=2)
    return float(np.mean(np.min(dists, axis=1)))


def compute_spacing(front: np.ndarray) -> float:
    """
    Schott's Spacing Metric (1995):
    Standard deviation of L1 nearest-neighbor distances among unique non-dominated points.
    Lower indicates more uniform spacing (0.0 if fewer than 2 unique points).
    """
    f = extract_non_dominated_points(np.asarray(front, dtype=np.float64))
    n = len(f)
    if n < 2:
        return 0.0
    d_min = np.empty(n, dtype=np.float64)
    for i in range(n):
        l1 = np.sum(np.abs(f - f[i]), axis=1)
        l1[i] = np.inf
        d_min[i] = float(np.min(l1))
    d_mean = float(np.mean(d_min))
    return float(np.sqrt(np.mean((d_min - d_mean) ** 2)))


def kendall_tau_distance(perm_a: Sequence[int] | np.ndarray, perm_b: Sequence[int] | np.ndarray, normalized: bool = True) -> float:
    """
    Exact Kendall Tau distance between two permutations of 0..n-1:
    number of discordant pairs (i, j) whose relative order differs between perm_a and perm_b.
    If normalized=True, divides by n*(n-1)/2 to return a value in [0, 1].
    """
    a = np.asarray(perm_a, dtype=np.int32)
    b = np.asarray(perm_b, dtype=np.int32)
    n = len(a)
    if n < 2:
        return 0.0

    pos_b = np.empty(n, dtype=np.int32)
    pos_b[b] = np.arange(n, dtype=np.int32)
    mapped = pos_b[a]

    # Count inversions via Fenwick tree (BIT) in O(n log n)
    bit = np.zeros(n + 1, dtype=np.int32)
    inversions = 0
    for idx, val in enumerate(mapped):
        v = int(val) + 1
        # Query count of elements <= v seen so far
        s = 0
        k = v
        while k > 0:
            s += int(bit[k])
            k -= k & -k
        inversions += idx - s
        # Update BIT at v
        k = v
        while k <= n:
            bit[k] += 1
            k += k & -k

    if normalized:
        return float(inversions) / float(n * (n - 1) / 2.0)
    return float(inversions)


def population_diversity(population: List[Individual], max_sample: int = 16) -> float:
    """Mean normalized pairwise Kendall Tau distance across sampled population (in [0, 1]), vectorized."""
    n = len(population)
    if n < 2:
        return 0.0
    if n > max_sample:
        indices = np.linspace(0, n - 1, max_sample, dtype=int)
        sub = [population[i] for i in indices]
    else:
        sub = population
    m = len(sub)
    n_genes = len(sub[0].chromosome)
    if n_genes < 2:
        return 0.0
    if n_genes <= 60:
        # Ultra-fast exact vectorized pairwise inversion count
        pos = np.empty((m, n_genes), dtype=np.int32)
        ar = np.arange(n_genes, dtype=np.int32)
        for k, ind in enumerate(sub):
            pos[k, ind.chromosome] = ar
        # For each pair of genes (u < v), count fraction of individuals ordering u < v
        iu, iv = np.triu_indices(n_genes, k=1)
        # Matrix of shape (m, n_pairs): True iff u precedes v in individual k
        prec = pos[:, iu] < pos[:, iv]
        # Sum over pairs of (count_true * count_false) equals total pairwise Kendall inversions across all (i < j) individuals!
        c_true = np.sum(prec, axis=0, dtype=np.float64)
        c_false = float(m) - c_true
        total_inversions = float(np.sum(c_true * c_false))
        n_ind_pairs = float(m * (m - 1) / 2.0)
        n_gene_pairs = float(n_genes * (n_genes - 1) / 2.0)
        return total_inversions / (n_ind_pairs * n_gene_pairs)
    total = 0.0
    count = 0
    for i in range(m):
        for j in range(i + 1, m):
            total += kendall_tau_distance(sub[i].chromosome, sub[j].chromosome, normalized=True)
            count += 1
    return total / count if count > 0 else 0.0


def feasibility_rate(population: List[Individual]) -> float:
    if not population:
        return 0.0
    return float(sum(1 for ind in population if ind.hard_violations == 0)) / float(len(population))


def select_knee_solution(pareto_front: List[Individual]) -> Individual:
    """Select the knee-point solution closest to the utopia point (0, 0, 0) in normalized objective space."""
    if not pareto_front:
        raise ValueError("Pareto front is empty.")
    return min(pareto_front, key=lambda ind: sum(x * x for x in ind.objectives))
