"""
Module 13: Statistical Evaluation Engine (Section 12.3)
Computes descriptive statistics (Mean, Std, Median, Best, Worst) across independent runs
and performs non-parametric hypothesis testing appropriate for stochastic metaheuristics:
  - Friedman omnibus test across k >= 3 paired algorithms (same seeds) + average Friedman ranks
  - Pairwise Wilcoxon signed-rank tests (paired by seed) with Holm-Bonferroni p-value correction
  - Vargha-Delaney A12 non-parametric effect size (magnitude: negligible/small/medium/large)
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from scipy import stats


def vargha_delaney_a12(x: np.ndarray, y: np.ndarray, higher_is_better: bool = True) -> Tuple[float, str]:
    """Compute Vargha-Delaney A12 effect size comparing sample x against sample y."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if not higher_is_better:
        a, b = -a, -b
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0.5, "negligible"
    # Count wins + 0.5 * ties
    diff = a[:, None] - b[None, :]
    a12 = float(np.sum(diff > 1e-12) + 0.5 * np.sum(np.abs(diff) <= 1e-12)) / float(m * n)
    dist = abs(a12 - 0.5)
    if dist < 0.06:
        mag = "negligible"
    elif dist < 0.14:
        mag = "small"
    elif dist < 0.21:
        mag = "medium"
    else:
        mag = "large"
    return a12, mag


def summarize_metric(
    runs: List[Dict[str, object]],
    metric: str,
    higher_is_better: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Aggregate Mean, Std, Median, Best, Worst per algorithm across seeds."""
    grouped: Dict[str, List[float]] = {}
    for r in runs:
        alg = str(r["algorithm"])
        val = float(r[metric])
        grouped.setdefault(alg, []).append(val)

    summary: Dict[str, Dict[str, float]] = {}
    for alg, vals in grouped.items():
        arr = np.asarray(vals, dtype=np.float64)
        summary[alg] = {
            "n": int(len(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
            "best": float(np.max(arr) if higher_is_better else np.min(arr)),
            "worst": float(np.min(arr) if higher_is_better else np.max(arr)),
        }
    return summary


def run_statistical_comparison(
    runs: List[Dict[str, object]],
    metric: str = "hypervolume",
    higher_is_better: bool = True,
    control_algorithm: str | None = None,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Perform Friedman test + average ranks + pairwise Wilcoxon signed-rank tests (Holm-corrected)
    against `control_algorithm` (defaults to the algorithm with best mean Friedman rank).
    """
    # Build paired matrix: rows = seeds, cols = algorithms
    alg_seed_map: Dict[str, Dict[int, float]] = {}
    for r in runs:
        alg = str(r["algorithm"])
        seed = int(r["seed"])
        alg_seed_map.setdefault(alg, {})[seed] = float(r[metric])

    algorithms = list(alg_seed_map.keys())
    common_seeds = sorted(set.intersection(*(set(m.keys()) for m in alg_seed_map.values())))
    if len(common_seeds) < 2:
        raise ValueError("At least 2 common seeds are required for paired statistical tests.")

    matrix = np.asarray([[alg_seed_map[alg][s] for alg in algorithms] for s in common_seeds], dtype=np.float64)

    # Friedman ranks per seed (rank 1 = best)
    rank_mat = np.zeros_like(matrix)
    for row_i in range(matrix.shape[0]):
        vals = -matrix[row_i] if higher_is_better else matrix[row_i]
        rank_mat[row_i] = stats.rankdata(vals, method="average")
    avg_ranks = {alg: float(np.mean(rank_mat[:, idx])) for idx, alg in enumerate(algorithms)}

    # Friedman omnibus test (requires >= 3 algorithms)
    friedman_stat = None
    friedman_p = None
    if len(algorithms) >= 3:
        try:
            stat, p_val = stats.friedmanchisquare(*[matrix[:, i] for i in range(len(algorithms))])
            friedman_stat = float(stat)
            friedman_p = float(p_val)
        except Exception:
            friedman_stat = 0.0
            friedman_p = 1.0

    # Choose control algorithm (best average Friedman rank if not specified)
    ctrl = control_algorithm if (control_algorithm in algorithms) else min(avg_ranks, key=avg_ranks.get)
    ctrl_idx = algorithms.index(ctrl)
    ctrl_vals = matrix[:, ctrl_idx]

    # Pairwise Wilcoxon signed-rank tests vs. control
    pairwise_raw = []
    for idx, alg in enumerate(algorithms):
        if alg == ctrl:
            continue
        other_vals = matrix[:, idx]
        diff = ctrl_vals - other_vals
        if np.all(np.abs(diff) <= 1e-12):
            w_stat, p_raw = 0.0, 1.0
        else:
            try:
                res = stats.wilcoxon(ctrl_vals, other_vals, zero_method="wilcox", alternative="two-sided")
                w_stat, p_raw = float(res.statistic), float(res.pvalue)
            except Exception:
                w_stat, p_raw = 0.0, 1.0
        a12, mag = vargha_delaney_a12(ctrl_vals, other_vals, higher_is_better=higher_is_better)
        pairwise_raw.append({
            "control": ctrl,
            "competitor": alg,
            "wilcoxon_stat": w_stat,
            "p_raw": p_raw,
            "a12_effect_size": a12,
            "effect_magnitude": mag,
            "ctrl_mean": float(np.mean(ctrl_vals)),
            "comp_mean": float(np.mean(other_vals)),
        })

    # Holm-Bonferroni correction
    pairwise_raw.sort(key=lambda d: d["p_raw"])
    m_tests = len(pairwise_raw)
    running_max = 0.0
    for k, item in enumerate(pairwise_raw):
        adj = min(1.0, item["p_raw"] * (m_tests - k))
        running_max = max(running_max, adj)
        item["p_holm"] = running_max
        item["significant"] = bool(running_max < alpha)

    return {
        "metric": metric,
        "higher_is_better": higher_is_better,
        "n_seeds": len(common_seeds),
        "alpha": alpha,
        "descriptive": summarize_metric(runs, metric, higher_is_better=higher_is_better),
        "friedman": {
            "statistic": friedman_stat,
            "p_value": friedman_p,
            "significant": bool(friedman_p is not None and friedman_p < alpha),
            "average_ranks": avg_ranks,
        },
        "control_algorithm": ctrl,
        "wilcoxon_vs_control": pairwise_raw,
    }
