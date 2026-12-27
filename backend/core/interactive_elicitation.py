"""
Module 11: Interactive Elicitation Engine
Implements smart human preference elicitation from the current Pareto front F_1:
  - Triggers ONLY when useful (stagnation, low HV gain, or scheduled interactive checkpoint
    with unresolved Pareto ambiguity) rather than every generation.
  - Excludes pairs already asked, pairs transitively implied by prior human preferences,
    and pairs whose order is already fixed by Hard Dependencies.
  - Scores candidate pairs (i, j) across solutions in F_1 using:
      1. Pairwise Ordering Disagreement: D(i,j) = 1 - |p_ij - p_ji| = 2 * min(p_ij, p_ji)
      2. Pairwise Shannon Entropy:       H(i,j) = -p_ij log2(p_ij) - p_ji log2(p_ji)
      3. Expected Information Gain:      IG(i,j) = H(i,j) * (1 + topological_leverage)
         where topological_leverage rewards pairs that sit near ambiguous clusters in F_1
         and have high transitive impact across the front.
  - Supports both real human callbacks (UI/API) and a reproducible SimulatedOracle
    for controlled empirical benchmarking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import networkx as nx
import numpy as np

from .human_preference import HumanPreferenceManager, PreferenceDecision
from .nsga2_core import Individual


@dataclass
class PairCandidate:
    req_a: str
    req_b: str
    idx_a: int
    idx_b: int
    p_a_before_b: float
    p_b_before_a: float
    ordering_disagreement: float
    entropy: float
    information_gain: float
    score: float


class SimulatedHumanOracle:
    """
    Deterministic/reproducible oracle backed by a ground-truth preference ranking
    (and optional controlled human error/indifference rate) for scientific benchmarking.
    """

    def __init__(
        self,
        ground_truth_order: Sequence[str],
        error_rate: float = 0.0,
        indifference_rate: float = 0.0,
        seed: int = 123,
    ) -> None:
        self.rank = {rid: idx for idx, rid in enumerate(ground_truth_order)}
        self.error_rate = error_rate
        self.indifference_rate = indifference_rate
        self.rng = np.random.default_rng(seed)

    def query(self, req_a: str, req_b: str) -> Tuple[PreferenceDecision, float]:
        if self.indifference_rate > 0 and self.rng.random() < self.indifference_rate:
            return PreferenceDecision.INSUFFICIENT_INFO, 1.0
        a_wins = self.rank[req_a] < self.rank[req_b]
        if self.error_rate > 0 and self.rng.random() < self.error_rate:
            a_wins = not a_wins
        dec = PreferenceDecision.A_BEFORE_B if a_wins else PreferenceDecision.B_BEFORE_A
        return dec, 1.0


class InteractiveElicitationEngine:
    """Selects the most informative requirement pairs from the Pareto front for human comparison."""

    def __init__(
        self,
        idx_to_id: List[str],
        hard_dep_graph: nx.DiGraph,
        human_manager: HumanPreferenceManager,
        criterion: str = "information_gain",  # "disagreement", "entropy", "information_gain", "random"
    ) -> None:
        self.idx_to_id = idx_to_id
        self.id_to_idx = {rid: i for i, rid in enumerate(idx_to_id)}
        self.n_reqs = len(idx_to_id)
        self.human_manager = human_manager
        self.criterion = criterion

        # Precompute hard transitive closure so we never ask about hard-fixed pairs
        self.hard_tc = nx.transitive_closure(hard_dep_graph)
        self.hard_fixed_pairs = set()
        for u, v in self.hard_tc.edges():
            if u in self.id_to_idx and v in self.id_to_idx:
                a, b = self.id_to_idx[u], self.id_to_idx[v]
                self.hard_fixed_pairs.add((min(a, b), max(a, b)))

    def should_elicit(
        self,
        generation: int,
        interval: int,
        hv_history: List[float],
        remaining_budget: int,
        pareto_front: List[Individual],
        stagnation_window: int = 5,
        hv_tol: float = 1e-4,
    ) -> bool:
        """
        Decide whether human elicitation should be triggered at this generation:
        - Never if budget exhausted or front has < 2 distinct solutions.
        - Triggers when HV has stagnated over `stagnation_window` generations OR at scheduled interval.
        """
        if remaining_budget <= 0 or len(pareto_front) < 2:
            return False
        if generation <= 0:
            return False

        # Trigger on scheduled checkpoint
        if interval > 0 and generation % interval == 0:
            return True

        # Trigger early if HV stagnated
        if len(hv_history) >= stagnation_window + 1:
            recent_gain = hv_history[-1] - hv_history[-1 - stagnation_window]
            if recent_gain <= hv_tol and (generation % max(2, stagnation_window) == 0):
                return True
        return False

    def rank_candidate_pairs(
        self,
        pareto_front: List[Individual],
        top_k: int = 5,
        rng: Optional[np.random.Generator] = None,
    ) -> List[PairCandidate]:
        """
        Analyze pairwise ordering ambiguity across all solutions in the current Pareto front F_1.
        Returns up to `top_k` highest-value unasked, non-implied pairs.
        """
        if len(pareto_front) < 2:
            return []

        # Deduplicate chromosomes in F_1 so identical solutions do not bias proportions
        unique_chroms: List[np.ndarray] = []
        seen = set()
        for ind in pareto_front:
            key = ind.chromosome.tobytes()
            if key not in seen:
                seen.add(key)
                unique_chroms.append(ind.chromosome)

        k_sols = len(unique_chroms)
        if k_sols < 2:
            return []

        n = self.n_reqs
        # Build position matrix (k_sols, n)
        pos_mat = np.empty((k_sols, n), dtype=np.int32)
        for s_idx, chrom in enumerate(unique_chroms):
            pos_mat[s_idx, chrom] = np.arange(n, dtype=np.int32)

        # Also check rank variance per requirement (uncertainty leverage)
        pos_std = np.std(pos_mat, axis=0) / max(1.0, float(n))

        # Precompute current human transitive closure once
        human_tc = self.human_manager.transitive_closure()
        candidates: List[PairCandidate] = []

        for i in range(n):
            rid_i = self.idx_to_id[i]
            pi = pos_mat[:, i]
            for j in range(i + 1, n):
                if (i, j) in self.hard_fixed_pairs:
                    continue
                rid_j = self.idx_to_id[j]
                if self.human_manager.has_been_asked(rid_i, rid_j):
                    continue
                if human_tc.has_edge(rid_i, rid_j) or human_tc.has_edge(rid_j, rid_i):
                    continue

                # Fraction of Pareto solutions placing i before j
                p_ij = float(np.mean(pi < pos_mat[:, j]))
                p_ji = 1.0 - p_ij

                # Skip pairs with unanimous agreement across Pareto front (no ambiguity to resolve)
                if p_ij <= 0.0 or p_ij >= 1.0:
                    continue

                disagreement = 1.0 - abs(p_ij - p_ji)  # in (0, 1], max 1.0 at 50/50 split
                entropy = -(p_ij * math.log2(p_ij) + p_ji * math.log2(p_ji))  # in (0, 1]

                # Expected Information Gain: entropy weighted by position spread & early-rank importance
                avg_pos_norm = 1.0 - (float(np.mean(pi) + np.mean(pos_mat[:, j])) / (2.0 * max(1, n - 1)))
                leverage = 0.5 * (float(pos_std[i] + pos_std[j])) + 0.5 * avg_pos_norm
                info_gain = entropy * (1.0 + leverage)

                if self.criterion == "disagreement":
                    score = disagreement
                elif self.criterion == "entropy":
                    score = entropy
                elif self.criterion == "information_gain":
                    score = info_gain
                elif self.criterion == "random":
                    score = float(rng.random()) if rng is not None else float(np.random.random())
                else:
                    raise ValueError(f"Unknown elicitation criterion: {self.criterion}")

                candidates.append(
                    PairCandidate(
                        req_a=rid_i,
                        req_b=rid_j,
                        idx_a=i,
                        idx_b=j,
                        p_a_before_b=p_ij,
                        p_b_before_a=p_ji,
                        ordering_disagreement=disagreement,
                        entropy=entropy,
                        information_gain=info_gain,
                        score=score,
                    )
                )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]

    def elicit_batch(
        self,
        pareto_front: List[Individual],
        n_queries: int,
        oracle_fn: Callable[[str, str], Tuple[PreferenceDecision, float]],
        rng: Optional[np.random.Generator] = None,
    ) -> List[Dict[str, object]]:
        """
        Iteratively select and query up to `n_queries` pairs (re-checking transitive implication
        after each answer so redundant questions are NEVER asked).
        """
        results: List[Dict[str, object]] = []
        for _ in range(n_queries):
            cands = self.rank_candidate_pairs(pareto_front, top_k=1, rng=rng)
            if not cands:
                break
            top = cands[0]
            decision, confidence = oracle_fn(top.req_a, top.req_b)
            rec_info = self.human_manager.record_comparison(
                req_a=top.req_a,
                req_b=top.req_b,
                decision=decision,
                confidence=confidence,
            )
            results.append({
                "pair": (top.req_a, top.req_b),
                "entropy": top.entropy,
                "disagreement": top.ordering_disagreement,
                "information_gain": top.information_gain,
                "decision": decision.value,
                "has_conflict": rec_info["has_conflict"],
            })
        return results
