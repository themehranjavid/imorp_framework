"""
Module 6: Population Generator & Hard-Dependency Topological Repair
Provides:
  - Chromosome validation (exact permutation of 0..n-1)
  - Deterministic/order-preserving topological repair (Kahn's algorithm with priority queue
    keyed by original chromosome position) so that EVERY solution strictly satisfies
    all Hard Dependencies with minimal perturbation to the chromosome's relative order.
  - Random Initialization (with hard-dependency repair)
  - Constraint-Aware Initialization (guided by Priority + Hard/Soft Dependency DAGs)
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np


class HardConstraintRepairer:
    """
    Repairs any permutation chromosome to strictly satisfy all hard dependencies (u -> v
    implies pos(u) < pos(v)) using position-keyed Kahn topological sorting.
    If the chromosome is already feasible, it is returned unchanged.
    """

    def __init__(self, n_reqs: int, hard_graph: nx.DiGraph, id_to_idx: Dict[str, int]) -> None:
        self.n_reqs = n_reqs
        self.adj: List[List[int]] = [[] for _ in range(n_reqs)]
        self.in_degree_base = np.zeros(n_reqs, dtype=np.int32)
        self.has_hard_edges = False

        for u, v in hard_graph.edges():
            if u in id_to_idx and v in id_to_idx:
                ui, vi = id_to_idx[u], id_to_idx[v]
                self.adj[ui].append(vi)
                self.in_degree_base[vi] += 1
                self.has_hard_edges = True

    def is_valid_permutation(self, chrom: np.ndarray) -> bool:
        if len(chrom) != self.n_reqs:
            return False
        seen = np.zeros(self.n_reqs, dtype=np.bool_)
        for g in chrom:
            gi = int(g)
            if gi < 0 or gi >= self.n_reqs or seen[gi]:
                return False
            seen[gi] = True
        return True

    def is_feasible(self, chrom: np.ndarray) -> bool:
        if not self.has_hard_edges:
            return True
        pos = np.empty(self.n_reqs, dtype=np.int32)
        pos[chrom] = np.arange(self.n_reqs, dtype=np.int32)
        for u in range(self.n_reqs):
            pu = pos[u]
            for v in self.adj[u]:
                if pu > pos[v]:
                    return False
        return True

    def repair(self, chrom: np.ndarray) -> np.ndarray:
        """
        Repair permutation in O((V + E) log V) while preserving original relative order
        as closely as possible using a min-heap ordered by current gene index.
        """
        if not self.has_hard_edges:
            return chrom.copy()
        if self.is_feasible(chrom):
            return chrom.copy()

        pos = np.empty(self.n_reqs, dtype=np.int32)
        pos[chrom] = np.arange(self.n_reqs, dtype=np.int32)

        in_deg = self.in_degree_base.copy()
        heap: List[Tuple[int, int]] = []
        for node in range(self.n_reqs):
            if in_deg[node] == 0:
                heapq.heappush(heap, (int(pos[node]), node))

        repaired = np.empty(self.n_reqs, dtype=np.int32)
        out_idx = 0
        while heap:
            _, u = heapq.heappop(heap)
            repaired[out_idx] = u
            out_idx += 1
            for v in self.adj[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    heapq.heappush(heap, (int(pos[v]), v))

        if out_idx != self.n_reqs:
            raise RuntimeError("Topological repair failed: cycle exists in hard dependency graph.")
        return repaired


class PopulationGenerator:
    """Generates initial populations via Random or Constraint-Aware initialization."""

    def __init__(
        self,
        n_reqs: int,
        id_to_idx: Dict[str, int],
        priority_graph: nx.DiGraph,
        hard_dep_graph: nx.DiGraph,
        soft_dep_graph: nx.DiGraph,
        repairer: HardConstraintRepairer,
    ) -> None:
        self.n_reqs = n_reqs
        self.id_to_idx = id_to_idx
        self.repairer = repairer

        # Precompute heuristic urgency scores from priority & soft dependency graphs
        self.priority_score = np.zeros(n_reqs, dtype=np.float64)
        for u, v in priority_graph.edges():
            if u in id_to_idx and v in id_to_idx:
                self.priority_score[id_to_idx[u]] += 1.0
                self.priority_score[id_to_idx[v]] -= 1.0

        self.soft_dep_score = np.zeros(n_reqs, dtype=np.float64)
        for u, v in soft_dep_graph.edges():
            if u in id_to_idx and v in id_to_idx:
                self.soft_dep_score[id_to_idx[u]] += 1.0
                self.soft_dep_score[id_to_idx[v]] -= 1.0

        self.hard_dep_score = np.zeros(n_reqs, dtype=np.float64)
        for u, v in hard_dep_graph.edges():
            if u in id_to_idx and v in id_to_idx:
                self.hard_dep_score[id_to_idx[u]] += 1.0
                self.hard_dep_score[id_to_idx[v]] -= 1.0

    def generate_random(self, pop_size: int, rng: np.random.Generator) -> List[np.ndarray]:
        """Random permutations repaired to satisfy all hard dependencies."""
        pop: List[np.ndarray] = []
        base = np.arange(self.n_reqs, dtype=np.int32)
        for _ in range(pop_size):
            perm = rng.permutation(base)
            pop.append(self.repairer.repair(perm))
        return pop

    def generate_constraint_aware(
        self,
        pop_size: int,
        rng: np.random.Generator,
        random_fraction: float = 0.25,
    ) -> List[np.ndarray]:
        """
        Constraint-aware initialization combining:
          - Priority-biased topological orderings (noisy score sorting + repair)
          - Soft-dependency-biased topological orderings
          - Balanced hybrid orderings (varying alpha in [0, 1])
          - Purely random feasible permutations (`random_fraction`) for diversity
        """
        pop: List[np.ndarray] = []
        n_random = max(1, int(round(pop_size * random_fraction)))
        n_guided = pop_size - n_random

        p_std = float(np.std(self.priority_score)) + 1e-6
        s_std = float(np.std(self.soft_dep_score)) + 1e-6
        p_norm = self.priority_score / p_std
        s_norm = self.soft_dep_score / s_std

        for i in range(n_guided):
            alpha = i / max(1, n_guided - 1)  # spans [0, 1] across priority vs. soft dep trade-off
            noise_scale = float(rng.uniform(0.15, 1.25))
            combined = alpha * p_norm + (1.0 - alpha) * s_norm + rng.normal(0.0, noise_scale, size=self.n_reqs)
            perm = np.argsort(-combined).astype(np.int32)
            pop.append(self.repairer.repair(perm))

        pop.extend(self.generate_random(n_random, rng))
        return pop
