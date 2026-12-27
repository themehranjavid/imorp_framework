"""
Module 5: Disagreement Calculator (Tonella et al., 2013)
Implements exact partial-order disagreement:
    Dis(ord1, ord2) = { (p, q) in ord1* | (q, p) in ord2* }
where ord* denotes the transitive closure of the ordering relation.
Supports unweighted, weighted, normalized, and fast NumPy-vectorized evaluation
against total orders (chromosomes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple
import networkx as nx
import numpy as np


@dataclass
class CompiledOrderGraph:
    """Pre-compiled vectorized representation of a transitive-closed partial order for O(E) evaluation."""
    src_idx: np.ndarray
    dst_idx: np.ndarray
    weights: np.ndarray
    total_weight: float
    edge_count: int

    @classmethod
    def from_digraph(cls, graph: nx.DiGraph, id_to_idx: Dict[str, int], weighted: bool = True) -> "CompiledOrderGraph":
        tc = nx.transitive_closure(graph)
        tc.remove_edges_from(nx.selfloop_edges(tc))
        srcs: List[int] = []
        dsts: List[int] = []
        wts: List[float] = []
        for u, v in tc.edges():
            if u in id_to_idx and v in id_to_idx:
                srcs.append(id_to_idx[u])
                dsts.append(id_to_idx[v])
                if weighted and graph.has_edge(u, v):
                    wts.append(float(graph[u][v].get("weight", 1.0)))
                else:
                    wts.append(1.0)
        src_arr = np.asarray(srcs, dtype=np.int32)
        dst_arr = np.asarray(dsts, dtype=np.int32)
        wt_arr = np.asarray(wts, dtype=np.float64)
        return cls(
            src_idx=src_arr,
            dst_idx=dst_arr,
            weights=wt_arr,
            total_weight=float(wt_arr.sum()) if len(wt_arr) > 0 else 0.0,
            edge_count=len(srcs),
        )


class DisagreementCalculator:
    """Exact Tonella (2013) disagreement calculator for partial and total orders."""

    @staticmethod
    def total_order_to_digraph(order: Sequence[str]) -> nx.DiGraph:
        """Convert a total order (chromosome) [r1, r2, ..., rn] into its transitive-closed DAG."""
        g = nx.DiGraph()
        g.add_nodes_from(order)
        n = len(order)
        for i in range(n):
            for j in range(i + 1, n):
                g.add_edge(order[i], order[j], weight=1.0)
        return g

    @staticmethod
    def partial_orders_disagreement_set(ord1: nx.DiGraph, ord2: nx.DiGraph) -> Set[Tuple[str, str]]:
        """
        Exact set definition from Tonella, Susi, Palma (2013):
            Dis(ord1, ord2) = { (p, q) in ord1* | (q, p) in ord2* }
        """
        tc1 = nx.transitive_closure(ord1)
        tc1.remove_edges_from(nx.selfloop_edges(tc1))
        tc2 = nx.transitive_closure(ord2)
        tc2.remove_edges_from(nx.selfloop_edges(tc2))

        edges2 = set(tc2.edges())
        dis_set: Set[Tuple[str, str]] = set()
        for p, q in tc1.edges():
            if (q, p) in edges2:
                dis_set.add((p, q))
        return dis_set

    @classmethod
    def partial_orders_disagreement(
        cls,
        ord1: nx.DiGraph,
        ord2: nx.DiGraph,
        weighted: bool = False,
        normalized: bool = False,
    ) -> float:
        """Compute unweighted, weighted, or normalized disagreement between two partial orders."""
        tc1 = nx.transitive_closure(ord1)
        tc1.remove_edges_from(nx.selfloop_edges(tc1))
        tc2 = nx.transitive_closure(ord2)
        tc2.remove_edges_from(nx.selfloop_edges(tc2))

        if tc2.number_of_edges() == 0:
            return 0.0

        edges1 = set(tc1.edges())
        raw = 0.0
        total_w = 0.0
        for u, v in tc2.edges():
            w = float(ord2[u][v].get("weight", 1.0)) if (weighted and ord2.has_edge(u, v)) else 1.0
            total_w += w
            if (v, u) in edges1:
                raw += w

        if normalized:
            return raw / total_w if total_w > 0.0 else 0.0
        return raw

    @staticmethod
    def fast_chromosome_disagreement(
        chromosome_idx: np.ndarray,
        compiled: CompiledOrderGraph,
        normalized: bool = True,
    ) -> Tuple[float, float]:
        """
        Exact vectorized computation of disagreement between total order `chromosome_idx`
        (an integer permutation of 0..n-1) and a compiled transitive-closed partial order.
        Returns (raw_disagreement, normalized_disagreement).
        """
        if compiled.edge_count == 0:
            return 0.0, 0.0
        n = len(chromosome_idx)
        pos = np.empty(n, dtype=np.int32)
        pos[chromosome_idx] = np.arange(n, dtype=np.int32)
        violated = pos[compiled.src_idx] > pos[compiled.dst_idx]
        raw = float(compiled.weights[violated].sum())
        norm = raw / compiled.total_weight if (normalized and compiled.total_weight > 0.0) else raw
        return raw, norm


class MultiObjectiveEvaluator:
    """
    Evaluates a chromosome independently on the 3 primary objectives:
      f1: Priority Disagreement (normalized & raw)
      f2: Soft Dependency Disagreement (normalized & raw)
      f3: Human Preference Disagreement (normalized & raw)
    Hard dependencies are strictly enforced via topological repair and verified separately.
    Optional objectives (e.g., cumulative effort-weighted priority or business value alignment)
    are ONLY enabled when explicitly requested AND valid data exist for all requirements.
    """

    def __init__(
        self,
        id_to_idx: Dict[str, int],
        priority_graph: nx.DiGraph,
        soft_dep_graph: nx.DiGraph,
        human_pref_graph: nx.DiGraph,
        hard_dep_graph: nx.DiGraph,
        weighted: bool = True,
        normalize: bool = True,
        objective_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.id_to_idx = id_to_idx
        self.n_reqs = len(id_to_idx)
        self.weighted = weighted
        self.normalize = normalize
        self.objective_weights = objective_weights
        self.evaluation_count = 0

        self.compiled_priority = CompiledOrderGraph.from_digraph(priority_graph, id_to_idx, weighted=weighted)
        self.compiled_soft_dep = CompiledOrderGraph.from_digraph(soft_dep_graph, id_to_idx, weighted=weighted)
        self.compiled_human = CompiledOrderGraph.from_digraph(human_pref_graph, id_to_idx, weighted=weighted)
        self.compiled_hard = CompiledOrderGraph.from_digraph(hard_dep_graph, id_to_idx, weighted=False)

    def refresh_human_preferences(self, human_pref_graph: nx.DiGraph) -> None:
        """Dynamically update compiled human preference graph during interactive runs."""
        self.compiled_human = CompiledOrderGraph.from_digraph(human_pref_graph, self.id_to_idx, weighted=self.weighted)

    def reset_counter(self) -> None:
        self.evaluation_count = 0

    def evaluate(self, chromosome_idx: np.ndarray) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], int]:
        """
        Evaluate chromosome on (f1, f2, f3).
        Returns:
          - objectives: (f1, f2, f3) used for Pareto dominance (normalized if normalize=True)
          - raw_disagreements: (raw_f1, raw_f2, raw_f3)
          - hard_violations: integer count of violated hard dependencies (must be 0 for feasible solutions)
        """
        self.evaluation_count += 1
        n = self.n_reqs
        pos = np.empty(n, dtype=np.int32)
        pos[chromosome_idx] = np.arange(n, dtype=np.int32)

        def _eval(comp: CompiledOrderGraph, w_mult: float) -> Tuple[float, float]:
            if comp.edge_count == 0:
                return 0.0, 0.0
            violated = pos[comp.src_idx] > pos[comp.dst_idx]
            raw = float(comp.weights[violated].sum())
            val = (raw / comp.total_weight) if (self.normalize and comp.total_weight > 0.0) else raw
            return raw, val * w_mult

        r1, f1 = _eval(self.compiled_priority, self.objective_weights[0])
        r2, f2 = _eval(self.compiled_soft_dep, self.objective_weights[1])
        r3, f3 = _eval(self.compiled_human, self.objective_weights[2])

        hard_viol = 0
        if self.compiled_hard.edge_count > 0:
            hard_viol = int(np.sum(pos[self.compiled_hard.src_idx] > pos[self.compiled_hard.dst_idx]))

        return (f1, f2, f3), (r1, r2, r3), hard_viol
