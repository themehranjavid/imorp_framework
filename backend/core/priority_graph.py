"""
Module 2: Priority Graph Manager
Constructs and manages the partial-order Priority Graph (A -> B means A precedes B)
from categorical (High/Medium/Low) or numeric priority values, or explicit pairwise edges.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple
import networkx as nx

from .requirements_manager import RequirementsManager


class PriorityGraphManager:
    """Manages initial priority partial orders as a directed acyclic graph (DAG)."""

    def __init__(self, req_ids: Iterable[str]) -> None:
        self.graph = nx.DiGraph()
        for rid in req_ids:
            self.graph.add_node(rid)

    @classmethod
    def from_requirements(
        cls,
        manager: RequirementsManager,
        use_level_difference_weight: bool = False,
    ) -> "PriorityGraphManager":
        """Build priority partial order: if priority(A) > priority(B), add edge A -> B."""
        pgm = cls(manager.ids())
        reqs = manager.all()
        scored: List[Tuple[str, float]] = []
        for r in reqs:
            val = r.numeric_priority()
            if val is not None:
                scored.append((r.req_id, val))
        for i in range(len(scored)):
            id_a, p_a = scored[i]
            for j in range(i + 1, len(scored)):
                id_b, p_b = scored[j]
                if p_a > p_b:
                    w = (p_a - p_b) if use_level_difference_weight else 1.0
                    pgm.add_priority_relation(id_a, id_b, weight=w)
                elif p_b > p_a:
                    w = (p_b - p_a) if use_level_difference_weight else 1.0
                    pgm.add_priority_relation(id_b, id_a, weight=w)
        return pgm

    def add_priority_relation(self, higher_id: str, lower_id: str, weight: float = 1.0) -> None:
        if higher_id == lower_id:
            raise ValueError(f"Self-loop priority relation not allowed on '{higher_id}'.")
        if higher_id not in self.graph or lower_id not in self.graph:
            raise KeyError(f"Unknown requirement in priority edge ({higher_id} -> {lower_id}).")
        if weight <= 0:
            raise ValueError("Edge weight must be strictly positive.")
        self.graph.add_edge(higher_id, lower_id, weight=float(weight))

    def remove_priority_relation(self, higher_id: str, lower_id: str) -> None:
        if self.graph.has_edge(higher_id, lower_id):
            self.graph.remove_edge(higher_id, lower_id)

    def detect_cycles(self) -> List[List[str]]:
        return list(nx.simple_cycles(self.graph))

    def transitive_closure(self) -> nx.DiGraph:
        """
        Compute transitive closure ord* while preserving direct edge weights
        and assigning weight 1.0 (or min path weight) to transitive edges.
        """
        tc = nx.transitive_closure(self.graph)
        for u, v in tc.edges():
            if self.graph.has_edge(u, v):
                tc[u][v]["weight"] = self.graph[u][v].get("weight", 1.0)
            else:
                tc[u][v]["weight"] = 1.0
        return tc

    def edge_list(self) -> List[Dict[str, object]]:
        return [
            {"source": u, "target": v, "weight": d.get("weight", 1.0)}
            for u, v, d in self.graph.edges(data=True)
        ]
