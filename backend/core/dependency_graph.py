"""
Module 3: Dependency Graph Manager
Models technical dependencies between requirements:
If A depends on B for implementation, then B must precede A (edge B -> A).
Supports Hard Dependencies (strict non-violable constraints) and Soft Dependencies
(trade-off objectives), plus strict cycle detection.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple
import networkx as nx

from .requirements_manager import RequirementsManager


class HardDependencyCycleError(ValueError):
    """Raised when a cycle is detected in hard dependencies."""

    def __init__(self, cycles: List[List[str]]) -> None:
        self.cycles = cycles
        cycle_str = "; ".join(" -> ".join(c + [c[0]]) for c in cycles[:5])
        super().__init__(
            f"Hard dependency cycle(s) detected ({len(cycles)} found): {cycle_str}. "
            "Optimization cannot proceed until hard cycles are resolved."
        )


class DependencyGraphManager:
    """Manages Hard and Soft technical dependency DAGs."""

    def __init__(self, req_ids: Iterable[str]) -> None:
        self.hard_graph = nx.DiGraph()
        self.soft_graph = nx.DiGraph()
        for rid in req_ids:
            self.hard_graph.add_node(rid)
            self.soft_graph.add_node(rid)

    @classmethod
    def from_requirements(cls, manager: RequirementsManager, validate_hard_cycles: bool = True) -> "DependencyGraphManager":
        """
        Build dependency graphs from RequirementsManager.
        Semantics: If requirement `req` depends on `dep.target_id`,
        then `dep.target_id` must be implemented BEFORE `req`, so edge is: target_id -> req_id.
        """
        errors = manager.validate_references()
        if errors:
            raise ValueError("Invalid requirement references: " + "; ".join(errors))

        dgm = cls(manager.ids())
        for req in manager.all():
            for dep in req.dependencies:
                dgm.add_dependency(
                    dependent_id=req.req_id,
                    prerequisite_id=dep.target_id,
                    dep_type=dep.dep_type,
                    weight=dep.weight,
                )
        if validate_hard_cycles:
            dgm.assert_no_hard_cycles()
        return dgm

    def add_dependency(
        self,
        dependent_id: str,
        prerequisite_id: str,
        dep_type: str = "hard",
        weight: float = 1.0,
    ) -> None:
        """
        Register that `dependent_id` depends on `prerequisite_id`.
        Adds directed precedence edge: prerequisite_id -> dependent_id.
        """
        if dependent_id == prerequisite_id:
            raise ValueError(f"Self-dependency not permitted on '{dependent_id}'.")
        if dependent_id not in self.hard_graph or prerequisite_id not in self.hard_graph:
            raise KeyError(f"Unknown requirement in dependency ({dependent_id} depends on {prerequisite_id}).")
        dep_type = dep_type.strip().lower()
        if dep_type not in ("hard", "soft"):
            raise ValueError("dep_type must be 'hard' or 'soft'.")
        if weight <= 0:
            raise ValueError("Dependency weight must be positive.")

        target_g = self.hard_graph if dep_type == "hard" else self.soft_graph
        target_g.add_edge(prerequisite_id, dependent_id, weight=float(weight), dep_type=dep_type)

    def remove_dependency(self, dependent_id: str, prerequisite_id: str, dep_type: str = "hard") -> None:
        target_g = self.hard_graph if dep_type == "hard" else self.soft_graph
        if target_g.has_edge(prerequisite_id, dependent_id):
            target_g.remove_edge(prerequisite_id, dependent_id)

    def detect_hard_cycles(self) -> List[List[str]]:
        return list(nx.simple_cycles(self.hard_graph))

    def detect_soft_cycles(self) -> List[List[str]]:
        return list(nx.simple_cycles(self.soft_graph))

    def assert_no_hard_cycles(self) -> None:
        cycles = self.detect_hard_cycles()
        if cycles:
            raise HardDependencyCycleError(cycles)

    def hard_transitive_closure(self) -> nx.DiGraph:
        self.assert_no_hard_cycles()
        tc = nx.transitive_closure(self.hard_graph)
        for u, v in tc.edges():
            tc[u][v]["weight"] = self.hard_graph[u][v].get("weight", 1.0) if self.hard_graph.has_edge(u, v) else 1.0
        return tc

    def soft_transitive_closure(self) -> nx.DiGraph:
        """Compute transitive closure of soft dependencies (handling potential soft cycles safely)."""
        tc = nx.transitive_closure(self.soft_graph)
        tc.remove_edges_from(nx.selfloop_edges(tc))
        for u, v in tc.edges():
            tc[u][v]["weight"] = self.soft_graph[u][v].get("weight", 1.0) if self.soft_graph.has_edge(u, v) else 1.0
        return tc

    def is_hard_feasible(self, permutation: List[str]) -> bool:
        """Return True iff every hard dependency u -> v satisfies pos(u) < pos(v)."""
        pos = {rid: idx for idx, rid in enumerate(permutation)}
        for u, v in self.hard_graph.edges():
            if pos[u] > pos[v]:
                return False
        return True

    def count_hard_violations(self, permutation: List[str]) -> int:
        pos = {rid: idx for idx, rid in enumerate(permutation)}
        return sum(1 for u, v in self.hard_graph.edges() if pos[u] > pos[v])

    def edge_list(self) -> Dict[str, List[Dict[str, object]]]:
        return {
            "hard": [
                {"prerequisite": u, "dependent": v, "weight": d.get("weight", 1.0)}
                for u, v, d in self.hard_graph.edges(data=True)
            ],
            "soft": [
                {"prerequisite": u, "dependent": v, "weight": d.get("weight", 1.0)}
                for u, v, d in self.soft_graph.edges(data=True)
            ],
        }
