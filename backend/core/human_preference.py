"""
Module 4: Human Preference Manager
Stores pairwise human comparisons as an independent preference graph with timestamps,
decision, confidence, non-repetition tracking, and conflict/cycle detection & resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Iterable, List, Optional, Set, Tuple
import networkx as nx


class PreferenceDecision(str, Enum):
    A_BEFORE_B = "A_PREFERRED"
    B_BEFORE_A = "B_PREFERRED"
    INSUFFICIENT_INFO = "INSUFFICIENT_INFO"


@dataclass
class PreferenceRecord:
    req_a: str
    req_b: str
    decision: PreferenceDecision
    confidence: float = 1.0
    timestamp: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if isinstance(self.decision, str):
            self.decision = PreferenceDecision(self.decision)
        if not (0.0 < self.confidence <= 1.0):
            raise ValueError("Confidence must be in (0.0, 1.0].")


class HumanPreferenceManager:
    """Manages human pairwise preference records and the resulting preference graph."""

    def __init__(self, req_ids: Iterable[str]) -> None:
        self.graph = nx.DiGraph()
        for rid in req_ids:
            self.graph.add_node(rid)
        self.records: List[PreferenceRecord] = []
        self._asked_pairs: Set[Tuple[str, str]] = set()

    @staticmethod
    def _canonical_pair(a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def has_been_asked(self, req_a: str, req_b: str) -> bool:
        return self._canonical_pair(req_a, req_b) in self._asked_pairs

    def is_transitively_implied(self, req_a: str, req_b: str) -> bool:
        """Check whether either A ->* B or B ->* A is already implied in the preference graph."""
        return nx.has_path(self.graph, req_a, req_b) or nx.has_path(self.graph, req_b, req_a)

    def record_comparison(
        self,
        req_a: str,
        req_b: str,
        decision: PreferenceDecision | str,
        confidence: float = 1.0,
        notes: str = "",
        allow_overwrite: bool = False,
    ) -> Dict[str, object]:
        """
        Store a pairwise human judgment.
        Returns metadata including whether adding it introduced any conflict/cycle.
        """
        if req_a == req_b:
            raise ValueError("Cannot compare a requirement with itself.")
        if req_a not in self.graph or req_b not in self.graph:
            raise KeyError(f"Unknown requirement in comparison ({req_a}, {req_b}).")

        pair = self._canonical_pair(req_a, req_b)
        if pair in self._asked_pairs and not allow_overwrite:
            raise ValueError(f"Pair ({req_a}, {req_b}) has already been queried. Set allow_overwrite=True to revise.")

        dec = PreferenceDecision(decision) if isinstance(decision, str) else decision
        rec = PreferenceRecord(req_a=req_a, req_b=req_b, decision=dec, confidence=confidence, notes=notes)
        self.records.append(rec)
        self._asked_pairs.add(pair)

        # Remove opposite edge if overwriting
        if allow_overwrite:
            if self.graph.has_edge(req_a, req_b):
                self.graph.remove_edge(req_a, req_b)
            if self.graph.has_edge(req_b, req_a):
                self.graph.remove_edge(req_b, req_a)

        if dec == PreferenceDecision.A_BEFORE_B:
            self.graph.add_edge(req_a, req_b, weight=float(confidence), timestamp=rec.timestamp)
        elif dec == PreferenceDecision.B_BEFORE_A:
            self.graph.add_edge(req_b, req_a, weight=float(confidence), timestamp=rec.timestamp)
        # If INSUFFICIENT_INFO, no edge is added, but the pair is marked as asked.

        cycles = self.detect_conflicts()
        return {
            "recorded": asdict(rec),
            "has_conflict": len(cycles) > 0,
            "conflicts": cycles,
            "total_comparisons": len(self.records),
        }

    def detect_conflicts(self) -> List[List[str]]:
        """Detect intransitive cycles in human preferences (e.g., A > B > C > A)."""
        return list(nx.simple_cycles(self.graph))

    def resolve_conflict_by_removing_edge(self, source: str, target: str) -> List[List[str]]:
        """Allow the decision maker to retract a conflicting preference edge."""
        if self.graph.has_edge(source, target):
            self.graph.remove_edge(source, target)
        return self.detect_conflicts()

    def transitive_closure(self) -> nx.DiGraph:
        """
        Compute transitive closure of the human preference graph.
        Self-loops (if an unresolved cycle temporarily exists) are excluded from disagreement counting.
        """
        tc = nx.transitive_closure(self.graph)
        tc.remove_edges_from(nx.selfloop_edges(tc))
        for u, v in tc.edges():
            if self.graph.has_edge(u, v):
                tc[u][v]["weight"] = self.graph[u][v].get("weight", 1.0)
            else:
                tc[u][v]["weight"] = 1.0
        return tc

    def total_asked(self) -> int:
        return len(self._asked_pairs)

    def edge_list(self) -> List[Dict[str, object]]:
        return [
            {"preferred": u, "over": v, "confidence": d.get("weight", 1.0), "timestamp": d.get("timestamp", "")}
            for u, v, d in self.graph.edges(data=True)
        ]

    def history(self) -> List[Dict[str, object]]:
        return [
            {
                "req_a": r.req_a,
                "req_b": r.req_b,
                "decision": r.decision.value,
                "confidence": r.confidence,
                "timestamp": r.timestamp,
                "notes": r.notes,
            }
            for r in self.records
        ]
