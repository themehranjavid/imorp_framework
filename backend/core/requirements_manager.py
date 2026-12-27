"""
Module 1: Requirements Manager
Manages software requirements with mandatory and strictly optional fields,
CSV/Excel/JSON import & export, and input validation.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl


class PriorityLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


PRIORITY_NUMERIC_MAP: Dict[str, float] = {
    "high": 3.0,
    "بالا": 3.0,
    "medium": 2.0,
    "متوسط": 2.0,
    "low": 1.0,
    "پایین": 1.0,
}


@dataclass
class DependencySpec:
    """Represents a dependency: requirement depends on `target_id` (so target_id -> req_id)."""
    target_id: str
    dep_type: str = "hard"  # "hard" or "soft"
    weight: float = 1.0

    def __post_init__(self) -> None:
        self.dep_type = self.dep_type.strip().lower()
        if self.dep_type not in ("hard", "soft"):
            raise ValueError(f"Invalid dependency type '{self.dep_type}'. Expected 'hard' or 'soft'.")
        if self.weight <= 0:
            raise ValueError(f"Dependency weight must be positive, got {self.weight}.")


@dataclass
class Requirement:
    """Software requirement entity with mandatory and genuinely optional fields."""
    req_id: str
    title: str
    description: str = ""
    priority: Optional[str | float | int] = None  # High/Medium/Low or numeric score
    req_type: str = "Functional"
    estimated_effort: Optional[float] = None
    business_value: Optional[float] = None
    dependencies: List[DependencySpec] = field(default_factory=list)
    stakeholder: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.req_id = str(self.req_id).strip()
        self.title = str(self.title).strip()
        if not self.req_id:
            raise ValueError("Requirement ID cannot be empty.")
        if not self.title:
            raise ValueError(f"Requirement '{self.req_id}' must have a non-empty title.")
        if self.estimated_effort is not None and self.estimated_effort < 0:
            raise ValueError(f"Estimated effort cannot be negative for '{self.req_id}'.")
        if self.business_value is not None and self.business_value < 0:
            raise ValueError(f"Business value cannot be negative for '{self.req_id}'.")

    def numeric_priority(self) -> Optional[float]:
        """Convert categorical or numeric priority to a comparable float score."""
        if self.priority is None or self.priority == "":
            return None
        if isinstance(self.priority, (int, float)):
            return float(self.priority)
        key = str(self.priority).strip().lower()
        if key in PRIORITY_NUMERIC_MAP:
            return PRIORITY_NUMERIC_MAP[key]
        try:
            return float(key)
        except ValueError as exc:
            raise ValueError(f"Unrecognized priority value '{self.priority}' for '{self.req_id}'.") from exc

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class RequirementsManager:
    """Central registry and I/O manager for requirements of a project."""

    def __init__(self, project_name: str = "Default Project", data_source: str = "real") -> None:
        if data_source not in ("real", "synthetic"):
            raise ValueError("data_source must be 'real' or 'synthetic'.")
        self.project_name = project_name
        self.data_source = data_source
        self._requirements: Dict[str, Requirement] = {}
        self._order: List[str] = []

    def add(self, req: Requirement) -> None:
        if req.req_id in self._requirements:
            raise ValueError(f"Duplicate requirement ID: '{req.req_id}'.")
        self._requirements[req.req_id] = req
        self._order.append(req.req_id)

    def update(self, req: Requirement) -> None:
        if req.req_id not in self._requirements:
            raise KeyError(f"Requirement '{req.req_id}' not found.")
        self._requirements[req.req_id] = req

    def remove(self, req_id: str) -> None:
        if req_id not in self._requirements:
            raise KeyError(f"Requirement '{req_id}' not found.")
        del self._requirements[req_id]
        self._order.remove(req_id)
        for r in self._requirements.values():
            r.dependencies = [d for d in r.dependencies if d.target_id != req_id]

    def get(self, req_id: str) -> Requirement:
        if req_id not in self._requirements:
            raise KeyError(f"Requirement '{req_id}' not found.")
        return self._requirements[req_id]

    def all(self) -> List[Requirement]:
        return [self._requirements[rid] for rid in self._order]

    def ids(self) -> List[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def index_maps(self) -> Tuple[Dict[str, int], List[str]]:
        id_to_idx = {rid: idx for idx, rid in enumerate(self._order)}
        return id_to_idx, list(self._order)

    def validate_references(self) -> List[str]:
        """Validate that all dependency targets exist and no self-dependencies occur."""
        errors: List[str] = []
        valid_ids = set(self._requirements.keys())
        for req in self.all():
            for dep in req.dependencies:
                if dep.target_id == req.req_id:
                    errors.append(f"Self-dependency detected on requirement '{req.req_id}'.")
                elif dep.target_id not in valid_ids:
                    errors.append(
                        f"Requirement '{req.req_id}' depends on unknown target '{dep.target_id}'."
                    )
        return errors

    def search(self, query: str = "", req_type: Optional[str] = None, priority: Optional[str] = None) -> List[Requirement]:
        q = query.strip().lower()
        results = []
        for r in self.all():
            if q and q not in r.req_id.lower() and q not in r.title.lower() and q not in r.description.lower():
                continue
            if req_type and r.req_type.lower() != req_type.lower():
                continue
            if priority and str(r.priority).lower() != priority.lower():
                continue
            results.append(r)
        return results

    @staticmethod
    def _parse_dependencies_str(raw: Any) -> List[DependencySpec]:
        if raw is None or str(raw).strip() == "":
            return []
        specs: List[DependencySpec] = []
        for token in str(raw).split(";"):
            token = token.strip()
            if not token:
                continue
            parts = [p.strip() for p in token.split(":")]
            target = parts[0]
            dep_type = parts[1] if len(parts) > 1 and parts[1] else "hard"
            weight = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
            specs.append(DependencySpec(target_id=target, dep_type=dep_type, weight=weight))
        return specs

    @staticmethod
    def _format_dependencies_str(deps: List[DependencySpec]) -> str:
        return "; ".join(f"{d.target_id}:{d.dep_type}:{d.weight}" for d in deps)

    @staticmethod
    def _opt_float(val: Any) -> Optional[float]:
        if val is None or str(val).strip() == "":
            return None
        return float(val)

    @classmethod
    def from_csv(cls, path: str | Path, project_name: str = "Imported CSV", data_source: str = "real") -> "RequirementsManager":
        mgr = cls(project_name=project_name, data_source=data_source)
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                norm = {k.strip().lower(): v for k, v in row.items() if k is not None}
                req = Requirement(
                    req_id=norm.get("req_id") or norm.get("requirement id") or norm.get("id") or "",
                    title=norm.get("title") or "",
                    description=norm.get("description") or "",
                    priority=norm.get("priority") if norm.get("priority") not in (None, "") else None,
                    req_type=norm.get("type") or norm.get("req_type") or "Functional",
                    estimated_effort=cls._opt_float(norm.get("estimated_effort") or norm.get("estimated effort")),
                    business_value=cls._opt_float(norm.get("business_value") or norm.get("business value")),
                    dependencies=cls._parse_dependencies_str(norm.get("dependencies")),
                    stakeholder=norm.get("stakeholder") or None,
                    metadata=json.loads(norm["metadata"]) if norm.get("metadata") else {},
                )
                mgr.add(req)
        return mgr

    def to_csv(self, path: str | Path) -> None:
        fieldnames = [
            "req_id", "title", "description", "priority", "req_type",
            "estimated_effort", "business_value", "dependencies", "stakeholder", "metadata",
        ]
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.all():
                writer.writerow({
                    "req_id": r.req_id,
                    "title": r.title,
                    "description": r.description,
                    "priority": "" if r.priority is None else r.priority,
                    "req_type": r.req_type,
                    "estimated_effort": "" if r.estimated_effort is None else r.estimated_effort,
                    "business_value": "" if r.business_value is None else r.business_value,
                    "dependencies": self._format_dependencies_str(r.dependencies),
                    "stakeholder": "" if r.stakeholder is None else r.stakeholder,
                    "metadata": json.dumps(r.metadata, ensure_ascii=False) if r.metadata else "",
                })

    @classmethod
    def from_excel(cls, path: str | Path, project_name: str = "Imported Excel", data_source: str = "real") -> "RequirementsManager":
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            raise ValueError("Excel file is empty.")
        headers = [str(h).strip().lower() if h is not None else "" for h in rows[0]]
        mgr = cls(project_name=project_name, data_source=data_source)
        for vals in rows[1:]:
            if all(v is None or str(v).strip() == "" for v in vals):
                continue
            norm = dict(zip(headers, vals))
            req = Requirement(
                req_id=str(norm.get("req_id") or norm.get("requirement id") or norm.get("id") or ""),
                title=str(norm.get("title") or ""),
                description=str(norm.get("description") or ""),
                priority=norm.get("priority") if norm.get("priority") not in (None, "") else None,
                req_type=str(norm.get("type") or norm.get("req_type") or "Functional"),
                estimated_effort=cls._opt_float(norm.get("estimated_effort") or norm.get("estimated effort")),
                business_value=cls._opt_float(norm.get("business_value") or norm.get("business value")),
                dependencies=cls._parse_dependencies_str(norm.get("dependencies")),
                stakeholder=str(norm.get("stakeholder")) if norm.get("stakeholder") else None,
                metadata=json.loads(norm["metadata"]) if norm.get("metadata") else {},
            )
            mgr.add(req)
        return mgr

    def to_excel(self, path: str | Path) -> None:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Requirements"
        headers = [
            "req_id", "title", "description", "priority", "req_type",
            "estimated_effort", "business_value", "dependencies", "stakeholder", "metadata",
        ]
        ws.append(headers)
        for r in self.all():
            ws.append([
                r.req_id, r.title, r.description, r.priority, r.req_type,
                r.estimated_effort, r.business_value,
                self._format_dependencies_str(r.dependencies),
                r.stakeholder,
                json.dumps(r.metadata, ensure_ascii=False) if r.metadata else "",
            ])
        wb.save(path)

    def to_json(self, path: str | Path) -> None:
        payload = {
            "project_name": self.project_name,
            "data_source": self.data_source,
            "requirements": [r.to_dict() for r in self.all()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> "RequirementsManager":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        mgr = cls(
            project_name=payload.get("project_name", "JSON Project"),
            data_source=payload.get("data_source", "real"),
        )
        for rd in payload["requirements"]:
            deps = [DependencySpec(**d) for d in rd.get("dependencies", [])]
            rd_copy = dict(rd)
            rd_copy["dependencies"] = deps
            mgr.add(Requirement(**rd_copy))
        return mgr
