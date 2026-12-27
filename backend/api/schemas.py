"""Pydantic v2 request/response schemas for the FastAPI backend."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DependencyIn(BaseModel):
    target_id: str
    dep_type: str = "hard"
    weight: float = 1.0


class RequirementIn(BaseModel):
    req_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = ""
    priority: Optional[str | float | int] = None
    req_type: str = "Functional"
    estimated_effort: Optional[float] = None
    business_value: Optional[float] = None
    dependencies: List[DependencyIn] = Field(default_factory=list)
    stakeholder: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = ""
    data_source: str = "real"


class SyntheticCreate(BaseModel):
    n_reqs: int = Field(20, ge=5, le=200)
    seed: int = 2026
    hard_dep_density: float = Field(0.08, ge=0.0, le=0.4)
    soft_dep_density: float = Field(0.14, ge=0.0, le=0.5)
    conflict_ratio: float = Field(0.45, ge=0.0, le=1.0)


class PreferenceIn(BaseModel):
    req_a: str
    req_b: str
    decision: str  # A_PREFERRED | B_PREFERRED | INSUFFICIENT_INFO
    confidence: float = Field(1.0, gt=0.0, le=1.0)
    notes: str = ""
    allow_overwrite: bool = False


class ConflictResolveIn(BaseModel):
    source: str
    target: str


class OptimizationRequest(BaseModel):
    pop_size: int = Field(30, ge=6, le=300)
    max_generations: int = Field(30, ge=1, le=500)
    max_evaluations: Optional[int] = Field(None, ge=20, le=200000)
    crossover_prob: float = Field(0.9, ge=0.0, le=1.0)
    mutation_prob: float = Field(0.2, ge=0.0, le=1.0)
    initialization: str = "constraint_aware"
    base_crossover: str = "tonella"  # ox | tonella
    deep_crossover_scheme: str = "mbd_fhl_fa"  # standard | in_breadth | in_depth | mbd_fl_fa | mbd_fl_fl | mbd_fhl_fa
    deep_nc: int = Field(4, ge=2, le=12)
    deep_nl: int = Field(3, ge=1, le=6)
    mutation_type: str = "hybrid"
    stagnation_generations: Optional[int] = None
    min_hv_delta: Optional[float] = None
    human_query_budget: int = Field(0, ge=0, le=200)
    elicitation_criterion: str = "information_gain"
    seed: int = 42
