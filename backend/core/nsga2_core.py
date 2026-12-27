"""
Module 7: Independent NSGA-II Engine (Deb et al., 2002)
Exact implementation of:
  - Pareto Dominance (strict multi-objective minimization + constrained dominance for hard constraints)
  - Fast Non-Dominated Sorting (O(M N^2))
  - Crowding Distance assignment
  - Binary Tournament Selection (crowded comparison operator <_n)
  - Elitist Environmental Selection (R_t = P_t U Q_t -> P_{t+1})
  - Multiple Stopping Criteria (max generations, max evaluations, Pareto stagnation,
    min Hypervolume delta, time budget, human query budget)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import time
import numpy as np

from .disagreement import MultiObjectiveEvaluator
from .population import HardConstraintRepairer, PopulationGenerator
from .mutation import MutationEngine, MutationType


@dataclass
class Individual:
    """Represents a candidate requirements prioritization solution in NSGA-II."""
    chromosome: np.ndarray
    objectives: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    raw_objectives: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    hard_violations: int = 0
    rank: int = 0
    crowding_distance: float = 0.0
    dominated_solutions: List[int] = field(default_factory=list)
    domination_count: int = 0

    def clone(self) -> "Individual":
        return Individual(
            chromosome=self.chromosome.copy(),
            objectives=self.objectives,
            raw_objectives=self.raw_objectives,
            hard_violations=self.hard_violations,
            rank=self.rank,
            crowding_distance=self.crowding_distance,
        )


def dominates(ind_a: Individual, ind_b: Individual, eps: float = 1e-12) -> bool:
    """
    Constrained Pareto Dominance (Deb et al., 2002):
    1. A feasible solution (hard_violations == 0) always dominates an infeasible one.
    2. Between two infeasible solutions, fewer hard_violations dominates.
    3. Between two feasible solutions, standard Pareto minimization dominance:
       f_m(a) <= f_m(b) for all m, and strictly < for at least one m.
    """
    if ind_a.hard_violations != ind_b.hard_violations:
        return ind_a.hard_violations < ind_b.hard_violations

    a = ind_a.objectives
    b = ind_b.objectives
    strictly_better = False
    for va, vb in zip(a, b):
        if va > vb + eps:
            return False
        if va < vb - eps:
            strictly_better = True
    return strictly_better


def fast_non_dominated_sort(population: List[Individual]) -> List[List[int]]:
    """
    Exact Fast Non-Dominated Sorting algorithm (Deb et al., 2002).
    Populates `dominated_solutions`, `domination_count`, and 1-indexed `rank` on every individual.
    Returns list of fronts, each a list of indices into `population`.
    """
    n = len(population)
    if n == 0:
        return []

    for ind in population:
        ind.dominated_solutions = []
        ind.domination_count = 0
        ind.rank = 0

    first_front: List[int] = []
    for p in range(n):
        ind_p = population[p]
        for q in range(p + 1, n):
            ind_q = population[q]
            if dominates(ind_p, ind_q):
                ind_p.dominated_solutions.append(q)
                ind_q.domination_count += 1
            elif dominates(ind_q, ind_p):
                ind_q.dominated_solutions.append(p)
                ind_p.domination_count += 1

    for p in range(n):
        if population[p].domination_count == 0:
            population[p].rank = 1
            first_front.append(p)

    fronts: List[List[int]] = [first_front]
    rank_idx = 0
    while rank_idx < len(fronts) and fronts[rank_idx]:
        next_front: List[int] = []
        for p in fronts[rank_idx]:
            for q in population[p].dominated_solutions:
                population[q].domination_count -= 1
                if population[q].domination_count == 0:
                    population[q].rank = rank_idx + 2
                    next_front.append(q)
        rank_idx += 1
        if next_front:
            fronts.append(next_front)

    return fronts


def assign_crowding_distance(population: List[Individual], front_indices: List[int]) -> None:
    """
    Exact Crowding Distance calculation (Deb et al., 2002) for a single Pareto front.
    """
    l = len(front_indices)
    if l == 0:
        return
    for idx in front_indices:
        population[idx].crowding_distance = 0.0
    if l <= 2:
        for idx in front_indices:
            population[idx].crowding_distance = float("inf")
        return

    n_obj = len(population[front_indices[0]].objectives)
    for m in range(n_obj):
        sorted_front = sorted(front_indices, key=lambda idx: population[idx].objectives[m])
        population[sorted_front[0]].crowding_distance = float("inf")
        population[sorted_front[-1]].crowding_distance = float("inf")
        f_min = population[sorted_front[0]].objectives[m]
        f_max = population[sorted_front[-1]].objectives[m]
        denom = f_max - f_min
        if denom <= 1e-12:
            continue
        for i in range(1, l - 1):
            if np.isinf(population[sorted_front[i]].crowding_distance):
                continue
            prev_val = population[sorted_front[i - 1]].objectives[m]
            next_val = population[sorted_front[i + 1]].objectives[m]
            population[sorted_front[i]].crowding_distance += (next_val - prev_val) / denom


def crowded_comparison_better(ind_a: Individual, ind_b: Individual) -> bool:
    """
    Deb's Crowded Comparison Operator (<_n):
    ind_a is better than ind_b if rank(a) < rank(b), or equal rank and crowding_distance(a) > crowding_distance(b).
    """
    if ind_a.rank != ind_b.rank:
        return ind_a.rank < ind_b.rank
    return ind_a.crowding_distance > ind_b.crowding_distance


def select_best_k_pareto(candidates: List[Individual], k: int, deduplicate: bool = True) -> List[Individual]:
    """
    Multi-objective Pareto Rank + Crowding Distance selection of the best `k` individuals.
    Used BOTH by NSGA-II Environmental Selection AND by Multi-Objective Deep Crossover
    offspring selection (preserving multi-objective nature without scalarizing).
    """
    if not candidates:
        return []

    pool = candidates
    if deduplicate:
        seen = set()
        unique_pool: List[Individual] = []
        duplicates: List[Individual] = []
        for ind in candidates:
            key = ind.chromosome.tobytes()
            if key not in seen:
                seen.add(key)
                unique_pool.append(ind)
            else:
                duplicates.append(ind)
        pool = unique_pool if len(unique_pool) >= k else (unique_pool + duplicates)

    fronts = fast_non_dominated_sort(pool)
    selected: List[Individual] = []
    for front in fronts:
        assign_crowding_distance(pool, front)
        if len(selected) + len(front) <= k:
            selected.extend(pool[i] for i in front)
        else:
            needed = k - len(selected)
            sorted_front = sorted(front, key=lambda idx: pool[idx].crowding_distance, reverse=True)
            selected.extend(pool[i] for i in sorted_front[:needed])
            break
    return selected


def binary_tournament_select(population: List[Individual], rng: np.random.Generator) -> Individual:
    """Binary tournament selection using Pareto rank and crowding distance."""
    n = len(population)
    i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
    if n > 1:
        while j == i:
            j = int(rng.integers(0, n))
    a, b = population[i], population[j]
    if crowded_comparison_better(a, b):
        return a
    if crowded_comparison_better(b, a):
        return b
    return a if rng.random() < 0.5 else b


@dataclass
class NSGA2Config:
    pop_size: int = 50
    max_generations: int = 100
    max_evaluations: Optional[int] = None
    crossover_prob: float = 0.9
    mutation_prob: float = 0.2
    initialization: str = "constraint_aware"  # "random" or "constraint_aware"
    base_crossover: str = "ox"  # "ox" or "tonella"
    deep_crossover_scheme: str = "standard"  # "standard", "in_breadth", "in_depth", "mbd_fl_fa", "mbd_fl_fl", "mbd_fhl_fa"
    deep_nc: int = 4  # NC: children per level (for In-Breadth and MBD schemes)
    deep_nl: int = 3  # NL: number of levels (for In-Depth and MBD schemes)
    mutation_type: str = "hybrid"
    stagnation_generations: Optional[int] = None
    min_hv_delta: Optional[float] = None
    max_time_seconds: Optional[float] = None
    human_query_budget: int = 0
    interactive_interval: int = 10
    interactive_eval_step: Optional[int] = None
    queries_per_round: int = 2
    seed: int = 42


@dataclass
class GenerationTelemetry:
    generation: int
    evaluations: int
    pop_size: int
    n_non_dominated: int
    hypervolume: float
    best_f1: float
    best_f2: float
    best_f3: float
    diversity: float
    feasibility_rate: float
    human_comparisons: int
    elapsed_seconds: float
