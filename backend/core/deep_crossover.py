"""
Module 8: Deep Crossover Engine for Permutation Chromosomes
Implements:
  1. Base Permutation Crossover Operators:
     - Tonella Cut-Head/Fill-in-Tail and Cut-Tail/Fill-in-Head (Tonella et al., 2013)
     - Order Crossover (OX) (Davis, 1985)
  2. All Five Deep Crossover Schemes from Derouiche, Elarbi & Bechikh (2025),
     "Deep Crossover Schemes for Genetic Algorithms: Investigations on the Traveling Salesman Problem",
     Swarm and Evolutionary Computation, Vol. 98, Article 102094:
     - Standard (single-level, 2 children)
     - In-Breadth (NL=1, NC>2 children generated from parents; select 2 fittest)
     - In-Depth (NC=2, NL>=2 sequential levels; children of level l become parents of level l+1; return final level)
     - MBD Variant 1: (Fittest Level, Fittest All)   [FL, FA]
     - MBD Variant 2: (Fittest Level, Fittest Last)  [FL, FL]
     - MBD Variant 3: (Fittest Historical Levels, Fittest All) [FHL, FA]

RESEARCH ADAPTATION NOTE (Documented explicitly vs. original TSP paper):
  In Derouiche et al. (2025), "Fittest" selection between levels and at final output is
  performed via scalar TSP tour length minimization. In this multi-objective requirements
  prioritization framework, scalarization is explicitly avoided: "Fittest" selection uses
  NSGA-II's multi-objective Pareto Rank + Crowding Distance (`select_best_k_pareto`) with
  duplicate filtering, and every offspring undergoes Hard-Dependency topological repair
  before objective evaluation.
"""
from __future__ import annotations

from enum import Enum
from typing import Callable, Dict, List, Tuple
import numpy as np

from .disagreement import MultiObjectiveEvaluator
from .population import HardConstraintRepairer
from .nsga2_core import Individual, select_best_k_pareto


class BaseCrossoverType(str, Enum):
    TONELLA = "tonella"
    OX = "ox"


class DeepCrossoverScheme(str, Enum):
    STANDARD = "standard"
    IN_BREADTH = "in_breadth"
    IN_DEPTH = "in_depth"
    MBD_FL_FA = "mbd_fl_fa"      # (Fittest Level, Fittest All)
    MBD_FL_FL = "mbd_fl_fl"      # (Fittest Level, Fittest Last)
    MBD_FHL_FA = "mbd_fhl_fa"    # (Fittest Historical Levels, Fittest All)


def tonella_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tonella et al. (2013) Cut-Head/Fill-in-Tail and Cut-Tail/Fill-in-Head crossover:
    - Child 1 (Cut-Head/Fill-in-Tail): Copy prefix p1[:cut], then fill remaining elements
      in their relative order from p2.
    - Child 2 (Cut-Tail/Fill-in-Head): Copy suffix p2[cut:], then prepend remaining elements
      in their relative order from p1.
    Guarantees exact valid permutations without duplicates or omissions.
    """
    n = len(p1)
    if n < 2:
        return p1.copy(), p2.copy()

    cut = int(rng.integers(1, n))

    # Child 1: Cut-Head from p1, Fill-in-Tail from p2
    head1 = p1[:cut]
    head1_set = set(head1.tolist())
    tail1 = [g for g in p2.tolist() if g not in head1_set]
    c1 = np.concatenate([head1, np.asarray(tail1, dtype=np.int32)])

    # Child 2: Cut-Tail from p2, Fill-in-Head from p1
    tail2 = p2[cut:]
    tail2_set = set(tail2.tolist())
    head2 = [g for g in p1.tolist() if g not in tail2_set]
    c2 = np.concatenate([np.asarray(head2, dtype=np.int32), tail2])

    return c1, c2


def order_crossover_ox(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standard Order Crossover (OX) for permutation chromosomes.
    Copies a random contiguous slice [a, b] from one parent and fills remaining slots
    circularly from the other parent in relative order.
    """
    n = len(p1)
    if n < 2:
        return p1.copy(), p2.copy()

    a, b = sorted(int(x) for x in rng.choice(n, size=2, replace=False))

    def _ox_one(donor: np.ndarray, filler: np.ndarray) -> np.ndarray:
        child = np.full(n, -1, dtype=np.int32)
        child[a : b + 1] = donor[a : b + 1]
        in_slice = set(donor[a : b + 1].tolist())
        # Circular order starting at (b + 1) % n
        filler_seq = [int(filler[(b + 1 + k) % n]) for k in range(n) if int(filler[(b + 1 + k) % n]) not in in_slice]
        idx = 0
        for k in range(n):
            pos = (b + 1 + k) % n
            if child[pos] == -1:
                child[pos] = filler_seq[idx]
                idx += 1
        return child

    return _ox_one(p1, p2), _ox_one(p2, p1)


class DeepCrossoverEngine:
    """
    Multi-stage Deep Crossover Engine integrated with Hard-Dependency Repair
    and Multi-Objective Pareto Selection.
    """

    def __init__(
        self,
        evaluator: MultiObjectiveEvaluator,
        repairer: HardConstraintRepairer,
        base_operator: BaseCrossoverType | str = BaseCrossoverType.OX,
        scheme: DeepCrossoverScheme | str = DeepCrossoverScheme.MBD_FHL_FA,
        nc: int = 4,
        nl: int = 3,
    ) -> None:
        self.evaluator = evaluator
        self.repairer = repairer
        self.base_operator = BaseCrossoverType(base_operator) if isinstance(base_operator, str) else base_operator
        self.scheme = DeepCrossoverScheme(scheme) if isinstance(scheme, str) else scheme
        self.nc = max(2, int(nc))
        self.nl = max(1, int(nl))

        if self.scheme in (DeepCrossoverScheme.IN_BREADTH, DeepCrossoverScheme.MBD_FL_FA,
                           DeepCrossoverScheme.MBD_FL_FL, DeepCrossoverScheme.MBD_FHL_FA):
            if self.nc % 2 != 0:
                self.nc += 1  # Ensure even NC since each base crossover produces 2 children

    def _apply_base(self, p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        if self.base_operator == BaseCrossoverType.TONELLA:
            return tonella_crossover(p1, p2, rng)
        elif self.base_operator == BaseCrossoverType.OX:
            return order_crossover_ox(p1, p2, rng)
        raise ValueError(f"Unknown base crossover operator: {self.base_operator}")

    def _make_evaluated_individual(self, raw_chrom: np.ndarray) -> Individual:
        repaired = self.repairer.repair(raw_chrom)
        objs, raw_objs, hard_viol = self.evaluator.evaluate(repaired)
        return Individual(
            chromosome=repaired,
            objectives=objs,
            raw_objectives=raw_objs,
            hard_violations=hard_viol,
        )

    def _generate_level_offspring(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        count: int,
        rng: np.random.Generator,
        max_evals_limit: int | None = None,
    ) -> List[Individual]:
        offspring: List[Individual] = []
        pairs = max(1, (count + 1) // 2)
        for _ in range(pairs):
            if max_evals_limit is not None and self.evaluator.evaluation_count >= max_evals_limit:
                break
            c1, c2 = self._apply_base(p1, p2, rng)
            offspring.append(self._make_evaluated_individual(c1))
            if len(offspring) < count:
                if max_evals_limit is None or self.evaluator.evaluation_count < max_evals_limit:
                    offspring.append(self._make_evaluated_individual(c2))
        return offspring

    def crossover(
        self,
        parent1: Individual,
        parent2: Individual,
        rng: np.random.Generator,
        max_evals_limit: int | None = None,
    ) -> List[Individual]:
        """
        Execute the configured crossover scheme on (parent1, parent2) and return
        2 evaluated, hard-feasible offspring selected via Pareto Rank + Crowding Distance.
        """
        p1, p2 = parent1.chromosome, parent2.chromosome

        # 0. Standard single-stage crossover (NC=2, NL=1)
        if self.scheme == DeepCrossoverScheme.STANDARD:
            return self._generate_level_offspring(p1, p2, count=2, rng=rng, max_evals_limit=max_evals_limit)

        # 1. In-Breadth (NL=1, NC>2 -> select 2 fittest via Pareto Rank + Crowding Distance)
        if self.scheme == DeepCrossoverScheme.IN_BREADTH:
            level_offspring = self._generate_level_offspring(p1, p2, count=self.nc, rng=rng, max_evals_limit=max_evals_limit)
            if len(level_offspring) <= 2:
                return level_offspring
            return select_best_k_pareto(level_offspring, k=2, deduplicate=True)

        # 2. In-Depth (NC=2, NL>=2 -> children of level l become parents of level l+1; return final level)
        if self.scheme == DeepCrossoverScheme.IN_DEPTH:
            curr_p1, curr_p2 = p1, p2
            last_level: List[Individual] = []
            for _ in range(self.nl):
                if max_evals_limit is not None and self.evaluator.evaluation_count >= max_evals_limit:
                    break
                children = self._generate_level_offspring(curr_p1, curr_p2, count=2, rng=rng, max_evals_limit=max_evals_limit)
                if not children:
                    break
                last_level = children
                if len(children) == 2:
                    curr_p1, curr_p2 = children[0].chromosome, children[1].chromosome
                else:
                    curr_p1 = children[0].chromosome
            return last_level

        # 3. MBD Variant 1: (Fittest Level, Fittest All) [FL, FA]
        #    At each level l=1..NL: generate NC children from current parents;
        #    next parents = top-2 Pareto from current level l;
        #    return top-2 Pareto from union of ALL levels 1..NL.
        if self.scheme == DeepCrossoverScheme.MBD_FL_FA:
            curr_p1, curr_p2 = p1, p2
            all_offspring: List[Individual] = []
            for _ in range(self.nl):
                if max_evals_limit is not None and self.evaluator.evaluation_count >= max_evals_limit:
                    break
                level_offspring = self._generate_level_offspring(curr_p1, curr_p2, count=self.nc, rng=rng, max_evals_limit=max_evals_limit)
                if not level_offspring:
                    break
                all_offspring.extend(level_offspring)
                best_level = select_best_k_pareto(level_offspring, k=2, deduplicate=True)
                if len(best_level) == 2:
                    curr_p1, curr_p2 = best_level[0].chromosome, best_level[1].chromosome
                elif len(best_level) == 1:
                    curr_p1 = best_level[0].chromosome
            return select_best_k_pareto(all_offspring, k=2, deduplicate=True)

        # 4. MBD Variant 2: (Fittest Level, Fittest Last) [FL, FL]
        #    At each level l=1..NL: generate NC children from current parents;
        #    next parents = top-2 Pareto from current level l;
        #    return top-2 Pareto from the LAST level NL only.
        if self.scheme == DeepCrossoverScheme.MBD_FL_FL:
            curr_p1, curr_p2 = p1, p2
            last_best: List[Individual] = []
            for _ in range(self.nl):
                if max_evals_limit is not None and self.evaluator.evaluation_count >= max_evals_limit:
                    break
                level_offspring = self._generate_level_offspring(curr_p1, curr_p2, count=self.nc, rng=rng, max_evals_limit=max_evals_limit)
                if not level_offspring:
                    break
                last_best = select_best_k_pareto(level_offspring, k=2, deduplicate=True)
                if len(last_best) == 2:
                    curr_p1, curr_p2 = last_best[0].chromosome, last_best[1].chromosome
                elif len(last_best) == 1:
                    curr_p1 = last_best[0].chromosome
            return last_best

        # 5. MBD Variant 3: (Fittest Historical Levels, Fittest All) [FHL, FA]
        #    At each level l=1..NL: generate NC children from current parents;
        #    pool them with ALL historical levels 1..l;
        #    next parents = top-2 Pareto from the historical pool 1..l;
        #    return top-2 Pareto from ALL levels 1..NL.
        if self.scheme == DeepCrossoverScheme.MBD_FHL_FA:
            curr_p1, curr_p2 = p1, p2
            historical_pool: List[Individual] = []
            for _ in range(self.nl):
                if max_evals_limit is not None and self.evaluator.evaluation_count >= max_evals_limit:
                    break
                level_offspring = self._generate_level_offspring(curr_p1, curr_p2, count=self.nc, rng=rng, max_evals_limit=max_evals_limit)
                if not level_offspring:
                    break
                historical_pool.extend(level_offspring)
                best_hist = select_best_k_pareto(historical_pool, k=2, deduplicate=True)
                if len(best_hist) == 2:
                    curr_p1, curr_p2 = best_hist[0].chromosome, best_hist[1].chromosome
                elif len(best_hist) == 1:
                    curr_p1 = best_hist[0].chromosome
            return select_best_k_pareto(historical_pool, k=2, deduplicate=True)

        raise ValueError(f"Unsupported Deep Crossover scheme: {self.scheme}")
