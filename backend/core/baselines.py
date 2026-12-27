"""
Baseline Algorithms for Fair Comparative Evaluation (Section 12):
  1. RandomPrioritization: generates hard-feasible random permutations under the exact same
     evaluation budget and extracts the non-dominated set.
  2. StandardGA: single-objective scalarized GA (minimizes equal-weighted sum f1 + f2 + f3)
     with OX crossover and permutation mutation, tracking an external archive of feasible
     non-dominated solutions discovered for fair 3D Pareto comparison.
  3. TonellaInteractiveGA: faithful single-objective interactive GA following Tonella, Susi
     & Palma (2013) using Cut-Head/Fill-in-Tail + Cut-Tail/Fill-in-Head crossover, insertion/swap
     mutation, scalar total disagreement fitness, and tie-breaking interactive elicitation.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple
import time
import networkx as nx
import numpy as np

from .disagreement import MultiObjectiveEvaluator
from .human_preference import HumanPreferenceManager, PreferenceDecision
from .population import HardConstraintRepairer, PopulationGenerator
from .mutation import MutationEngine, MutationType
from .deep_crossover import tonella_crossover, order_crossover_ox
from .nsga2_core import (
    Individual,
    NSGA2Config,
    GenerationTelemetry,
    fast_non_dominated_sort,
    assign_crowding_distance,
)
from .nsga2_engine import OptimizationResult
from .pareto_analyzer import (
    compute_hypervolume,
    population_diversity,
    feasibility_rate,
    extract_non_dominated_points,
)
from .interactive_elicitation import InteractiveElicitationEngine


def _extract_feasible_f1(pool: List[Individual]) -> List[Individual]:
    feasible = [ind for ind in pool if ind.hard_violations == 0]
    if not feasible:
        return []
    fronts = fast_non_dominated_sort(feasible)
    for front in fronts:
        assign_crowding_distance(feasible, front)
    # Deduplicate by chromosome
    seen = set()
    out: List[Individual] = []
    for i in fronts[0]:
        k = feasible[i].chromosome.tobytes()
        if k not in seen:
            seen.add(k)
            out.append(feasible[i])
    return out


class RandomPrioritizationBaseline:
    """Generates random hard-feasible prioritizations under identical evaluation budget."""

    def __init__(
        self,
        idx_to_id: List[str],
        priority_graph: nx.DiGraph,
        hard_dep_graph: nx.DiGraph,
        soft_dep_graph: nx.DiGraph,
        human_manager: HumanPreferenceManager,
        config: NSGA2Config,
        hv_ref_point: Tuple[float, float, float] = (1.1, 1.1, 1.1),
    ) -> None:
        self.idx_to_id = list(idx_to_id)
        self.id_to_idx = {rid: i for i, rid in enumerate(self.idx_to_id)}
        self.n_reqs = len(self.idx_to_id)
        self.config = config
        self.human_manager = human_manager
        self.hv_ref_point = hv_ref_point
        self.repairer = HardConstraintRepairer(self.n_reqs, hard_dep_graph, self.id_to_idx)
        self.evaluator = MultiObjectiveEvaluator(
            id_to_idx=self.id_to_idx,
            priority_graph=priority_graph,
            soft_dep_graph=soft_dep_graph,
            human_pref_graph=human_manager.graph,
            hard_dep_graph=hard_dep_graph,
        )
        self.pop_gen = PopulationGenerator(
            self.n_reqs, self.id_to_idx, priority_graph, hard_dep_graph, soft_dep_graph, self.repairer
        )

    def run(self, initial_chromosomes: Optional[List[np.ndarray]] = None) -> OptimizationResult:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        start_time = time.perf_counter()
        self.evaluator.reset_counter()

        total_budget = cfg.max_evaluations or (cfg.pop_size * (cfg.max_generations + 1))
        archive: List[Individual] = []
        telemetry: List[GenerationTelemetry] = []

        # Batch per "generation" step for comparable convergence curve
        step_size = cfg.pop_size
        gen = 0
        while self.evaluator.evaluation_count < total_budget:
            batch_n = min(step_size, total_budget - self.evaluator.evaluation_count)
            if gen == 0 and initial_chromosomes is not None:
                chroms = [c.copy() for c in initial_chromosomes[:batch_n]]
            else:
                chroms = self.pop_gen.generate_random(batch_n, rng)
            batch_inds: List[Individual] = []
            for c in chroms:
                rep = self.repairer.repair(c)
                objs, raw_objs, hv_cnt = self.evaluator.evaluate(rep)
                batch_inds.append(Individual(chromosome=rep, objectives=objs, raw_objectives=raw_objs, hard_violations=hv_cnt))
            archive = _extract_feasible_f1(archive + batch_inds)
            f1_objs = [ind.objectives for ind in archive]
            hv = compute_hypervolume(f1_objs, ref_point=self.hv_ref_point)
            telemetry.append(
                GenerationTelemetry(
                    generation=gen,
                    evaluations=self.evaluator.evaluation_count,
                    pop_size=len(batch_inds),
                    n_non_dominated=len(extract_non_dominated_points(np.asarray(f1_objs))) if f1_objs else 0,
                    hypervolume=hv,
                    best_f1=min((ind.objectives[0] for ind in archive), default=1.0),
                    best_f2=min((ind.objectives[1] for ind in archive), default=1.0),
                    best_f3=min((ind.objectives[2] for ind in archive), default=1.0),
                    diversity=population_diversity(batch_inds),
                    feasibility_rate=feasibility_rate(batch_inds),
                    human_comparisons=self.human_manager.total_asked(),
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            gen += 1
            if gen > cfg.max_generations and cfg.max_evaluations is None:
                break

        return OptimizationResult(
            algorithm_name="Random_Prioritization",
            config=cfg,
            pareto_front=archive,
            final_population=archive,
            telemetry=telemetry,
            evaluations_used=self.evaluator.evaluation_count,
            generations_completed=gen,
            human_comparisons=self.human_manager.total_asked(),
            elapsed_seconds=time.perf_counter() - start_time,
            stop_reason="budget_exhausted",
        )


class SingleObjectiveGABaseline:
    """
    Implements BOTH:
      - StandardGA (mode="standard_ga", OX crossover, scalar sum fitness f1+f2+f3)
      - TonellaInteractiveGA (mode="tonella_iga", Tonella crossover, scalar disagreement fitness,
        interactive tie-breaking elicitation following Tonella et al., 2013)
    """

    def __init__(
        self,
        idx_to_id: List[str],
        priority_graph: nx.DiGraph,
        hard_dep_graph: nx.DiGraph,
        soft_dep_graph: nx.DiGraph,
        human_manager: HumanPreferenceManager,
        config: NSGA2Config,
        mode: str = "standard_ga",  # "standard_ga" or "tonella_iga"
        hv_ref_point: Tuple[float, float, float] = (1.1, 1.1, 1.1),
    ) -> None:
        self.idx_to_id = list(idx_to_id)
        self.id_to_idx = {rid: i for i, rid in enumerate(self.idx_to_id)}
        self.n_reqs = len(self.idx_to_id)
        self.config = config
        self.mode = mode
        self.human_manager = human_manager
        self.hv_ref_point = hv_ref_point

        self.repairer = HardConstraintRepairer(self.n_reqs, hard_dep_graph, self.id_to_idx)
        self.evaluator = MultiObjectiveEvaluator(
            id_to_idx=self.id_to_idx,
            priority_graph=priority_graph,
            soft_dep_graph=soft_dep_graph,
            human_pref_graph=human_manager.graph,
            hard_dep_graph=hard_dep_graph,
        )
        self.pop_gen = PopulationGenerator(
            self.n_reqs, self.id_to_idx, priority_graph, hard_dep_graph, soft_dep_graph, self.repairer
        )
        mtype = MutationType.INSERTION if mode == "tonella_iga" else MutationType.HYBRID
        self.mutation_engine = MutationEngine(self.repairer, mutation_type=mtype)
        self.elicitation_engine = InteractiveElicitationEngine(
            idx_to_id=self.idx_to_id,
            hard_dep_graph=hard_dep_graph,
            human_manager=human_manager,
            criterion="disagreement",
        )

    @staticmethod
    def _scalar_fitness(ind: Individual) -> float:
        return float(sum(ind.objectives)) + 1000.0 * float(ind.hard_violations)

    def _eval(self, chrom: np.ndarray) -> Individual:
        rep = self.repairer.repair(chrom)
        objs, raw_objs, hard_viol = self.evaluator.evaluate(rep)
        return Individual(chromosome=rep, objectives=objs, raw_objectives=raw_objs, hard_violations=hard_viol)

    def run(
        self,
        oracle_fn: Optional[Callable[[str, str], Tuple[PreferenceDecision, float]]] = None,
        initial_chromosomes: Optional[List[np.ndarray]] = None,
    ) -> OptimizationResult:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        start_time = time.perf_counter()
        self.evaluator.reset_counter()

        if initial_chromosomes is not None:
            init_chroms = [c.copy() for c in initial_chromosomes[: cfg.pop_size]]
        elif cfg.initialization == "random":
            init_chroms = self.pop_gen.generate_random(cfg.pop_size, rng)
        else:
            init_chroms = self.pop_gen.generate_constraint_aware(cfg.pop_size, rng)

        population = [self._eval(c) for c in init_chroms]
        telemetry: List[GenerationTelemetry] = []
        elicitation_log = []

        def _log_gen(g: int) -> None:
            f1_pop = _extract_feasible_f1(population)
            f1_objs = [ind.objectives for ind in f1_pop]
            hv = compute_hypervolume(f1_objs, ref_point=self.hv_ref_point)
            telemetry.append(
                GenerationTelemetry(
                    generation=g,
                    evaluations=self.evaluator.evaluation_count,
                    pop_size=len(population),
                    n_non_dominated=len(extract_non_dominated_points(np.asarray(f1_objs))) if f1_objs else 0,
                    hypervolume=hv,
                    best_f1=min((ind.objectives[0] for ind in population), default=1.0),
                    best_f2=min((ind.objectives[1] for ind in population), default=1.0),
                    best_f3=min((ind.objectives[2] for ind in population), default=1.0),
                    diversity=population_diversity(population),
                    feasibility_rate=feasibility_rate(population),
                    human_comparisons=self.human_manager.total_asked(),
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )

        _log_gen(0)
        gen = 0
        for gen in range(1, cfg.max_generations + 1):
            if cfg.max_evaluations is not None and self.evaluator.evaluation_count >= cfg.max_evaluations:
                gen -= 1
                break

            # Sort by scalar fitness (elitism: keep top 2)
            population.sort(key=self._scalar_fitness)
            offspring: List[Individual] = []
            while len(offspring) < cfg.pop_size:
                if cfg.max_evaluations is not None and self.evaluator.evaluation_count >= cfg.max_evaluations:
                    break
                # Binary tournament on scalar fitness
                def _sel() -> Individual:
                    i, j = int(rng.integers(0, len(population))), int(rng.integers(0, len(population)))
                    return population[i] if self._scalar_fitness(population[i]) <= self._scalar_fitness(population[j]) else population[j]

                p1, p2 = _sel(), _sel()
                if rng.random() < cfg.crossover_prob:
                    if self.mode == "tonella_iga":
                        c1, c2 = tonella_crossover(p1.chromosome, p2.chromosome, rng)
                    else:
                        c1, c2 = order_crossover_ox(p1.chromosome, p2.chromosome, rng)
                else:
                    c1, c2 = p1.chromosome.copy(), p2.chromosome.copy()

                for ch in (c1, c2):
                    if len(offspring) >= cfg.pop_size:
                        break
                    if cfg.max_evaluations is not None and self.evaluator.evaluation_count >= cfg.max_evaluations:
                        break
                    if rng.random() < cfg.mutation_prob:
                        ch = self.mutation_engine.mutate(ch, prob=1.0, rng=rng)
                    offspring.append(self._eval(ch))

            # Elitist survival by scalar fitness
            combined = population + offspring
            combined.sort(key=self._scalar_fitness)
            population = combined[: cfg.pop_size]

            # Tonella interactive tie-breaking elicitation
            if self.mode == "tonella_iga" and oracle_fn is not None:
                rem = cfg.human_query_budget - self.human_manager.total_asked()
                if rem > 0 and gen % max(1, cfg.interactive_interval) == 0:
                    # Select top-20% tied/near-tied individuals to detect ambiguous pairs (Tonella 2013)
                    top_tier = population[: max(4, cfg.pop_size // 5)]
                    batch = self.elicitation_engine.elicit_batch(
                        top_tier, n_queries=min(cfg.queries_per_round, rem), oracle_fn=oracle_fn, rng=rng
                    )
                    if batch:
                        elicitation_log.extend(batch)
                        self.evaluator.refresh_human_preferences(self.human_manager.graph)
                        prev_evals = self.evaluator.evaluation_count
                        for ind in population:
                            objs, raw_objs, hv_cnt = self.evaluator.evaluate(ind.chromosome)
                            ind.objectives = objs
                            ind.raw_objectives = raw_objs
                            ind.hard_violations = hv_cnt
                        self.evaluator.evaluation_count = prev_evals

            _log_gen(gen)

        final_f1 = _extract_feasible_f1(population)
        name = "Tonella_Interactive_GA" if self.mode == "tonella_iga" else "Standard_GA"
        return OptimizationResult(
            algorithm_name=name,
            config=cfg,
            pareto_front=final_f1,
            final_population=population,
            telemetry=telemetry,
            evaluations_used=self.evaluator.evaluation_count,
            generations_completed=gen,
            human_comparisons=self.human_manager.total_asked(),
            elapsed_seconds=time.perf_counter() - start_time,
            stop_reason="completed",
            elicitation_log=elicitation_log,
        )
