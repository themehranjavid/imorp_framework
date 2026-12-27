"""
Module 7 (Runner): Full Interactive NSGA-II + Deep Crossover Engine
Coordinates Population Initialization, Fast Non-Dominated Sorting, Crowding Distance,
Binary Tournament Selection, Multi-Objective Deep Crossover, Permutation Mutation,
Elitist Environmental Selection, Stopping Criteria, and Interactive Elicitation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import time
import networkx as nx
import numpy as np

from .disagreement import MultiObjectiveEvaluator
from .human_preference import HumanPreferenceManager, PreferenceDecision
from .population import HardConstraintRepairer, PopulationGenerator
from .mutation import MutationEngine, MutationType
from .deep_crossover import DeepCrossoverEngine
from .nsga2_core import (
    Individual,
    NSGA2Config,
    GenerationTelemetry,
    fast_non_dominated_sort,
    assign_crowding_distance,
    binary_tournament_select,
    select_best_k_pareto,
)
from .pareto_analyzer import (
    compute_hypervolume,
    population_diversity,
    feasibility_rate,
    extract_non_dominated_points,
)
from .interactive_elicitation import InteractiveElicitationEngine


@dataclass
class OptimizationResult:
    algorithm_name: str
    config: NSGA2Config
    pareto_front: List[Individual]
    final_population: List[Individual]
    telemetry: List[GenerationTelemetry]
    evaluations_used: int
    generations_completed: int
    human_comparisons: int
    elapsed_seconds: float
    stop_reason: str
    elicitation_log: List[Dict[str, object]] = field(default_factory=list)


class NSGA2Engine:
    """Standalone, testable Interactive NSGA-II + Deep Crossover engine."""

    def __init__(
        self,
        idx_to_id: List[str],
        priority_graph: nx.DiGraph,
        hard_dep_graph: nx.DiGraph,
        soft_dep_graph: nx.DiGraph,
        human_manager: HumanPreferenceManager,
        config: NSGA2Config,
        elicitation_criterion: str = "information_gain",
        hv_ref_point: Tuple[float, float, float] = (1.1, 1.1, 1.1),
    ) -> None:
        # Strict hard-cycle guard before any optimization starts
        hard_cycles = list(nx.simple_cycles(hard_dep_graph))
        if hard_cycles:
            raise ValueError(f"Hard dependency cycles prevent optimization: {hard_cycles}")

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
            weighted=True,
            normalize=True,
        )
        self.pop_gen = PopulationGenerator(
            n_reqs=self.n_reqs,
            id_to_idx=self.id_to_idx,
            priority_graph=priority_graph,
            hard_dep_graph=hard_dep_graph,
            soft_dep_graph=soft_dep_graph,
            repairer=self.repairer,
        )
        self.crossover_engine = DeepCrossoverEngine(
            evaluator=self.evaluator,
            repairer=self.repairer,
            base_operator=config.base_crossover,
            scheme=config.deep_crossover_scheme,
            nc=config.deep_nc,
            nl=config.deep_nl,
        )
        self.mutation_engine = MutationEngine(
            repairer=self.repairer,
            mutation_type=MutationType(config.mutation_type),
        )
        self.elicitation_engine = InteractiveElicitationEngine(
            idx_to_id=self.idx_to_id,
            hard_dep_graph=hard_dep_graph,
            human_manager=human_manager,
            criterion=elicitation_criterion,
        )

    def _evaluate_chrom(self, chrom: np.ndarray) -> Individual:
        repaired = self.repairer.repair(chrom)
        objs, raw_objs, hard_viol = self.evaluator.evaluate(repaired)
        return Individual(
            chromosome=repaired,
            objectives=objs,
            raw_objectives=raw_objs,
            hard_violations=hard_viol,
        )

    def _reevaluate_population(self, population: List[Individual]) -> None:
        """Re-evaluate existing population after human preference graph update (does not waste search budget)."""
        prev_evals = self.evaluator.evaluation_count
        for ind in population:
            objs, raw_objs, hard_viol = self.evaluator.evaluate(ind.chromosome)
            ind.objectives = objs
            ind.raw_objectives = raw_objs
            ind.hard_violations = hard_viol
        self.evaluator.evaluation_count = prev_evals
        fronts = fast_non_dominated_sort(population)
        for front in fronts:
            assign_crowding_distance(population, front)

    def _record_telemetry(
        self,
        gen: int,
        population: List[Individual],
        fronts: List[List[int]],
        start_time: float,
    ) -> Tuple[GenerationTelemetry, List[Individual]]:
        f1_inds = [population[i] for i in fronts[0]] if fronts else []
        f1_objs = [ind.objectives for ind in f1_inds if ind.hard_violations == 0]
        hv = compute_hypervolume(f1_objs, ref_point=self.hv_ref_point)
        best_f1 = min((ind.objectives[0] for ind in population), default=1.0)
        best_f2 = min((ind.objectives[1] for ind in population), default=1.0)
        best_f3 = min((ind.objectives[2] for ind in population), default=1.0)
        tel = GenerationTelemetry(
            generation=gen,
            evaluations=self.evaluator.evaluation_count,
            pop_size=len(population),
            n_non_dominated=len(extract_non_dominated_points(np.asarray(f1_objs, dtype=np.float64))) if f1_objs else 0,
            hypervolume=hv,
            best_f1=best_f1,
            best_f2=best_f2,
            best_f3=best_f3,
            diversity=population_diversity(population),
            feasibility_rate=feasibility_rate(population),
            human_comparisons=self.human_manager.total_asked(),
            elapsed_seconds=time.perf_counter() - start_time,
        )
        return tel, f1_inds

    def run(
        self,
        oracle_fn: Optional[Callable[[str, str], Tuple[PreferenceDecision, float]]] = None,
        on_generation: Optional[Callable[[GenerationTelemetry], None]] = None,
        initial_chromosomes: Optional[List[np.ndarray]] = None,
        algorithm_label: Optional[str] = None,
    ) -> OptimizationResult:
        """Execute NSGA-II (with optional Deep Crossover & Interactive Elicitation)."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        start_time = time.perf_counter()
        self.evaluator.reset_counter()

        # 1. Population Initialization
        if initial_chromosomes is not None:
            init_chroms = [c.copy() for c in initial_chromosomes[: cfg.pop_size]]
        elif cfg.initialization == "random":
            init_chroms = self.pop_gen.generate_random(cfg.pop_size, rng)
        else:
            init_chroms = self.pop_gen.generate_constraint_aware(cfg.pop_size, rng)

        population = [self._evaluate_chrom(c) for c in init_chroms]
        fronts = fast_non_dominated_sort(population)
        for front in fronts:
            assign_crowding_distance(population, front)

        telemetry: List[GenerationTelemetry] = []
        hv_history: List[float] = []
        elicitation_log: List[Dict[str, object]] = []

        tel0, f1_inds = self._record_telemetry(0, population, fronts, start_time)
        telemetry.append(tel0)
        hv_history.append(tel0.hypervolume)
        if on_generation:
            on_generation(tel0)

        stagnant_gens = 0
        stop_reason = "max_generations"
        gen = 0
        next_eval_elicit = cfg.interactive_eval_step if cfg.interactive_eval_step else None

        for gen in range(1, cfg.max_generations + 1):
            if cfg.max_evaluations is not None and self.evaluator.evaluation_count >= cfg.max_evaluations:
                stop_reason = "max_evaluations"
                gen -= 1
                break
            if cfg.max_time_seconds is not None and (time.perf_counter() - start_time) >= cfg.max_time_seconds:
                stop_reason = "max_time"
                gen -= 1
                break

            # 2. Generate Offspring Population Q_t via Binary Tournament + (Deep) Crossover + Mutation
            offspring: List[Individual] = []
            while len(offspring) < cfg.pop_size:
                if cfg.max_evaluations is not None and self.evaluator.evaluation_count >= cfg.max_evaluations:
                    break
                p1 = binary_tournament_select(population, rng)
                p2 = binary_tournament_select(population, rng)

                if rng.random() < cfg.crossover_prob:
                    children = self.crossover_engine.crossover(p1, p2, rng, max_evals_limit=cfg.max_evaluations)
                else:
                    children = [p1.clone(), p2.clone()]

                for child in children:
                    if len(offspring) >= cfg.pop_size:
                        break
                    if rng.random() < cfg.mutation_prob:
                        if cfg.max_evaluations is not None and self.evaluator.evaluation_count >= cfg.max_evaluations:
                            offspring.append(child)
                            continue
                        mut_chrom = self.mutation_engine.mutate(child.chromosome, prob=1.0, rng=rng)
                        offspring.append(self._evaluate_chrom(mut_chrom))
                    else:
                        offspring.append(child)

            # 3. Elitist Environmental Selection: R_t = P_t U Q_t -> P_{t+1}
            combined = population + offspring
            population = select_best_k_pareto(combined, k=cfg.pop_size, deduplicate=True)
            fronts = fast_non_dominated_sort(population)
            for front in fronts:
                assign_crowding_distance(population, front)

            # 4. Interactive Human Elicitation (if oracle provided and budget remaining)
            remaining_budget = cfg.human_query_budget - self.human_manager.total_asked()
            f1_inds = [population[i] for i in fronts[0]] if fronts else []
            trigger_eval = (
                next_eval_elicit is not None
                and remaining_budget > 0
                and len(f1_inds) >= 2
                and self.evaluator.evaluation_count >= next_eval_elicit
            )
            trigger_gen = (
                next_eval_elicit is None
                and self.elicitation_engine.should_elicit(
                    generation=gen,
                    interval=cfg.interactive_interval,
                    hv_history=hv_history,
                    remaining_budget=remaining_budget,
                    pareto_front=f1_inds,
                )
            )
            if oracle_fn is not None and (trigger_eval or trigger_gen):
                if trigger_eval and cfg.interactive_eval_step:
                    while next_eval_elicit <= self.evaluator.evaluation_count:
                        next_eval_elicit += cfg.interactive_eval_step
                n_q = min(cfg.queries_per_round, remaining_budget)
                batch = self.elicitation_engine.elicit_batch(f1_inds, n_queries=n_q, oracle_fn=oracle_fn, rng=rng)
                if batch:
                    elicitation_log.extend(batch)
                    self.evaluator.refresh_human_preferences(self.human_manager.graph)
                    self._reevaluate_population(population)
                    fronts = fast_non_dominated_sort(population)
                    for front in fronts:
                        assign_crowding_distance(population, front)
                    stagnant_gens = 0  # Reset stagnation since objective landscape updated

            # 5. Telemetry & Stopping Checks
            tel, f1_inds = self._record_telemetry(gen, population, fronts, start_time)
            telemetry.append(tel)
            prev_hv = hv_history[-1]
            hv_history.append(tel.hypervolume)
            if on_generation:
                on_generation(tel)

            delta_hv = tel.hypervolume - prev_hv
            if cfg.min_hv_delta is not None and delta_hv < cfg.min_hv_delta:
                stagnant_gens += 1
            elif delta_hv <= 1e-9:
                stagnant_gens += 1
            else:
                stagnant_gens = 0

            if cfg.stagnation_generations is not None and stagnant_gens >= cfg.stagnation_generations:
                stop_reason = "pareto_stagnation"
                break

        # Final feasible non-dominated front F_1 (strictly no dominated or infeasible solutions)
        fronts = fast_non_dominated_sort(population)
        for front in fronts:
            assign_crowding_distance(population, front)
        final_f1 = [population[i] for i in fronts[0] if population[i].hard_violations == 0]

        name = algorithm_label or f"NSGA2_{cfg.base_crossover}_{cfg.deep_crossover_scheme}"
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
            stop_reason=stop_reason,
            elicitation_log=elicitation_log,
        )
