"""
Module 12: Reproducible Experiment Manager
Executes fair, controlled comparative studies across all required algorithms:
  1. Random_Prioritization
  2. Tonella_Interactive_GA
  3. Standard_GA
  4. NSGA2_OX (Standard NSGA-II with OX)
  5. NSGA2_Tonella (NSGA-II with Tonella Crossover)
  6. NSGA2_DC_InBreadth (NSGA-II + Deep Crossover In-Breadth)
  7. NSGA2_DC_InDepth (NSGA-II + Deep Crossover In-Depth)
  8. NSGA2_DC_MBD_FL_FA (NSGA-II + Deep Crossover MBD [FL, FA])
  9. NSGA2_DC_MBD_FL_FL (NSGA-II + Deep Crossover MBD [FL, FL])
 10. NSGA2_DC_MBD_FHL_FA (NSGA-II + Deep Crossover MBD [FHL, FA])

FAIR COMPARISON PROTOCOL:
  - Identical evaluation budget (`max_evaluations`) across ALL algorithms.
  - Identical initial population per seed across ALL algorithms.
  - Same initial human preference seed edges and same deterministic SimulatedHumanOracle
    when interactive elicitation is enabled.
  - Reference Pareto front R* constructed from the union of ALL non-dominated feasible
    solutions discovered across all algorithms and all seeds for the dataset (for IGD/IGD+).
  - Every run record stores full configuration, seed, dataset, Pareto front, metrics,
    and convergence history for exact reproducibility.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np

from .dataset_generator import BenchmarkInstance
from .human_preference import HumanPreferenceManager, PreferenceDecision
from .population import HardConstraintRepairer, PopulationGenerator
from .nsga2_core import NSGA2Config, Individual
from .nsga2_engine import NSGA2Engine, OptimizationResult
from .baselines import RandomPrioritizationBaseline, SingleObjectiveGABaseline
from .interactive_elicitation import SimulatedHumanOracle
from .pareto_analyzer import (
    compute_hypervolume,
    compute_igd,
    compute_igd_plus,
    compute_spacing,
    kendall_tau_distance,
    population_diversity,
    feasibility_rate,
    extract_non_dominated_points,
    select_knee_solution,
)


@dataclass
class AlgorithmSpec:
    name: str
    family: str  # "random", "standard_ga", "tonella_iga", "nsga2"
    base_crossover: str = "ox"
    deep_scheme: str = "standard"
    deep_nc: int = 4
    deep_nl: int = 3
    elicitation_criterion: str = "information_gain"


def default_benchmark_algorithms(deep_nc: int = 4, deep_nl: int = 3) -> List[AlgorithmSpec]:
    return [
        AlgorithmSpec("Random_Prioritization", "random"),
        AlgorithmSpec("Tonella_Interactive_GA", "tonella_iga", base_crossover="tonella"),
        AlgorithmSpec("Standard_GA", "standard_ga", base_crossover="ox"),
        AlgorithmSpec("NSGA2_OX", "nsga2", base_crossover="ox", deep_scheme="standard"),
        AlgorithmSpec("NSGA2_Tonella", "nsga2", base_crossover="tonella", deep_scheme="standard"),
        AlgorithmSpec("NSGA2_DC_InBreadth", "nsga2", base_crossover="ox", deep_scheme="in_breadth", deep_nc=deep_nc, deep_nl=1),
        AlgorithmSpec("NSGA2_DC_InDepth", "nsga2", base_crossover="ox", deep_scheme="in_depth", deep_nc=2, deep_nl=deep_nl),
        AlgorithmSpec("NSGA2_DC_MBD_FL_FA", "nsga2", base_crossover="ox", deep_scheme="mbd_fl_fa", deep_nc=deep_nc, deep_nl=deep_nl),
        AlgorithmSpec("NSGA2_DC_MBD_FL_FL", "nsga2", base_crossover="ox", deep_scheme="mbd_fl_fl", deep_nc=deep_nc, deep_nl=deep_nl),
        AlgorithmSpec("NSGA2_DC_MBD_FHL_FA", "nsga2", base_crossover="ox", deep_scheme="mbd_fhl_fa", deep_nc=deep_nc, deep_nl=deep_nl),
    ]


class ExperimentManager:
    """Runs, logs, and replays controlled multi-seed experiments."""

    def __init__(self, hv_ref_point: Tuple[float, float, float] = (1.1, 1.1, 1.1)) -> None:
        self.hv_ref_point = hv_ref_point

    def _fresh_human_manager(self, instance: BenchmarkInstance) -> HumanPreferenceManager:
        hm = HumanPreferenceManager(instance.requirements_manager.ids())
        for u, v in instance.initial_human_edges:
            hm.record_comparison(u, v, PreferenceDecision.A_BEFORE_B, confidence=1.0)
        return hm

    def run_single(
        self,
        instance: BenchmarkInstance,
        spec: AlgorithmSpec,
        seed: int,
        pop_size: int = 40,
        max_evaluations: int = 1600,
        max_generations: int = 200,
        crossover_prob: float = 0.9,
        mutation_prob: float = 0.2,
        human_query_budget: int = 0,
        interactive_interval: int = 5,
        interactive_eval_step: Optional[int] = None,
        queries_per_round: int = 2,
        initial_chromosomes: Optional[List[np.ndarray]] = None,
        oracle_error_rate: float = 0.0,
    ) -> Tuple[OptimizationResult, Dict[str, object]]:
        """Execute a single reproducible run and return raw result + serializable run record."""
        idx_to_id = instance.requirements_manager.ids()
        id_to_idx = {rid: i for i, rid in enumerate(idx_to_id)}
        gt_idx = np.asarray([id_to_idx[rid] for rid in instance.ground_truth_order], dtype=np.int32)

        hm = self._fresh_human_manager(instance)
        init_asked = hm.total_asked()

        cfg = NSGA2Config(
            pop_size=pop_size,
            max_generations=max_generations,
            max_evaluations=max_evaluations,
            crossover_prob=crossover_prob,
            mutation_prob=mutation_prob,
            initialization="constraint_aware",
            base_crossover=spec.base_crossover,
            deep_crossover_scheme=spec.deep_scheme,
            deep_nc=spec.deep_nc,
            deep_nl=spec.deep_nl,
            human_query_budget=init_asked + human_query_budget,
            interactive_interval=interactive_interval,
            interactive_eval_step=interactive_eval_step,
            queries_per_round=queries_per_round,
            seed=seed,
        )

        oracle = (
            SimulatedHumanOracle(instance.ground_truth_order, error_rate=oracle_error_rate, seed=seed + 10000)
            if human_query_budget > 0
            else None
        )
        oracle_fn = oracle.query if oracle is not None else None

        if spec.family == "random":
            engine = RandomPrioritizationBaseline(
                idx_to_id,
                instance.priority_manager.graph,
                instance.dependency_manager.hard_graph,
                instance.dependency_manager.soft_graph,
                hm,
                cfg,
                hv_ref_point=self.hv_ref_point,
            )
            res = engine.run(initial_chromosomes=initial_chromosomes)
        elif spec.family in ("standard_ga", "tonella_iga"):
            engine = SingleObjectiveGABaseline(
                idx_to_id,
                instance.priority_manager.graph,
                instance.dependency_manager.hard_graph,
                instance.dependency_manager.soft_graph,
                hm,
                cfg,
                mode=spec.family,
                hv_ref_point=self.hv_ref_point,
            )
            res = engine.run(oracle_fn=oracle_fn if spec.family == "tonella_iga" else None, initial_chromosomes=initial_chromosomes)
        else:
            engine = NSGA2Engine(
                idx_to_id,
                instance.priority_manager.graph,
                instance.dependency_manager.hard_graph,
                instance.dependency_manager.soft_graph,
                hm,
                cfg,
                elicitation_criterion=spec.elicitation_criterion,
                hv_ref_point=self.hv_ref_point,
            )
            res = engine.run(oracle_fn=oracle_fn, initial_chromosomes=initial_chromosomes, algorithm_label=spec.name)

        # Compute per-run metrics (IGD/IGD+ filled after reference front R* is pooled)
        f1 = res.pareto_front
        f1_objs = np.asarray([ind.objectives for ind in f1], dtype=np.float64) if f1 else np.empty((0, 3))
        hv = compute_hypervolume(f1_objs, ref_point=self.hv_ref_point)
        spacing = compute_spacing(f1_objs) if len(f1_objs) > 1 else 0.0

        # Knee solution & best Kendall Tau to ground truth
        if f1:
            knee = select_knee_solution(f1)
            kt_knee = kendall_tau_distance(knee.chromosome, gt_idx, normalized=True)
            kt_best = min(kendall_tau_distance(ind.chromosome, gt_idx, normalized=True) for ind in f1)
            disagreement_knee = float(sum(knee.objectives)) / 3.0
            disagreement_best = min(float(sum(ind.objectives)) / 3.0 for ind in f1)
        else:
            kt_knee = 1.0
            kt_best = 1.0
            disagreement_knee = 1.0
            disagreement_best = 1.0

        # Convergence rate: normalized AUC of HV over evaluation budget
        if len(res.telemetry) >= 2 and max_evaluations is not None and max_evaluations > 0:
            evals_arr = np.asarray([t.evaluations for t in res.telemetry], dtype=np.float64)
            hv_arr = np.asarray([t.hypervolume for t in res.telemetry], dtype=np.float64)
            # Extend to max_evaluations with final HV for fair AUC comparison
            if evals_arr[-1] < max_evaluations:
                evals_arr = np.append(evals_arr, float(max_evaluations))
                hv_arr = np.append(hv_arr, hv_arr[-1])
            hv_auc = float(np.trapz(hv_arr, evals_arr) / float(max_evaluations))
        else:
            hv_auc = hv

        record = {
            "algorithm": spec.name,
            "family": spec.family,
            "base_crossover": spec.base_crossover,
            "deep_scheme": spec.deep_scheme,
            "deep_nc": spec.deep_nc,
            "deep_nl": spec.deep_nl,
            "dataset": instance.name,
            "data_source": instance.data_source,
            "n_reqs": instance.n_reqs,
            "seed": seed,
            "pop_size": pop_size,
            "max_evaluations": max_evaluations,
            "evaluations_used": res.evaluations_used,
            "generations_completed": res.generations_completed,
            "human_queries_added": max(0, res.human_comparisons - init_asked),
            "human_comparisons_total": res.human_comparisons,
            "elapsed_seconds": res.elapsed_seconds,
            "hypervolume": hv,
            "hv_auc_convergence": hv_auc,
            "spacing": spacing,
            "kendall_tau_knee": kt_knee,
            "kendall_tau_best": kt_best,
            "disagreement_knee": disagreement_knee,
            "disagreement_best": disagreement_best,
            "n_pareto_unique": int(len(extract_non_dominated_points(f1_objs))) if len(f1_objs) else 0,
            "diversity": population_diversity(res.final_population),
            "feasibility_rate": feasibility_rate(res.final_population),
            "pareto_objectives": f1_objs.tolist(),
            "telemetry_summary": [
                {"gen": t.generation, "evals": t.evaluations, "hv": t.hypervolume, "div": t.diversity}
                for t in res.telemetry
            ],
        }
        return res, record

    def run_benchmark_suite(
        self,
        instance: BenchmarkInstance,
        algorithms: List[AlgorithmSpec],
        seeds: List[int],
        pop_size: int = 40,
        max_evaluations: int = 1600,
        human_query_budget: int = 0,
        interactive_interval: int = 5,
        interactive_eval_step: Optional[int] = None,
        queries_per_round: int = 2,
        save_path: Optional[str | Path] = None,
    ) -> Dict[str, object]:
        """Run all algorithms across all seeds with identical initial populations per seed."""
        idx_to_id = instance.requirements_manager.ids()
        id_to_idx = {rid: i for i, rid in enumerate(idx_to_id)}
        repairer = HardConstraintRepairer(len(idx_to_id), instance.dependency_manager.hard_graph, id_to_idx)
        pop_gen = PopulationGenerator(
            len(idx_to_id),
            id_to_idx,
            instance.priority_manager.graph,
            instance.dependency_manager.hard_graph,
            instance.dependency_manager.soft_graph,
            repairer,
        )

        # Pre-generate identical initial populations per seed for paired statistical validity
        init_pops: Dict[int, List[np.ndarray]] = {}
        for s in seeds:
            rng_init = np.random.default_rng(s + 50000)
            init_pops[s] = pop_gen.generate_constraint_aware(pop_size, rng_init)

        all_records: List[Dict[str, object]] = []
        pooled_points: List[np.ndarray] = []

        for s in seeds:
            for spec in algorithms:
                _, rec = self.run_single(
                    instance=instance,
                    spec=spec,
                    seed=s,
                    pop_size=pop_size,
                    max_evaluations=max_evaluations,
                    human_query_budget=human_query_budget,
                    interactive_interval=interactive_interval,
                    queries_per_round=queries_per_round,
                    initial_chromosomes=init_pops[s],
                )
                all_records.append(rec)
                if rec["pareto_objectives"]:
                    pooled_points.append(np.asarray(rec["pareto_objectives"], dtype=np.float64))

        # Construct empirical reference Pareto front R* from all discovered feasible points
        if pooled_points:
            ref_front = extract_non_dominated_points(np.vstack(pooled_points))
        else:
            ref_front = np.empty((0, 3), dtype=np.float64)

        # Compute IGD & IGD+ against R* for every run
        for rec in all_records:
            f_pts = np.asarray(rec["pareto_objectives"], dtype=np.float64)
            rec["igd"] = compute_igd(f_pts, ref_front) if len(f_pts) > 0 and len(ref_front) > 0 else float("inf")
            rec["igd_plus"] = compute_igd_plus(f_pts, ref_front) if len(f_pts) > 0 and len(ref_front) > 0 else float("inf")

        bundle = {
            "dataset": instance.name,
            "data_source": instance.data_source,
            "n_reqs": instance.n_reqs,
            "seeds": seeds,
            "pop_size": pop_size,
            "max_evaluations": max_evaluations,
            "human_query_budget": human_query_budget,
            "reference_front_size": int(len(ref_front)),
            "reference_front": ref_front.tolist(),
            "runs": all_records,
        }

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(bundle, f, ensure_ascii=False, indent=2)

        return bundle
