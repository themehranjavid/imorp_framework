"""Reusable parallel experiment runner for IMORP-NSGA2-DC."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.dataset_generator import generate_synthetic_benchmark
from backend.core.experiment_manager import ExperimentManager, AlgorithmSpec
from backend.core.pareto_analyzer import extract_non_dominated_points, compute_igd, compute_igd_plus
from backend.core.population import HardConstraintRepairer, PopulationGenerator


def _run_seed_worker(args):
    n_reqs, ds_seed, specs, seed, pop_size, max_evals, max_gens, human_budget, eval_step, q_per_round = args
    inst = generate_synthetic_benchmark(n_reqs=n_reqs, seed=ds_seed)
    idx_to_id = inst.requirements_manager.ids()
    id_to_idx = {rid: i for i, rid in enumerate(idx_to_id)}
    repairer = HardConstraintRepairer(len(idx_to_id), inst.dependency_manager.hard_graph, id_to_idx)
    pop_gen = PopulationGenerator(
        len(idx_to_id), id_to_idx,
        inst.priority_manager.graph, inst.dependency_manager.hard_graph, inst.dependency_manager.soft_graph, repairer
    )
    init_pop = pop_gen.generate_constraint_aware(pop_size, np.random.default_rng(seed + 50000))
    em = ExperimentManager()
    recs = []
    for spec in specs:
        _, rec = em.run_single(
            instance=inst,
            spec=spec,
            seed=seed,
            pop_size=pop_size,
            max_evaluations=max_evals,
            max_generations=max_gens,
            human_query_budget=human_budget,
            interactive_eval_step=eval_step,
            queries_per_round=q_per_round,
            initial_chromosomes=init_pop,
        )
        recs.append(rec)
    return recs


def run_parallel_suite(
    n_reqs: int,
    ds_seed: int,
    specs: list[AlgorithmSpec],
    seeds: list[int],
    pop_size: int,
    max_evals: int | None,
    max_gens: int,
    human_budget: int = 0,
    eval_step: int | None = None,
    q_per_round: int = 2,
    workers: int = 4,
):
    tasks = [
        (n_reqs, ds_seed, specs, s, pop_size, max_evals, max_gens, human_budget, eval_step, q_per_round)
        for s in seeds
    ]
    all_records = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for batch in ex.map(_run_seed_worker, tasks):
            all_records.extend(batch)

    pooled = [np.asarray(r["pareto_objectives"], dtype=np.float64) for r in all_records if r["pareto_objectives"]]
    ref_front = extract_non_dominated_points(np.vstack(pooled)) if pooled else np.empty((0, 3))
    for r in all_records:
        pts = np.asarray(r["pareto_objectives"], dtype=np.float64)
        r["igd"] = compute_igd(pts, ref_front) if len(pts) and len(ref_front) else float("inf")
        r["igd_plus"] = compute_igd_plus(pts, ref_front) if len(pts) and len(ref_front) else float("inf")

    return {
        "n_reqs": n_reqs,
        "dataset_seed": ds_seed,
        "data_source": "synthetic",
        "seeds": seeds,
        "pop_size": pop_size,
        "max_evaluations": max_evals,
        "max_generations": max_gens,
        "human_query_budget": human_budget,
        "reference_front_size": int(len(ref_front)),
        "reference_front": ref_front.tolist(),
        "runs": all_records,
    }
