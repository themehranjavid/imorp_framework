"""Experiment 1B: Equal Generation Budget (30 seeds, 9 algorithms, N=20, 15 generations)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.parallel_runner import run_parallel_suite
from backend.core.experiment_manager import AlgorithmSpec
from backend.core.statistical_eval import run_statistical_comparison, summarize_metric

def main():
    out_dir = ROOT / "experiments" / "results"
    workers = min(4, os.cpu_count() or 2)
    seeds_30 = list(range(30))
    t0 = time.perf_counter()
    algs_1b = [
        AlgorithmSpec("Standard_GA", "standard_ga", base_crossover="ox"),
        AlgorithmSpec("NSGA2_OX", "nsga2", base_crossover="ox", deep_scheme="standard"),
        AlgorithmSpec("NSGA2_Tonella", "nsga2", base_crossover="tonella", deep_scheme="standard"),
        AlgorithmSpec("NSGA2_DC_InBreadth", "nsga2", base_crossover="ox", deep_scheme="in_breadth", deep_nc=4, deep_nl=1),
        AlgorithmSpec("NSGA2_DC_InDepth", "nsga2", base_crossover="ox", deep_scheme="in_depth", deep_nc=2, deep_nl=3),
        AlgorithmSpec("NSGA2_DC_MBD_FL_FA", "nsga2", base_crossover="ox", deep_scheme="mbd_fl_fa", deep_nc=4, deep_nl=2),
        AlgorithmSpec("NSGA2_DC_MBD_FL_FL", "nsga2", base_crossover="ox", deep_scheme="mbd_fl_fl", deep_nc=4, deep_nl=2),
        AlgorithmSpec("NSGA2_DC_MBD_FHL_FA", "nsga2", base_crossover="ox", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2),
        AlgorithmSpec("NSGA2_Tonella_DC_MBD_FHL_FA", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2),
    ]
    res = run_parallel_suite(
        n_reqs=20, ds_seed=2046, specs=algs_1b, seeds=seeds_30,
        pop_size=26, max_evals=None, max_gens=15, workers=workers,
    )
    res["stats"] = {
        "hypervolume": run_statistical_comparison(res["runs"], metric="hypervolume", higher_is_better=True),
        "igd_plus": run_statistical_comparison(res["runs"], metric="igd_plus", higher_is_better=False),
        "spacing": run_statistical_comparison(res["runs"], metric="spacing", higher_is_better=False),
        "disagreement_knee": run_statistical_comparison(res["runs"], metric="disagreement_knee", higher_is_better=False),
        "evaluations_used": summarize_metric(res["runs"], metric="evaluations_used", higher_is_better=False),
        "elapsed_seconds": summarize_metric(res["runs"], metric="elapsed_seconds", higher_is_better=False),
    }
    with open(out_dir / "exp1b_equal_gens_n20_30seeds.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    s = res["stats"]["hypervolume"]
    print(f"Exp 1B DONE in {time.perf_counter()-t0:.1f}s | Friedman HV p={s['friedman']['p_value']:.2e} | Best: {s['control_algorithm']}")

if __name__ == "__main__":
    main()
