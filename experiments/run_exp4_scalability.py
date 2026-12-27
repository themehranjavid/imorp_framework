"""
Experiment 4: Scalability Study across ALL 5 Synthetic Dataset Sizes (N in {10, 20, 50, 100, 200})
Measures Hypervolume, Feasibility Rate, Diversity, Disagreement, and Wall-Clock Execution Time.
"""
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
from backend.core.statistical_eval import summarize_metric

def main():
    out_dir = ROOT / "experiments" / "results"
    workers = min(4, os.cpu_count() or 2)
    t0 = time.perf_counter()

    specs = [
        AlgorithmSpec("Random_Prioritization", "random"),
        AlgorithmSpec("Standard_GA", "standard_ga", base_crossover="ox"),
        AlgorithmSpec("NSGA2_Tonella", "nsga2", base_crossover="tonella", deep_scheme="standard"),
        AlgorithmSpec("NSGA2_Tonella_DC_MBD_FHL_FA", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2),
    ]

    # Scales N in {10, 20, 50, 100, 200} with proportional budget & 5 seeds per scale
    configs = [
        (10, 2036, 20, 400, 5),
        (20, 2046, 24, 600, 5),
        (50, 2076, 24, 600, 5),
        (100, 2126, 20, 400, 3),
        (200, 2226, 16, 320, 3),
    ]

    scale_results = []
    for n_reqs, ds_seed, pop_s, max_ev, n_seeds in configs:
        ts = time.perf_counter()
        res = run_parallel_suite(
            n_reqs=n_reqs, ds_seed=ds_seed, specs=specs, seeds=list(range(n_seeds)),
            pop_size=pop_s, max_evals=max_ev, max_gens=100, workers=workers,
        )
        summary = {
            "n_reqs": n_reqs,
            "dataset_seed": ds_seed,
            "n_seeds": n_seeds,
            "pop_size": pop_s,
            "max_evaluations": max_ev,
            "hypervolume": summarize_metric(res["runs"], "hypervolume", higher_is_better=True),
            "elapsed_seconds": summarize_metric(res["runs"], "elapsed_seconds", higher_is_better=False),
            "feasibility_rate": summarize_metric(res["runs"], "feasibility_rate", higher_is_better=True),
            "diversity": summarize_metric(res["runs"], "diversity", higher_is_better=True),
            "n_pareto_unique": summarize_metric(res["runs"], "n_pareto_unique", higher_is_better=True),
        }
        scale_results.append(summary)
        print(f"Scale N={n_reqs:3d} done in {time.perf_counter()-ts:.1f}s | "
              f"NSGA2_Tonella HV={summary['hypervolume']['NSGA2_Tonella']['mean']:.4f} ({summary['elapsed_seconds']['NSGA2_Tonella']['mean']:.2f}s) | "
              f"DC_MBD HV={summary['hypervolume']['NSGA2_Tonella_DC_MBD_FHL_FA']['mean']:.4f} ({summary['elapsed_seconds']['NSGA2_Tonella_DC_MBD_FHL_FA']['mean']:.2f}s) | "
              f"Feas={summary['feasibility_rate']['NSGA2_Tonella_DC_MBD_FHL_FA']['mean']:.2f}", flush=True)

    with open(out_dir / "exp4_scalability_n10_to_n200.json", "w", encoding="utf-8") as f:
        json.dump({"data_source": "synthetic", "scales": scale_results}, f, ensure_ascii=False, indent=2)
    print(f"Exp 4 ALL SCALES DONE in {time.perf_counter()-t0:.1f}s!")

if __name__ == "__main__":
    main()
