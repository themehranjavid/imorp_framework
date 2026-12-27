"""Experiment 2: Deep Crossover Depth Level (NL=1,2,3,4) Ablation (30 seeds, N=20, 12 gens, NC=4)."""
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
    algs_nl = [
        AlgorithmSpec("MBD_FHL_FA_NL1", "nsga2", base_crossover="ox", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=1),
        AlgorithmSpec("MBD_FHL_FA_NL2", "nsga2", base_crossover="ox", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2),
        AlgorithmSpec("MBD_FHL_FA_NL3", "nsga2", base_crossover="ox", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=3),
        AlgorithmSpec("MBD_FHL_FA_NL4", "nsga2", base_crossover="ox", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=4),
    ]
    res = run_parallel_suite(
        n_reqs=20, ds_seed=2046, specs=algs_nl, seeds=seeds_30,
        pop_size=24, max_evals=None, max_gens=12, workers=workers,
    )
    res["stats"] = {
        "hypervolume": run_statistical_comparison(res["runs"], metric="hypervolume", higher_is_better=True),
        "igd_plus": run_statistical_comparison(res["runs"], metric="igd_plus", higher_is_better=False),
        "elapsed_seconds": summarize_metric(res["runs"], metric="elapsed_seconds", higher_is_better=False),
        "evaluations_used": summarize_metric(res["runs"], metric="evaluations_used", higher_is_better=False),
    }
    with open(out_dir / "exp2_nl_ablation_30seeds.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    s = res["stats"]["hypervolume"]
    print(f"Exp 2 DONE in {time.perf_counter()-t0:.1f}s | Friedman HV p={s['friedman']['p_value']:.2e} | Best: {s['control_algorithm']}")
    for alg in ["MBD_FHL_FA_NL1", "MBD_FHL_FA_NL2", "MBD_FHL_FA_NL3", "MBD_FHL_FA_NL4"]:
        hs = s["descriptive"][alg]
        ev = res["stats"]["evaluations_used"][alg]
        tm = res["stats"]["elapsed_seconds"][alg]
        print(f"  {alg}: HV={hs['mean']:.4f}±{hs['std']:.4f} | Evals={ev['mean']:.0f} | Time={tm['mean']:.2f}s")

if __name__ == "__main__":
    main()
