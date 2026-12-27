"""
Experiment 3: Interactive Elicitation Efficiency Study (Hypothesis 4, 30 seeds, N=20)
Compares:
  - Query selection strategies at equal budget (Q=10 queries):
      No_Interaction (Q=0), Random_Pair_Query, Smart_Disagreement, Smart_Entropy, Smart_InfoGain, Tonella_IGA_Interactive
  - Query-cost curve (Kendall Tau to Ground Truth vs. Q in {0, 4, 8, 12, 16}) comparing Smart_InfoGain vs Random_Pair_Query.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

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

    # Part A: Strategy Comparison at Q = 12 human queries (30 seeds, N=20, 1200 evals)
    specs_q12 = [
        AlgorithmSpec("NSGA2_Smart_InfoGain", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2, elicitation_criterion="information_gain"),
        AlgorithmSpec("NSGA2_Smart_Entropy", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2, elicitation_criterion="entropy"),
        AlgorithmSpec("NSGA2_Smart_Disagreement", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2, elicitation_criterion="disagreement"),
        AlgorithmSpec("NSGA2_Random_Query", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2, elicitation_criterion="random"),
        AlgorithmSpec("Tonella_Interactive_GA", "tonella_iga", base_crossover="tonella"),
    ]
    res_q12 = run_parallel_suite(
        n_reqs=20, ds_seed=2046, specs=specs_q12, seeds=seeds_30,
        pop_size=26, max_evals=1200, max_gens=120,
        human_budget=12, eval_step=180, q_per_round=2, workers=workers,
    )
    # Also run Q=0 baseline on same seeds
    res_q0 = run_parallel_suite(
        n_reqs=20, ds_seed=2046,
        specs=[AlgorithmSpec("NSGA2_No_Interaction", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2)],
        seeds=seeds_30, pop_size=26, max_evals=1200, max_gens=120, human_budget=0, workers=workers,
    )
    combined_runs = res_q12["runs"] + res_q0["runs"]

    # Part B: Query-Budget Curve (Q in {0, 4, 8, 12, 16}, 15 seeds) Smart_InfoGain vs Random_Query
    curve_data = []
    seeds_15 = list(range(15))
    for q_budget in [0, 4, 8, 12, 16]:
        spec_pair = [
            AlgorithmSpec("Smart_InfoGain", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2, elicitation_criterion="information_gain"),
            AlgorithmSpec("Random_Query", "nsga2", base_crossover="tonella", deep_scheme="mbd_fhl_fa", deep_nc=4, deep_nl=2, elicitation_criterion="random"),
        ]
        ev_step = max(100, 1000 // max(1, (q_budget // 2))) if q_budget > 0 else None
        r_b = run_parallel_suite(
            n_reqs=20, ds_seed=2046, specs=spec_pair, seeds=seeds_15,
            pop_size=26, max_evals=1200, max_gens=120,
            human_budget=q_budget, eval_step=ev_step, q_per_round=2, workers=workers,
        )
        kt_best_s = summarize_metric(r_b["runs"], "kendall_tau_best", higher_is_better=False)
        kt_knee_s = summarize_metric(r_b["runs"], "kendall_tau_knee", higher_is_better=False)
        q_used_s = summarize_metric(r_b["runs"], "human_queries_added", higher_is_better=False)
        curve_data.append({
            "budget": q_budget,
            "kendall_tau_best": kt_best_s,
            "kendall_tau_knee": kt_knee_s,
            "queries_used": q_used_s,
        })

    out = {
        "data_source": "synthetic",
        "n_reqs": 20,
        "seeds_strategy_comparison": seeds_30,
        "human_query_budget": 12,
        "runs": combined_runs,
        "stats": {
            "kendall_tau_best": run_statistical_comparison(combined_runs, "kendall_tau_best", higher_is_better=False),
            "kendall_tau_knee": run_statistical_comparison(combined_runs, "kendall_tau_knee", higher_is_better=False),
            "hypervolume": run_statistical_comparison(combined_runs, "hypervolume", higher_is_better=True),
            "human_queries_added": summarize_metric(combined_runs, "human_queries_added", higher_is_better=False),
        },
        "query_budget_curve": curve_data,
    }
    with open(out_dir / "exp3_interactive_elicitation_30seeds.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Exp 3 DONE in {time.perf_counter()-t0:.1f}s")
    sb = out["stats"]["kendall_tau_best"]
    print(f"Friedman KT_best p={sb['friedman']['p_value']:.2e} | Best: {sb['control_algorithm']}")
    for alg, rnk in sorted(sb["friedman"]["average_ranks"].items(), key=lambda x: x[1]):
        m = sb["descriptive"][alg]
        mk = out["stats"]["kendall_tau_knee"]["descriptive"][alg]
        qu = out["stats"]["human_queries_added"][alg]["mean"]
        print(f"  {alg:26s} | Rank={rnk:.2f} | KT_best={m['mean']:.4f}±{m['std']:.4f} | KT_knee={mk['mean']:.4f} | Queries={qu:.1f}")
    print("\nQuery Budget Curve (15 seeds, KT_best):")
    for row in curve_data:
        b = row["budget"]
        si = row["kendall_tau_best"]["Smart_InfoGain"]["mean"]
        rq = row["kendall_tau_best"]["Random_Query"]["mean"]
        print(f"  Q={b:2d}: Smart_InfoGain={si:.4f} vs Random_Query={rq:.4f}")

if __name__ == "__main__":
    main()
