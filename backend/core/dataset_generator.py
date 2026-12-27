"""
Synthetic Benchmark Dataset Generator (Section 12.1)
Generates reproducible synthetic requirements prioritization datasets of sizes
N in {10, 20, 50, 100, 200} with:
  - Controlled hard dependency DAG (strictly acyclic!)
  - Controlled soft dependency DAG (partially conflicting with initial priorities to create
    a genuine, non-trivial Pareto trade-off surface)
  - Initial priorities (High / Medium / Low) with realistic noise vs. latent true business priority
  - Initial human preferences (small seed set) + latent Ground-Truth Stakeholder Ordering
    (hard-feasible!) for interactive oracle simulation and Kendall Tau evaluation.
All generated datasets are explicitly labeled `data_source="synthetic"`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import json
import networkx as nx
import numpy as np

from .requirements_manager import RequirementsManager, Requirement, DependencySpec
from .priority_graph import PriorityGraphManager
from .dependency_graph import DependencyGraphManager
from .human_preference import HumanPreferenceManager, PreferenceDecision


@dataclass
class BenchmarkInstance:
    name: str
    n_reqs: int
    seed: int
    data_source: str  # Always "synthetic" for generated benchmarks
    requirements_manager: RequirementsManager
    priority_manager: PriorityGraphManager
    dependency_manager: DependencyGraphManager
    initial_human_edges: List[Tuple[str, str]]
    ground_truth_order: List[str]


def generate_synthetic_benchmark(
    n_reqs: int,
    seed: int = 2026,
    hard_dep_density: float = 0.08,
    soft_dep_density: float = 0.14,
    conflict_ratio: float = 0.45,
    initial_human_pairs: Optional[int] = None,
) -> BenchmarkInstance:
    """
    Create a challenging, strictly acyclic multi-objective requirements benchmark.
    Higher `conflict_ratio` increases genuine conflict between initial priorities,
    soft technical dependencies, and latent human stakeholder preferences.
    """
    rng = np.random.default_rng(seed)
    req_ids = [f"R{i+1:03d}" for i in range(n_reqs)]

    # 1. Construct a topological backbone for hard dependencies (guarantees DAG!)
    hard_backbone = list(rng.permutation(req_ids))
    hard_pos = {rid: idx for idx, rid in enumerate(hard_backbone)}

    # Scale edge probability gracefully with N so large graphs stay realistic (not overly dense)
    max_hard_edges = max(n_reqs // 2, int(round(n_reqs * min(1.8, 0.4 + hard_dep_density * 10))))
    hard_edges: List[Tuple[str, str]] = []
    seen_hard = set()
    attempts = 0
    while len(hard_edges) < max_hard_edges and attempts < max_hard_edges * 20:
        attempts += 1
        i = int(rng.integers(0, n_reqs - 1))
        span = min(n_reqs - 1, i + max(2, int(n_reqs * 0.35)))
        j = int(rng.integers(i + 1, span + 1))
        u, v = hard_backbone[i], hard_backbone[j]
        if (u, v) not in seen_hard:
            seen_hard.add((u, v))
            hard_edges.append((u, v))  # u -> v means v depends on u (u must come before v)

    # 2. Construct conflicting latent orders for (a) initial priorities, (b) soft deps, (c) human ground truth
    # Human ground truth MUST be hard-feasible (we start from a perturbed backbone & topologically sort it)
    hard_g = nx.DiGraph()
    hard_g.add_nodes_from(req_ids)
    for u, v in hard_edges:
        hard_g.add_edge(u, v)

    # Create 3 distinct latent utility vectors with controlled conflict
    base_u = rng.normal(0, 1, size=n_reqs)
    prio_u = base_u + rng.normal(0, 1.0 + 2.0 * conflict_ratio, size=n_reqs)
    soft_u = -conflict_ratio * base_u + rng.normal(0, 1.2, size=n_reqs)
    human_u = 0.4 * base_u - 0.5 * conflict_ratio * prio_u + rng.normal(0, 1.3, size=n_reqs)

    # Ground truth order: topological sort of hard_g breaking ties by descending human_u
    id_to_u = {req_ids[i]: float(human_u[i]) for i in range(n_reqs)}
    in_deg = {rid: hard_g.in_degree(rid) for rid in req_ids}
    avail = [rid for rid in req_ids if in_deg[rid] == 0]
    ground_truth_order: List[str] = []
    while avail:
        avail.sort(key=lambda r: id_to_u[r], reverse=True)
        chosen = avail.pop(0)
        ground_truth_order.append(chosen)
        for nxt in hard_g.successors(chosen):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                avail.append(nxt)
    assert len(ground_truth_order) == n_reqs

    # Soft dependency edges follow soft_u order (creating real trade-offs with priorities & human truth!)
    soft_order = [req_ids[i] for i in np.argsort(-soft_u)]
    max_soft_edges = max(n_reqs, int(round(n_reqs * min(2.5, 0.8 + soft_dep_density * 10))))
    soft_edges: List[Tuple[str, str, float]] = []
    seen_soft = set(seen_hard)
    attempts = 0
    while len(soft_edges) < max_soft_edges and attempts < max_soft_edges * 20:
        attempts += 1
        i = int(rng.integers(0, n_reqs - 1))
        j = int(rng.integers(i + 1, n_reqs))
        u, v = soft_order[i], soft_order[j]
        if (u, v) not in seen_soft and (v, u) not in seen_hard:
            seen_soft.add((u, v))
            w = float(rng.choice([1.0, 1.5, 2.0]))
            soft_edges.append((u, v, w))

    # Build RequirementsManager
    mgr = RequirementsManager(project_name=f"Synthetic_Benchmark_N{n_reqs}", data_source="synthetic")
    dep_map: Dict[str, List[DependencySpec]] = {rid: [] for rid in req_ids}
    for u, v in hard_edges:
        dep_map[v].append(DependencySpec(target_id=u, dep_type="hard", weight=1.0))
    for u, v, w in soft_edges:
        dep_map[v].append(DependencySpec(target_id=u, dep_type="soft", weight=w))

    # Assign categorical priorities (High / Medium / Low) via tertiles of prio_u
    q33, q66 = np.quantile(prio_u, [0.33, 0.67])
    req_types = ["Functional", "Security", "Performance", "Usability", "Integration"]
    stakeholders = ["Product Owner", "Lead Architect", "QA Lead", "End User", "Compliance"]

    for i, rid in enumerate(req_ids):
        if prio_u[i] >= q66:
            p_lbl = "High"
        elif prio_u[i] >= q33:
            p_lbl = "Medium"
        else:
            p_lbl = "Low"
        mgr.add(
            Requirement(
                req_id=rid,
                title=f"نیازمندی مصنوعی {rid}",
                description=f"توضیحات آزمایشی برای نیازمندی {rid} در مجموعه داده مصنوعی با {n_reqs} نیازمندی.",
                priority=p_lbl,
                req_type=str(rng.choice(req_types)),
                estimated_effort=round(float(rng.uniform(2.0, 24.0)), 1),
                business_value=round(float(rng.uniform(10.0, 100.0)), 1),
                dependencies=dep_map[rid],
                stakeholder=str(rng.choice(stakeholders)),
                metadata={"synthetic": True, "benchmark_size": n_reqs, "seed": seed},
            )
        )

    pgm = PriorityGraphManager.from_requirements(mgr)
    dgm = DependencyGraphManager.from_requirements(mgr, validate_hard_cycles=True)

    # Seed a small initial set of human preferences from ground truth (non-hard-implied)
    n_init_human = initial_human_pairs if initial_human_pairs is not None else max(3, min(12, n_reqs // 3))
    hard_tc = dgm.hard_transitive_closure()
    gt_pos = {rid: idx for idx, rid in enumerate(ground_truth_order)}
    init_human_edges: List[Tuple[str, str]] = []
    seen_h = set()
    attempts = 0
    while len(init_human_edges) < n_init_human and attempts < n_init_human * 30:
        attempts += 1
        a, b = rng.choice(req_ids, size=2, replace=False)
        u, v = (a, b) if gt_pos[a] < gt_pos[b] else (b, a)
        if (u, v) not in seen_h and not hard_tc.has_edge(u, v) and not hard_tc.has_edge(v, u):
            seen_h.add((u, v))
            init_human_edges.append((u, v))

    return BenchmarkInstance(
        name=f"synthetic_n{n_reqs}_seed{seed}",
        n_reqs=n_reqs,
        seed=seed,
        data_source="synthetic",
        requirements_manager=mgr,
        priority_manager=pgm,
        dependency_manager=dgm,
        initial_human_edges=init_human_edges,
        ground_truth_order=ground_truth_order,
    )


def save_benchmark_instance(instance: BenchmarkInstance, out_dir: str | Path) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{instance.name}.csv"
    json_path = out / f"{instance.name}_meta.json"
    instance.requirements_manager.to_csv(csv_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": instance.name,
                "n_reqs": instance.n_reqs,
                "seed": instance.seed,
                "data_source": instance.data_source,
                "initial_human_edges": instance.initial_human_edges,
                "ground_truth_order": instance.ground_truth_order,
                "n_hard_deps": instance.dependency_manager.hard_graph.number_of_edges(),
                "n_soft_deps": instance.dependency_manager.soft_graph.number_of_edges(),
                "n_priority_edges": instance.priority_manager.graph.number_of_edges(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return {"csv": str(csv_path), "meta_json": str(json_path)}
