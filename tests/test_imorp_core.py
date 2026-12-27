"""
Comprehensive Unit, Algorithmic, and Integration Test Suite (Section 13)
Compatible with both `pytest` and Python's built-in `unittest`.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
import networkx as nx
import numpy as np

from backend.core.requirements_manager import RequirementsManager, Requirement, DependencySpec
from backend.core.priority_graph import PriorityGraphManager
from backend.core.dependency_graph import DependencyGraphManager, HardDependencyCycleError
from backend.core.human_preference import HumanPreferenceManager, PreferenceDecision
from backend.core.disagreement import DisagreementCalculator, MultiObjectiveEvaluator, CompiledOrderGraph
from backend.core.population import HardConstraintRepairer, PopulationGenerator
from backend.core.mutation import MutationEngine, MutationType
from backend.core.nsga2_core import (
    Individual,
    NSGA2Config,
    dominates,
    fast_non_dominated_sort,
    assign_crowding_distance,
    select_best_k_pareto,
)
from backend.core.deep_crossover import (
    DeepCrossoverEngine,
    DeepCrossoverScheme,
    BaseCrossoverType,
    tonella_crossover,
    order_crossover_ox,
)
from backend.core.pareto_analyzer import (
    compute_hypervolume,
    compute_igd,
    compute_igd_plus,
    compute_spacing,
    kendall_tau_distance,
)
from backend.core.interactive_elicitation import InteractiveElicitationEngine, SimulatedHumanOracle
from backend.core.nsga2_engine import NSGA2Engine
from backend.core.dataset_generator import generate_synthetic_benchmark
from backend.core.report_generator import ReportGenerator
from backend.core.statistical_eval import run_statistical_comparison


class TestIMORPFramework(unittest.TestCase):

    def _build_small_project(self):
        mgr = RequirementsManager("Test Project", data_source="synthetic")
        mgr.add(Requirement("R1", "Auth", priority="High"))
        mgr.add(Requirement("R2", "Database", priority="Medium"))
        mgr.add(Requirement("R3", "API", priority="High", dependencies=[DependencySpec("R2", "hard")]))
        mgr.add(Requirement("R4", "UI", priority="Low", dependencies=[DependencySpec("R3", "hard"), DependencySpec("R1", "soft")]))
        mgr.add(Requirement("R5", "Reports", priority="Medium", dependencies=[DependencySpec("R2", "hard"), DependencySpec("R4", "soft")]))
        mgr.add(Requirement("R6", "Notifications", priority="Low", dependencies=[DependencySpec("R1", "hard")]))
        pgm = PriorityGraphManager.from_requirements(mgr)
        dgm = DependencyGraphManager.from_requirements(mgr)
        hm = HumanPreferenceManager(mgr.ids())
        return mgr, pgm, dgm, hm

    # 1. Chromosome Validity & Topological Repair
    def test_01_chromosome_validity_and_hard_repair(self):
        mgr, pgm, dgm, _ = self._build_small_project()
        id_to_idx, idx_to_id = mgr.index_maps()
        repairer = HardConstraintRepairer(len(mgr), dgm.hard_graph, id_to_idx)
        pop_gen = PopulationGenerator(len(mgr), id_to_idx, pgm.graph, dgm.hard_graph, dgm.soft_graph, repairer)
        rng = np.random.default_rng(42)

        for pop in (pop_gen.generate_random(30, rng), pop_gen.generate_constraint_aware(30, rng)):
            for chrom in pop:
                self.assertTrue(repairer.is_valid_permutation(chrom))
                self.assertEqual(len(set(chrom.tolist())), len(mgr))
                self.assertTrue(repairer.is_feasible(chrom))
                ordered_ids = [idx_to_id[int(g)] for g in chrom]
                self.assertTrue(dgm.is_hard_feasible(ordered_ids))
                # Specifically verify R2 before R3, R3 before R4, R2 before R5, R1 before R6
                self.assertLess(ordered_ids.index("R2"), ordered_ids.index("R3"))
                self.assertLess(ordered_ids.index("R3"), ordered_ids.index("R4"))
                self.assertLess(ordered_ids.index("R2"), ordered_ids.index("R5"))
                self.assertLess(ordered_ids.index("R1"), ordered_ids.index("R6"))

    # 2. Deep Crossover Validity across ALL 5 Schemes x 2 Base Operators
    def test_02_deep_crossover_all_schemes_and_operators(self):
        mgr, pgm, dgm, hm = self._build_small_project()
        hm.record_comparison("R5", "R6", PreferenceDecision.A_BEFORE_B)
        id_to_idx, _ = mgr.index_maps()
        repairer = HardConstraintRepairer(len(mgr), dgm.hard_graph, id_to_idx)
        evaluator = MultiObjectiveEvaluator(id_to_idx, pgm.graph, dgm.soft_graph, hm.graph, dgm.hard_graph)
        rng = np.random.default_rng(7)

        p1_c = repairer.repair(rng.permutation(len(mgr)).astype(np.int32))
        p2_c = repairer.repair(rng.permutation(len(mgr)).astype(np.int32))
        p1 = Individual(p1_c, *evaluator.evaluate(p1_c))
        p2 = Individual(p2_c, *evaluator.evaluate(p2_c))

        for base_op in BaseCrossoverType:
            for scheme in DeepCrossoverScheme:
                dc = DeepCrossoverEngine(evaluator, repairer, base_operator=base_op, scheme=scheme, nc=4, nl=3)
                children = dc.crossover(p1, p2, rng)
                self.assertEqual(len(children), 2, f"Expected 2 children for {base_op}/{scheme}")
                for ch in children:
                    self.assertTrue(repairer.is_valid_permutation(ch.chromosome), f"Invalid perm for {base_op}/{scheme}")
                    self.assertTrue(repairer.is_feasible(ch.chromosome), f"Infeasible child for {base_op}/{scheme}")
                    self.assertEqual(ch.hard_violations, 0)

    # 3. NSGA-II Dominance, Non-Dominated Sorting, and Crowding Distance (Hand-Verified)
    def test_03_nsga2_dominance_sorting_and_crowding(self):
        # Construct 6 synthetic individuals with exact known fronts and crowding distances
        pts = [
            (0.1, 0.9, 0.5),  # 0: Front 1 (extreme in f1)
            (0.3, 0.5, 0.5),  # 1: Front 1 (interior)
            (0.7, 0.1, 0.5),  # 2: Front 1 (extreme in f2)
            (0.4, 0.6, 0.6),  # 3: Front 2 (dominated by 1)
            (0.8, 0.4, 0.6),  # 4: Front 2 (dominated by 2)
            (0.9, 0.9, 0.9),  # 5: Front 3 (dominated by all above)
        ]
        pop = [Individual(np.arange(3, dtype=np.int32), objectives=p, hard_violations=0) for p in pts]
        self.assertTrue(dominates(pop[1], pop[3]))
        self.assertFalse(dominates(pop[0], pop[1]))
        self.assertFalse(dominates(pop[1], pop[0]))

        fronts = fast_non_dominated_sort(pop)
        self.assertEqual(set(fronts[0]), {0, 1, 2})
        self.assertEqual(set(fronts[1]), {3, 4})
        self.assertEqual(set(fronts[2]), {5})
        self.assertEqual(pop[0].rank, 1)
        self.assertEqual(pop[3].rank, 2)
        self.assertEqual(pop[5].rank, 3)

        assign_crowding_distance(pop, fronts[0])
        self.assertEqual(pop[0].crowding_distance, float("inf"))
        self.assertEqual(pop[2].crowding_distance, float("inf"))
        # Analytical crowding distance for index 1:
        # f1: (0.7 - 0.1) / (0.7 - 0.1) = 1.0
        # f2: (0.9 - 0.1) / (0.9 - 0.1) = 1.0
        # f3: range 0 -> 0.0
        # Total = 2.0
        self.assertAlmostEqual(pop[1].crowding_distance, 2.0, places=9)

        # Constrained dominance: feasible always beats infeasible regardless of objectives
        infeasible = Individual(np.arange(3, dtype=np.int32), objectives=(0.0, 0.0, 0.0), hard_violations=1)
        self.assertTrue(dominates(pop[5], infeasible))
        self.assertFalse(dominates(infeasible, pop[5]))

    # 4. Tonella (2013) Disagreement Manual & Vectorized Equivalence Verification
    def test_04_tonella_disagreement_manual_verification(self):
        # Worked example with transitive closure:
        # Partial order ord2: R1 -> R2 -> R3, and R4 -> R5
        # Transitive closure ord2* = {(R1,R2), (R2,R3), (R1,R3), (R4,R5)} -> 4 ordered pairs.
        ord2 = nx.DiGraph()
        ord2.add_nodes_from(["R1", "R2", "R3", "R4", "R5"])
        ord2.add_edges_from([("R1", "R2"), ("R2", "R3"), ("R4", "R5")])

        # Candidate chromosome total order: [R3, R1, R2, R5, R4]
        # Reversed pairs vs ord2*:
        #   (R1, R3): R3 before R1 -> VIOLATED
        #   (R2, R3): R3 before R2 -> VIOLATED
        #   (R1, R2): R1 before R2 -> satisfied
        #   (R4, R5): R5 before R4 -> VIOLATED
        # Exact Disagreement count MUST be 3, normalized = 3/4 = 0.75.
        chrom_ids = ["R3", "R1", "R2", "R5", "R4"]
        ord1 = DisagreementCalculator.total_order_to_digraph(chrom_ids)
        dis_set = DisagreementCalculator.partial_orders_disagreement_set(ord1, ord2)
        self.assertEqual(dis_set, {("R3", "R1"), ("R3", "R2"), ("R5", "R4")})
        self.assertEqual(DisagreementCalculator.partial_orders_disagreement(ord1, ord2, weighted=False, normalized=False), 3.0)
        self.assertAlmostEqual(DisagreementCalculator.partial_orders_disagreement(ord1, ord2, weighted=False, normalized=True), 0.75)

        # Verify exact match with NumPy-vectorized CompiledOrderGraph
        id_to_idx = {f"R{i}": i - 1 for i in range(1, 6)}
        compiled = CompiledOrderGraph.from_digraph(ord2, id_to_idx, weighted=False)
        chrom_idx = np.asarray([id_to_idx[r] for r in chrom_ids], dtype=np.int32)
        raw, norm = DisagreementCalculator.fast_chromosome_disagreement(chrom_idx, compiled, normalized=True)
        self.assertEqual(raw, 3.0)
        self.assertAlmostEqual(norm, 0.75)

    # 5 & 6. Dependency Semantics & Hard Cycle Detection
    def test_05_and_06_dependency_semantics_and_hard_cycle_detection(self):
        mgr = RequirementsManager("Cycle Test", data_source="synthetic")
        mgr.add(Requirement("A", "Req A", dependencies=[DependencySpec("C", "hard")]))
        mgr.add(Requirement("B", "Req B", dependencies=[DependencySpec("A", "hard")]))
        mgr.add(Requirement("C", "Req C", dependencies=[DependencySpec("B", "hard")]))

        with self.assertRaises(HardDependencyCycleError) as ctx:
            DependencyGraphManager.from_requirements(mgr, validate_hard_cycles=True)
        self.assertGreaterEqual(len(ctx.exception.cycles), 1)

        # Verify NSGA2Engine also refuses to start if passed a cyclic hard graph
        dgm_unchecked = DependencyGraphManager.from_requirements(mgr, validate_hard_cycles=False)
        pgm = PriorityGraphManager.from_requirements(mgr)
        hm = HumanPreferenceManager(mgr.ids())
        with self.assertRaises(ValueError):
            NSGA2Engine(mgr.ids(), pgm.graph, dgm_unchecked.hard_graph, dgm_unchecked.soft_graph, hm, NSGA2Config())

    # 7. Human Preference Recording, Non-Repetition, Conflict Detection, & Objective Update
    def test_07_human_comparisons_no_duplicates_and_conflicts(self):
        mgr, pgm, dgm, hm = self._build_small_project()
        res1 = hm.record_comparison("R1", "R2", PreferenceDecision.A_BEFORE_B, confidence=0.9)
        self.assertFalse(res1["has_conflict"])
        self.assertTrue(hm.has_been_asked("R1", "R2"))
        self.assertTrue(hm.has_been_asked("R2", "R1"))

        # Asking the same pair again without overwrite MUST raise ValueError
        with self.assertRaises(ValueError):
            hm.record_comparison("R2", "R1", PreferenceDecision.A_BEFORE_B)

        # Create intransitive human cycle R1 -> R2 -> R5 -> R1
        hm.record_comparison("R2", "R5", PreferenceDecision.A_BEFORE_B)
        res3 = hm.record_comparison("R5", "R1", PreferenceDecision.A_BEFORE_B)
        self.assertTrue(res3["has_conflict"])
        self.assertGreaterEqual(len(res3["conflicts"]), 1)

        # Resolve conflict
        remaining = hm.resolve_conflict_by_removing_edge("R5", "R1")
        self.assertEqual(len(remaining), 0)

        # Verify elicitation engine never asks already-asked or hard-fixed pairs
        id_to_idx, idx_to_id = mgr.index_maps()
        repairer = HardConstraintRepairer(len(mgr), dgm.hard_graph, id_to_idx)
        evaluator = MultiObjectiveEvaluator(id_to_idx, pgm.graph, dgm.soft_graph, hm.graph, dgm.hard_graph)
        rng = np.random.default_rng(11)
        front = []
        for _ in range(10):
            c = repairer.repair(rng.permutation(len(mgr)).astype(np.int32))
            front.append(Individual(c, *evaluator.evaluate(c)))

        elic = InteractiveElicitationEngine(idx_to_id, dgm.hard_graph, hm, criterion="information_gain")
        cands = elic.rank_candidate_pairs(front, top_k=20)
        for cand in cands:
            self.assertFalse(hm.has_been_asked(cand.req_a, cand.req_b))
            self.assertFalse(hm.is_transitively_implied(cand.req_a, cand.req_b))
            # Hard-fixed pair (R2, R3) must never appear
            self.assertNotEqual({cand.req_a, cand.req_b}, {"R2", "R3"})

    # 8. End-to-End NSGA-II + Deep Crossover Pareto Front Purity Test
    def test_08_pareto_front_purity_and_interactive_integration(self):
        inst = generate_synthetic_benchmark(n_reqs=15, seed=99)
        hm = HumanPreferenceManager(inst.requirements_manager.ids())
        for u, v in inst.initial_human_edges:
            hm.record_comparison(u, v, PreferenceDecision.A_BEFORE_B)
        oracle = SimulatedHumanOracle(inst.ground_truth_order, seed=99)

        cfg = NSGA2Config(
            pop_size=24,
            max_generations=15,
            deep_crossover_scheme="mbd_fhl_fa",
            base_crossover="ox",
            deep_nc=4,
            deep_nl=2,
            human_query_budget=hm.total_asked() + 4,
            interactive_interval=5,
            queries_per_round=2,
            seed=42,
        )
        engine = NSGA2Engine(
            inst.requirements_manager.ids(),
            inst.priority_manager.graph,
            inst.dependency_manager.hard_graph,
            inst.dependency_manager.soft_graph,
            hm,
            cfg,
        )
        res = engine.run(oracle_fn=oracle.query)
        self.assertGreater(len(res.pareto_front), 0)
        self.assertGreater(len(res.elicitation_log), 0)

        # Verify ZERO dominated solutions and ZERO hard violations in final F_1
        for i, a in enumerate(res.pareto_front):
            self.assertEqual(a.hard_violations, 0)
            self.assertTrue(engine.repairer.is_valid_permutation(a.chromosome))
            self.assertTrue(engine.repairer.is_feasible(a.chromosome))
            for j, b in enumerate(res.pareto_front):
                if i != j:
                    self.assertFalse(dominates(b, a), f"Dominated solution found in F1: {b.objectives} dominates {a.objectives}")

    # 9. Exact 3D Hypervolume & Kendall Tau Verification
    def test_09_metrics_analytical_verification(self):
        # Single point (0.2, 0.3, 0.4) with ref (1.0, 1.0, 1.0) -> HV = 0.8 * 0.7 * 0.6 = 0.336
        hv1 = compute_hypervolume([(0.2, 0.3, 0.4)], ref_point=(1.0, 1.0, 1.0))
        self.assertAlmostEqual(hv1, 0.336, places=9)

        # Two points: (0.2, 0.5, 0.5) and (0.5, 0.2, 0.5) wrt (1.0, 1.0, 1.0)
        # In z in [0.5, 1.0] (dz=0.5), 2D area = 0.8*0.5 + 0.5*0.8 - 0.5*0.5 = 0.55 -> HV = 0.275
        hv2 = compute_hypervolume([(0.2, 0.5, 0.5), (0.5, 0.2, 0.5)], ref_point=(1.0, 1.0, 1.0))
        self.assertAlmostEqual(hv2, 0.275, places=9)

        # Kendall Tau: identical -> 0.0, exact reverse -> 1.0
        self.assertAlmostEqual(kendall_tau_distance([0, 1, 2, 3], [0, 1, 2, 3]), 0.0)
        self.assertAlmostEqual(kendall_tau_distance([0, 1, 2, 3], [3, 2, 1, 0]), 1.0)
        self.assertAlmostEqual(kendall_tau_distance([0, 1, 2, 3], [0, 2, 1, 3], normalized=False), 1.0)

    # 10. File I/O (CSV/Excel/JSON) and Report Export (CSV/Excel/PDF)
    def test_10_io_and_report_exports(self):
        mgr, pgm, dgm, hm = self._build_small_project()
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "reqs.csv"
            xlsx_p = Path(tmp) / "reqs.xlsx"
            json_p = Path(tmp) / "reqs.json"
            mgr.to_csv(csv_p)
            mgr.to_excel(xlsx_p)
            mgr.to_json(json_p)

            m_csv = RequirementsManager.from_csv(csv_p)
            m_xlsx = RequirementsManager.from_excel(xlsx_p)
            m_json = RequirementsManager.from_json(json_p)
            self.assertEqual(len(m_csv), len(mgr))
            self.assertEqual(len(m_xlsx), len(mgr))
            self.assertEqual(len(m_json), len(mgr))

            # Run quick optimization and export CSV, Excel, PDF
            cfg = NSGA2Config(pop_size=12, max_generations=5, seed=1)
            eng = NSGA2Engine(mgr.ids(), pgm.graph, dgm.hard_graph, dgm.soft_graph, hm, cfg)
            res = eng.run()
            best = res.pareto_front[0]

            rep_csv = ReportGenerator.export_prioritization_csv(Path(tmp) / "out.csv", best, mgr.ids(), mgr)
            rep_xlsx = ReportGenerator.export_prioritization_excel(Path(tmp) / "out.xlsx", best, res.pareto_front, mgr.ids(), mgr)
            rep_pdf = ReportGenerator.export_prioritization_pdf(Path(tmp) / "out.pdf", best, mgr.ids(), mgr)
            self.assertTrue(os.path.getsize(rep_csv) > 0)
            self.assertTrue(os.path.getsize(rep_xlsx) > 0)
            self.assertTrue(os.path.getsize(rep_pdf) > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
