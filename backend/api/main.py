"""
FastAPI REST API for IMORP-NSGA2-DC
Endpoints:
  - Projects CRUD & Synthetic Benchmark Generation
  - Requirements CRUD + CSV/Excel Import
  - Priority & Dependency Graph inspection + Hard Cycle Detection
  - Interactive Human Pairwise Comparisons + Conflict Detection/Resolution + Smart Next-Pair Elicitation
  - NSGA-II + Deep Crossover Optimization Runner & Run History
  - Experimental Benchmark Results Reader
  - Export Final Prioritization (CSV, Excel .xlsx, PDF .pdf)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
import numpy as np

from backend.db.database import get_db, init_db
from backend.db.models import ProjectORM, RequirementORM, HumanPreferenceORM, OptimizationRunORM
from backend.api.schemas import (
    ProjectCreate,
    SyntheticCreate,
    RequirementIn,
    PreferenceIn,
    ConflictResolveIn,
    OptimizationRequest,
)
from backend.core.requirements_manager import RequirementsManager, Requirement, DependencySpec
from backend.core.priority_graph import PriorityGraphManager
from backend.core.dependency_graph import DependencyGraphManager, HardDependencyCycleError
from backend.core.human_preference import HumanPreferenceManager, PreferenceDecision
from backend.core.nsga2_core import NSGA2Config, Individual
from backend.core.nsga2_engine import NSGA2Engine
from backend.core.interactive_elicitation import InteractiveElicitationEngine
from backend.core.pareto_analyzer import compute_hypervolume, compute_spacing, select_knee_solution
from backend.core.dataset_generator import generate_synthetic_benchmark
from backend.core.report_generator import ReportGenerator

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "experiments" / "results"
EXPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="IMORP-NSGA2-DC API",
    description="Interactive Multi-Objective Requirements Prioritization using NSGA-II and Deep Crossover",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def _load_project_domain(project_id: int, db: Session):
    proj = db.query(ProjectORM).filter(ProjectORM.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="پروژه مورد نظر یافت نشد.")

    mgr = RequirementsManager(project_name=proj.name, data_source=proj.data_source or "real")
    for row in proj.requirements:
        deps = [DependencySpec(**d) for d in (row.dependencies or [])]
        mgr.add(
            Requirement(
                req_id=row.req_id,
                title=row.title,
                description=row.description or "",
                priority=row.priority,
                req_type=row.req_type or "Functional",
                estimated_effort=row.estimated_effort,
                business_value=row.business_value,
                dependencies=deps,
                stakeholder=row.stakeholder,
                metadata=row.extra_metadata or {},
            )
        )

    pgm = PriorityGraphManager.from_requirements(mgr)
    dgm = DependencyGraphManager.from_requirements(mgr, validate_hard_cycles=False)
    hm = HumanPreferenceManager(mgr.ids())
    for p_row in proj.preferences:
        if p_row.req_a in hm.graph and p_row.req_b in hm.graph:
            try:
                hm.record_comparison(
                    p_row.req_a, p_row.req_b, p_row.decision,
                    confidence=p_row.confidence or 1.0,
                    notes=p_row.notes or "",
                    allow_overwrite=True,
                )
            except Exception:
                pass
    return proj, mgr, pgm, dgm, hm


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "framework": "IMORP-NSGA2-DC"}


# ---------- Projects ----------
@app.get("/api/projects")
def list_projects(db: Session = Depends(get_db)):
    projs = db.query(ProjectORM).order_by(ProjectORM.id.desc()).all()
    return [
        {
            "id": p.id,
            "name": p.name,
            "description": p.description,
            "data_source": p.data_source,
            "n_requirements": len(p.requirements),
            "n_preferences": len(p.preferences),
            "n_runs": len(p.runs),
            "created_at": p.created_at.isoformat() if p.created_at else "",
        }
        for p in projs
    ]


@app.post("/api/projects")
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)):
    proj = ProjectORM(name=payload.name, description=payload.description, data_source=payload.data_source)
    db.add(proj)
    db.commit()
    db.refresh(proj)
    return {"id": proj.id, "name": proj.name, "data_source": proj.data_source}


@app.post("/api/projects/synthetic")
def create_synthetic_project(payload: SyntheticCreate, db: Session = Depends(get_db)):
    inst = generate_synthetic_benchmark(
        n_reqs=payload.n_reqs,
        seed=payload.seed,
        hard_dep_density=payload.hard_dep_density,
        soft_dep_density=payload.soft_dep_density,
        conflict_ratio=payload.conflict_ratio,
    )
    proj = ProjectORM(
        name=f"پروژه آزمایشی مصنوعی (N={payload.n_reqs}, Seed={payload.seed})",
        description="مجموعه داده مصنوعی تولیدشده جهت ارزیابی الگوریتم‌ها (متمایز از پروژه واقعی)",
        data_source="synthetic",
    )
    db.add(proj)
    db.flush()

    for r in inst.requirements_manager.all():
        db.add(
            RequirementORM(
                project_id=proj.id,
                req_id=r.req_id,
                title=r.title,
                description=r.description,
                priority=None if r.priority is None else str(r.priority),
                req_type=r.req_type,
                estimated_effort=r.estimated_effort,
                business_value=r.business_value,
                dependencies=[{"target_id": d.target_id, "dep_type": d.dep_type, "weight": d.weight} for d in r.dependencies],
                stakeholder=r.stakeholder,
                extra_metadata=r.metadata,
            )
        )
    for u, v in inst.initial_human_edges:
        db.add(HumanPreferenceORM(project_id=proj.id, req_a=u, req_b=v, decision="A_PREFERRED", confidence=1.0))

    db.commit()
    db.refresh(proj)
    return {"id": proj.id, "name": proj.name, "n_requirements": payload.n_reqs, "data_source": "synthetic"}


# ---------- Requirements ----------
@app.get("/api/projects/{project_id}/requirements")
def get_requirements(project_id: int, q: str = "", db: Session = Depends(get_db)):
    _, mgr, _, _, _ = _load_project_domain(project_id, db)
    reqs = mgr.search(query=q) if q else mgr.all()
    return [r.to_dict() for r in reqs]


@app.post("/api/projects/{project_id}/requirements")
def add_requirement(project_id: int, payload: RequirementIn, db: Session = Depends(get_db)):
    proj = db.query(ProjectORM).filter(ProjectORM.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="پروژه یافت نشد.")
    exists = db.query(RequirementORM).filter(
        RequirementORM.project_id == project_id, RequirementORM.req_id == payload.req_id
    ).first()
    if exists:
        raise HTTPException(status_code=400, detail=f"شناسه نیازمندی '{payload.req_id}' تکراری است.")

    row = RequirementORM(
        project_id=project_id,
        req_id=payload.req_id,
        title=payload.title,
        description=payload.description,
        priority=None if payload.priority is None else str(payload.priority),
        req_type=payload.req_type,
        estimated_effort=payload.estimated_effort,
        business_value=payload.business_value,
        dependencies=[d.model_dump() for d in payload.dependencies],
        stakeholder=payload.stakeholder,
        extra_metadata=payload.metadata,
    )
    db.add(row)
    db.commit()
    return {"status": "created", "req_id": payload.req_id}


@app.put("/api/projects/{project_id}/requirements/{req_id}")
def update_requirement(project_id: int, req_id: str, payload: RequirementIn, db: Session = Depends(get_db)):
    row = db.query(RequirementORM).filter(
        RequirementORM.project_id == project_id, RequirementORM.req_id == req_id
    ).first()
    if not row:
        raise HTTPException(status_code=404, detail="نیازمندی یافت نشد.")
    row.title = payload.title
    row.description = payload.description
    row.priority = None if payload.priority is None else str(payload.priority)
    row.req_type = payload.req_type
    row.estimated_effort = payload.estimated_effort
    row.business_value = payload.business_value
    row.dependencies = [d.model_dump() for d in payload.dependencies]
    row.stakeholder = payload.stakeholder
    row.extra_metadata = payload.metadata
    db.commit()
    return {"status": "updated", "req_id": req_id}


@app.delete("/api/projects/{project_id}/requirements/{req_id}")
def delete_requirement(project_id: int, req_id: str, db: Session = Depends(get_db)):
    row = db.query(RequirementORM).filter(
        RequirementORM.project_id == project_id, RequirementORM.req_id == req_id
    ).first()
    if not row:
        raise HTTPException(status_code=404, detail="نیازمندی یافت نشد.")
    db.delete(row)
    db.commit()
    return {"status": "deleted", "req_id": req_id}


@app.post("/api/projects/{project_id}/import")
async def import_requirements_file(project_id: int, file: UploadFile = File(...), db: Session = Depends(get_db)):
    proj = db.query(ProjectORM).filter(ProjectORM.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="پروژه یافت نشد.")
    suffix = Path(file.filename or "upload.csv").suffix.lower()
    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        if suffix == ".csv":
            mgr = RequirementsManager.from_csv(tmp_path)
        elif suffix in (".xlsx", ".xls"):
            mgr = RequirementsManager.from_excel(tmp_path)
        else:
            raise HTTPException(status_code=400, detail="فرمت فایل باید CSV یا Excel (.xlsx) باشد.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"خطا در خواندن فایل: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    # Replace existing requirements
    db.query(RequirementORM).filter(RequirementORM.project_id == project_id).delete()
    for r in mgr.all():
        db.add(
            RequirementORM(
                project_id=project_id,
                req_id=r.req_id,
                title=r.title,
                description=r.description,
                priority=None if r.priority is None else str(r.priority),
                req_type=r.req_type,
                estimated_effort=r.estimated_effort,
                business_value=r.business_value,
                dependencies=[{"target_id": d.target_id, "dep_type": d.dep_type, "weight": d.weight} for d in r.dependencies],
                stakeholder=r.stakeholder,
                extra_metadata=r.metadata,
            )
        )
    db.commit()
    return {"status": "imported", "count": len(mgr)}


# ---------- Graphs & Cycles ----------
@app.get("/api/projects/{project_id}/graphs")
def get_graphs(project_id: int, db: Session = Depends(get_db)):
    _, mgr, pgm, dgm, hm = _load_project_domain(project_id, db)
    hard_cycles = dgm.detect_hard_cycles()
    soft_cycles = dgm.detect_soft_cycles()
    human_conflicts = hm.detect_conflicts()
    return {
        "nodes": [{"id": r.req_id, "title": r.title, "priority": r.priority} for r in mgr.all()],
        "priority_edges": pgm.edge_list(),
        "dependencies": dgm.edge_list(),
        "human_preferences": hm.edge_list(),
        "hard_cycles": hard_cycles,
        "soft_cycles": soft_cycles,
        "human_conflicts": human_conflicts,
        "can_optimize": len(hard_cycles) == 0 and len(mgr) >= 2,
    }


# ---------- Human Preferences & Smart Next Pair ----------
@app.get("/api/projects/{project_id}/preferences")
def list_preferences(project_id: int, db: Session = Depends(get_db)):
    _, _, _, _, hm = _load_project_domain(project_id, db)
    return {
        "history": hm.history(),
        "edges": hm.edge_list(),
        "conflicts": hm.detect_conflicts(),
        "total_asked": hm.total_asked(),
    }


@app.post("/api/projects/{project_id}/preferences")
def add_preference(project_id: int, payload: PreferenceIn, db: Session = Depends(get_db)):
    _, mgr, _, _, hm = _load_project_domain(project_id, db)
    try:
        res = hm.record_comparison(
            payload.req_a, payload.req_b, payload.decision,
            confidence=payload.confidence, notes=payload.notes,
            allow_overwrite=payload.allow_overwrite,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db.add(
        HumanPreferenceORM(
            project_id=project_id,
            req_a=payload.req_a,
            req_b=payload.req_b,
            decision=payload.decision,
            confidence=payload.confidence,
            notes=payload.notes,
        )
    )
    db.commit()
    return res


@app.post("/api/projects/{project_id}/preferences/resolve-conflict")
def resolve_conflict(project_id: int, payload: ConflictResolveIn, db: Session = Depends(get_db)):
    db.query(HumanPreferenceORM).filter(
        HumanPreferenceORM.project_id == project_id,
        ((HumanPreferenceORM.req_a == payload.source) & (HumanPreferenceORM.req_b == payload.target) & (HumanPreferenceORM.decision == "A_PREFERRED"))
        | ((HumanPreferenceORM.req_a == payload.target) & (HumanPreferenceORM.req_b == payload.source) & (HumanPreferenceORM.decision == "B_PREFERRED")),
    ).delete(synchronize_session=False)
    db.commit()
    _, _, _, _, hm = _load_project_domain(project_id, db)
    return {"remaining_conflicts": hm.detect_conflicts()}


@app.get("/api/projects/{project_id}/next-pair")
def get_next_comparison_pair(
    project_id: int,
    criterion: str = Query("information_gain"),
    top_k: int = Query(5, ge=1, le=20),
    db: Session = Depends(get_db),
):
    proj, mgr, _, dgm, hm = _load_project_domain(project_id, db)
    last_run = (
        db.query(OptimizationRunORM)
        .filter(OptimizationRunORM.project_id == project_id)
        .order_by(OptimizationRunORM.id.desc())
        .first()
    )
    if not last_run or not last_run.pareto_front_json:
        raise HTTPException(status_code=400, detail="ابتدا یک دور بهینه‌سازی اجرا کنید تا جبهه پارتو تشکیل شود.")

    id_to_idx, idx_to_id = mgr.index_maps()
    front_inds = []
    for sol in last_run.pareto_front_json:
        chrom = np.asarray([id_to_idx[rid] for rid in sol["order"]], dtype=np.int32)
        front_inds.append(Individual(chromosome=chrom, objectives=tuple(sol["objectives"])))

    elic = InteractiveElicitationEngine(idx_to_id, dgm.hard_graph, hm, criterion=criterion)
    cands = elic.rank_candidate_pairs(front_inds, top_k=top_k)
    return [
        {
            "req_a": mgr.get(c.req_a).to_dict(),
            "req_b": mgr.get(c.req_b).to_dict(),
            "p_a_before_b": round(c.p_a_before_b, 4),
            "p_b_before_a": round(c.p_b_before_a, 4),
            "ordering_disagreement": round(c.ordering_disagreement, 4),
            "entropy": round(c.entropy, 4),
            "information_gain": round(c.information_gain, 4),
        }
        for c in cands
    ]


# ---------- Optimization ----------
@app.post("/api/projects/{project_id}/optimize")
def run_optimization(project_id: int, req: OptimizationRequest, db: Session = Depends(get_db)):
    _, mgr, pgm, dgm, hm = _load_project_domain(project_id, db)
    if len(mgr) < 2:
        raise HTTPException(status_code=400, detail="حداقل ۲ نیازمندی برای بهینه‌سازی لازم است.")
    try:
        dgm.assert_no_hard_cycles()
    except HardDependencyCycleError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cfg = NSGA2Config(
        pop_size=req.pop_size,
        max_generations=req.max_generations,
        max_evaluations=req.max_evaluations,
        crossover_prob=req.crossover_prob,
        mutation_prob=req.mutation_prob,
        initialization=req.initialization,
        base_crossover=req.base_crossover,
        deep_crossover_scheme=req.deep_crossover_scheme,
        deep_nc=req.deep_nc,
        deep_nl=req.deep_nl,
        mutation_type=req.mutation_type,
        stagnation_generations=req.stagnation_generations,
        min_hv_delta=req.min_hv_delta,
        human_query_budget=hm.total_asked() + req.human_query_budget,
        seed=req.seed,
    )
    engine = NSGA2Engine(
        idx_to_id=mgr.ids(),
        priority_graph=pgm.graph,
        hard_dep_graph=dgm.hard_graph,
        soft_dep_graph=dgm.soft_graph,
        human_manager=hm,
        config=cfg,
        elicitation_criterion=req.elicitation_criterion,
    )
    res = engine.run()
    idx_to_id = mgr.ids()

    pareto_payload = [
        {
            "index": i,
            "objectives": [round(x, 6) for x in ind.objectives],
            "raw_objectives": [round(x, 4) for x in ind.raw_objectives],
            "hard_violations": ind.hard_violations,
            "rank": ind.rank,
            "crowding_distance": None if ind.crowding_distance == float("inf") else round(ind.crowding_distance, 6),
            "order": [idx_to_id[int(g)] for g in ind.chromosome.tolist()],
        }
        for i, ind in enumerate(res.pareto_front)
    ]
    tel_payload = [
        {
            "generation": t.generation,
            "evaluations": t.evaluations,
            "pop_size": t.pop_size,
            "n_non_dominated": t.n_non_dominated,
            "hypervolume": round(t.hypervolume, 6),
            "best_f1": round(t.best_f1, 6),
            "best_f2": round(t.best_f2, 6),
            "best_f3": round(t.best_f3, 6),
            "diversity": round(t.diversity, 6),
            "feasibility_rate": round(t.feasibility_rate, 4),
            "human_comparisons": t.human_comparisons,
            "elapsed_seconds": round(t.elapsed_seconds, 4),
        }
        for t in res.telemetry
    ]
    pts = np.asarray([ind.objectives for ind in res.pareto_front], dtype=np.float64)
    metrics_payload = {
        "hypervolume": round(compute_hypervolume(pts), 6) if len(pts) else 0.0,
        "spacing": round(compute_spacing(pts), 6) if len(pts) > 1 else 0.0,
        "n_pareto": len(res.pareto_front),
        "feasibility_rate": 1.0 if all(ind.hard_violations == 0 for ind in res.pareto_front) else 0.0,
        "knee_index": res.pareto_front.index(select_knee_solution(res.pareto_front)) if res.pareto_front else 0,
    }

    run_orm = OptimizationRunORM(
        project_id=project_id,
        algorithm_name=res.algorithm_name,
        config_json=req.model_dump(),
        pareto_front_json=pareto_payload,
        telemetry_json=tel_payload,
        metrics_json=metrics_payload,
        seed=req.seed,
        evaluations_used=res.evaluations_used,
        generations_completed=res.generations_completed,
        human_comparisons=res.human_comparisons,
        elapsed_seconds=res.elapsed_seconds,
        stop_reason=res.stop_reason,
    )
    db.add(run_orm)
    db.commit()
    db.refresh(run_orm)

    return {
        "run_id": run_orm.id,
        "algorithm_name": run_orm.algorithm_name,
        "metrics": metrics_payload,
        "pareto_front": pareto_payload,
        "telemetry": tel_payload,
        "evaluations_used": res.evaluations_used,
        "generations_completed": res.generations_completed,
        "human_comparisons": res.human_comparisons,
        "elapsed_seconds": round(res.elapsed_seconds, 4),
        "stop_reason": res.stop_reason,
    }


@app.get("/api/projects/{project_id}/runs")
def list_runs(project_id: int, db: Session = Depends(get_db)):
    runs = (
        db.query(OptimizationRunORM)
        .filter(OptimizationRunORM.project_id == project_id)
        .order_by(OptimizationRunORM.id.desc())
        .all()
    )
    return [
        {
            "run_id": r.id,
            "algorithm_name": r.algorithm_name,
            "config": r.config_json,
            "metrics": r.metrics_json,
            "pareto_front": r.pareto_front_json,
            "telemetry": r.telemetry_json,
            "evaluations_used": r.evaluations_used,
            "generations_completed": r.generations_completed,
            "human_comparisons": r.human_comparisons,
            "elapsed_seconds": r.elapsed_seconds,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in runs
    ]


# ---------- Export (CSV, Excel, PDF) ----------
@app.get("/api/projects/{project_id}/runs/{run_id}/export")
def export_prioritization(
    project_id: int,
    run_id: int,
    solution_index: int = Query(0, ge=0),
    fmt: str = Query("csv"),  # csv | xlsx | pdf
    db: Session = Depends(get_db),
):
    proj, mgr, _, _, _ = _load_project_domain(project_id, db)
    run_orm = db.query(OptimizationRunORM).filter(
        OptimizationRunORM.id == run_id, OptimizationRunORM.project_id == project_id
    ).first()
    if not run_orm or not run_orm.pareto_front_json:
        raise HTTPException(status_code=404, detail="نتیجه بهینه‌سازی یافت نشد.")
    if solution_index >= len(run_orm.pareto_front_json):
        raise HTTPException(status_code=400, detail="شاخص راه‌حل نامعتبر است.")

    id_to_idx, idx_to_id = mgr.index_maps()
    pareto_inds = [
        Individual(
            chromosome=np.asarray([id_to_idx[rid] for rid in s["order"]], dtype=np.int32),
            objectives=tuple(s["objectives"]),
            hard_violations=s.get("hard_violations", 0),
            rank=s.get("rank", 1),
            crowding_distance=float("inf") if s.get("crowding_distance") is None else float(s["crowding_distance"]),
        )
        for s in run_orm.pareto_front_json
    ]
    chosen = pareto_inds[solution_index]

    fmt = fmt.lower()
    if fmt == "csv":
        out = EXPORTS_DIR / f"prioritization_p{project_id}_r{run_id}_s{solution_index}.csv"
        ReportGenerator.export_prioritization_csv(out, chosen, idx_to_id, mgr)
    elif fmt in ("xlsx", "excel"):
        out = EXPORTS_DIR / f"prioritization_p{project_id}_r{run_id}_s{solution_index}.xlsx"
        ReportGenerator.export_prioritization_excel(out, chosen, pareto_inds, idx_to_id, mgr)
    elif fmt == "pdf":
        out = EXPORTS_DIR / f"prioritization_p{project_id}_r{run_id}_s{solution_index}.pdf"
        ReportGenerator.export_prioritization_pdf(out, chosen, idx_to_id, mgr, project_title=proj.name)
    else:
        raise HTTPException(status_code=400, detail="فرمت باید csv، xlsx یا pdf باشد.")

    return FileResponse(path=str(out), filename=out.name)


# ---------- Saved Experimental Benchmark Results ----------
@app.get("/api/experiments/results")
def list_experiment_results():
    if not RESULTS_DIR.exists():
        return []
    out = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        out.append({
            "filename": p.name,
            "data_source": data.get("data_source", "synthetic"),
            "n_reqs": data.get("n_reqs"),
            "stats": data.get("stats"),
            "scales": data.get("scales"),
            "query_budget_curve": data.get("query_budget_curve"),
        })
    return out
