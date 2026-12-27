"""
Module 14: Report & Export Generator (CSV, Excel .xlsx, PDF .pdf)
Exports:
  - Final selected prioritization table (rank, req_id, title, priority, dependencies, metrics)
  - Pareto front solutions summary
  - Experimental comparison & statistical evaluation reports
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from .requirements_manager import RequirementsManager
from .nsga2_core import Individual


class ReportGenerator:
    """Exports prioritization results and benchmark comparisons to CSV, Excel, and PDF."""

    @staticmethod
    def build_prioritization_rows(
        solution: Individual,
        idx_to_id: List[str],
        req_manager: RequirementsManager,
    ) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for rank_idx, gene in enumerate(solution.chromosome.tolist(), start=1):
            rid = idx_to_id[int(gene)]
            req = req_manager.get(rid)
            deps_str = ", ".join(f"{d.target_id} ({d.dep_type})" for d in req.dependencies) or "-"
            rows.append({
                "rank": rank_idx,
                "req_id": req.req_id,
                "title": req.title,
                "priority": "" if req.priority is None else str(req.priority),
                "req_type": req.req_type,
                "dependencies": deps_str,
                "stakeholder": req.stakeholder or "-",
                "estimated_effort": "" if req.estimated_effort is None else req.estimated_effort,
                "business_value": "" if req.business_value is None else req.business_value,
            })
        return rows

    @classmethod
    def export_prioritization_csv(
        cls,
        path: str | Path,
        solution: Individual,
        idx_to_id: List[str],
        req_manager: RequirementsManager,
    ) -> str:
        rows = cls.build_prioritization_rows(solution, idx_to_id, req_manager)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return str(path)

    @classmethod
    def export_prioritization_excel(
        cls,
        path: str | Path,
        solution: Individual,
        pareto_front: Sequence[Individual],
        idx_to_id: List[str],
        req_manager: RequirementsManager,
    ) -> str:
        rows = cls.build_prioritization_rows(solution, idx_to_id, req_manager)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        wb = openpyxl.Workbook()

        # Sheet 1: Selected Ranking
        ws = wb.active
        ws.title = "Selected Prioritization"
        header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)

        headers = list(rows[0].keys())
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.fill = header_fill
            c.font = header_font
            c.alignment = Alignment(horizontal="center")

        for r in rows:
            ws.append([r[h] for h in headers])

        # Sheet 2: Solution Objective Metrics
        ws_m = wb.create_sheet("Solution Metrics")
        ws_m.append(["Metric", "Value"])
        ws_m.append(["f1 (Priority Disagreement, norm)", round(solution.objectives[0], 6)])
        ws_m.append(["f2 (Soft Dep Disagreement, norm)", round(solution.objectives[1], 6)])
        ws_m.append(["f3 (Human Pref Disagreement, norm)", round(solution.objectives[2], 6)])
        ws_m.append(["Hard Dependency Violations", solution.hard_violations])
        ws_m.append(["Pareto Rank", solution.rank])
        ws_m.append(["Crowding Distance", "inf" if solution.crowding_distance == float("inf") else round(solution.crowding_distance, 6)])

        # Sheet 3: Full Pareto Front
        ws_p = wb.create_sheet("Pareto Front")
        ws_p.append(["Solution #", "f1_Priority", "f2_SoftDep", "f3_HumanPref", "Hard_Violations", "Order"])
        for i, ind in enumerate(pareto_front, start=1):
            order_str = " > ".join(idx_to_id[int(g)] for g in ind.chromosome.tolist())
            ws_p.append([
                i,
                round(ind.objectives[0], 6),
                round(ind.objectives[1], 6),
                round(ind.objectives[2], 6),
                ind.hard_violations,
                order_str,
            ])

        wb.save(path)
        return str(path)

    @classmethod
    def export_prioritization_pdf(
        cls,
        path: str | Path,
        solution: Individual,
        idx_to_id: List[str],
        req_manager: RequirementsManager,
        project_title: str = "IMORP-NSGA2-DC Prioritization Report",
    ) -> str:
        rows = cls.build_prioritization_rows(solution, idx_to_id, req_manager)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(str(path), pagesize=A4)
        styles = getSampleStyleSheet()
        story = [
            Paragraph(project_title, styles["Title"]),
            Spacer(1, 8),
            Paragraph(
                f"Objectives: f1 (Priority Disagreement) = {solution.objectives[0]:.4f} | "
                f"f2 (Soft Dep Disagreement) = {solution.objectives[1]:.4f} | "
                f"f3 (Human Pref Disagreement) = {solution.objectives[2]:.4f} | "
                f"Hard Violations = {solution.hard_violations}",
                styles["Normal"],
            ),
            Spacer(1, 12),
        ]

        table_data = [["Rank", "ID", "Priority", "Type", "Dependencies"]]
        for r in rows:
            table_data.append([
                str(r["rank"]),
                str(r["req_id"]),
                str(r["priority"]),
                str(r["req_type"]),
                str(r["dependencies"])[:40],
            ])

        tbl = Table(table_data, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6F9")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(tbl)
        doc.build(story)
        return str(path)
