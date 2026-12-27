"""Relational SQLite/SQLAlchemy ORM models for projects, requirements, preferences, and experiment runs."""
from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship

from .database import Base


def _utcnow():
    return datetime.now(timezone.utc)


class ProjectORM(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    data_source = Column(String(20), default="real")  # "real" or "synthetic"
    created_at = Column(DateTime, default=_utcnow)

    requirements = relationship("RequirementORM", back_populates="project", cascade="all, delete-orphan")
    preferences = relationship("HumanPreferenceORM", back_populates="project", cascade="all, delete-orphan")
    runs = relationship("OptimizationRunORM", back_populates="project", cascade="all, delete-orphan")


class RequirementORM(Base):
    __tablename__ = "requirements"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    req_id = Column(String(64), nullable=False)
    title = Column(String(255), nullable=False)
    description = Column(Text, default="")
    priority = Column(String(32), nullable=True)
    req_type = Column(String(64), default="Functional")
    estimated_effort = Column(Float, nullable=True)
    business_value = Column(Float, nullable=True)
    dependencies = Column(JSON, default=list)  # list of {target_id, dep_type, weight}
    stakeholder = Column(String(128), nullable=True)
    extra_metadata = Column(JSON, default=dict)

    project = relationship("ProjectORM", back_populates="requirements")


class HumanPreferenceORM(Base):
    __tablename__ = "human_preferences"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    req_a = Column(String(64), nullable=False)
    req_b = Column(String(64), nullable=False)
    decision = Column(String(32), nullable=False)  # A_PREFERRED, B_PREFERRED, INSUFFICIENT_INFO
    confidence = Column(Float, default=1.0)
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=_utcnow)

    project = relationship("ProjectORM", back_populates="preferences")


class OptimizationRunORM(Base):
    __tablename__ = "optimization_runs"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    algorithm_name = Column(String(128), nullable=False)
    config_json = Column(JSON, nullable=False)
    pareto_front_json = Column(JSON, nullable=False)
    telemetry_json = Column(JSON, nullable=False)
    metrics_json = Column(JSON, nullable=False)
    seed = Column(Integer, nullable=False)
    evaluations_used = Column(Integer, default=0)
    generations_completed = Column(Integer, default=0)
    human_comparisons = Column(Integer, default=0)
    elapsed_seconds = Column(Float, default=0.0)
    stop_reason = Column(String(64), default="completed")
    created_at = Column(DateTime, default=_utcnow)

    project = relationship("ProjectORM", back_populates="runs")
