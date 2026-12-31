"""Database engine, session factory, and normalized ORM schema for LungRay.

Supports PostgreSQL (Supabase/Neon) via ``LUNGRAY_DATABASE_URL`` / ``DATABASE_URL``
using ``postgresql+psycopg2://`` (compatible with both SQLAlchemy 1.4 and 2.0)
and defaults to a local SQLite WAL file (``sqlite:///data/lungray.db``) so local
dev and CI run cleanly without an external DB server.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

Base = declarative_base()


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def normalize_database_url(raw_url: str | None = None) -> str:
    """Normalize PostgreSQL URLs to psycopg2 (SQLAlchemy 1.4/2.0 compatible) and default to SQLite WAL."""
    candidate = (
        raw_url
        or os.getenv("LUNGRAY_DATABASE_URL")
        or os.getenv("DATABASE_URL")
        or ""
    ).strip()
    if not candidate:
        db_path = Path("data") / "lungray.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    if candidate.startswith("postgres://"):
        return "postgresql+psycopg2://" + candidate[len("postgres://") :]
    if candidate.startswith("postgresql://"):
        return "postgresql+psycopg2://" + candidate[len("postgresql://") :]
    if candidate.startswith("postgresql+psycopg://"):
        # Avoid NoSuchModuleError on SQLAlchemy 1.4 installations without psycopg3 dialect
        return "postgresql+psycopg2://" + candidate[len("postgresql+psycopg://") :]
    return candidate


def _ensure_sqlite_parent_dir(url: str) -> None:
    if not url.startswith("sqlite:///") or url == "sqlite:///:memory:":
        return
    file_part = url[len("sqlite:///") :]
    if file_part and not file_part.startswith(":memory:"):
        Path(file_part).parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy 1.4/2.0-compatible engine for PostgreSQL or SQLite."""
    url = normalize_database_url(database_url)
    _ensure_sqlite_parent_dir(url)
    is_sqlite = url.startswith("sqlite:")
    is_memory = is_sqlite and ":memory:" in url

    kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": not is_sqlite}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
        if is_memory:
            kwargs["poolclass"] = StaticPool

    engine = create_engine(url, **kwargs)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

    return engine


class ModelRegistryEntry(Base):
    """Registered CADx model checkpoint and calibration manifest."""

    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String(64), unique=True, nullable=False, index=True)
    display_name = Column(String(256), nullable=False)
    role = Column(String(256), nullable=False, default="")
    checkpoint_path = Column(String(512), nullable=False, default="")
    checkpoint_sha256 = Column(String(64), nullable=False, default="")
    calibration_version = Column(String(64), nullable=False, default="model_native_uncalibrated")
    operating_thresholds_json = Column(Text, nullable=False, default="{}")
    metrics_json = Column(Text, nullable=False, default="{}")
    is_active = Column(Boolean, nullable=False, default=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class StudyRecord(Base):
    """Immutable inference record for an analyzed chest X-ray study."""

    __tablename__ = "studies"

    id = Column(String(64), primary_key=True)
    request_id = Column(String(64), nullable=False, default="", index=True)
    image_sha256 = Column(String(64), nullable=False, index=True)
    filename = Column(String(256), nullable=False, default="study.png")
    model_id = Column(String(64), nullable=False, index=True)
    model_version = Column(String(128), nullable=False, default="")
    calibration_version = Column(String(64), nullable=False, default="model_native_uncalibrated")
    ood_decision = Column(String(64), nullable=False, default="UNKNOWN")
    is_safe = Column(Boolean, nullable=False, default=False, index=True)
    energy_score = Column(Float, nullable=True)
    entropy_score = Column(Float, nullable=True)
    inference_ms = Column(Float, nullable=False, default=0.0)
    in_lung_energy_ratio = Column(Float, nullable=True)
    report_status = Column(String(32), nullable=False, default="BLOCKED")
    report_is_blocked = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)

    predictions = relationship(
        "StudyPredictionRecord",
        back_populates="study",
        cascade="all, delete-orphan",
        lazy="select",
    )
    reviews = relationship(
        "ClinicianReviewRecord",
        back_populates="study",
        cascade="all, delete-orphan",
        order_by="ClinicianReviewRecord.revision_no.asc()",
        lazy="select",
    )
    rag_logs = relationship("RagAuditLogRecord", back_populates="study", lazy="select")


class StudyPredictionRecord(Base):
    """Per-pathology probability and operating threshold evaluation with honest provenance."""

    __tablename__ = "study_predictions"
    __table_args__ = (
        Index("ix_study_predictions_study_head", "study_id", "head"),
        Index("ix_study_predictions_tier", "operating_tier"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    study_id = Column(String(64), ForeignKey("studies.id", ondelete="CASCADE"), nullable=False, index=True)
    head = Column(String(16), nullable=False, default="head_a")
    pathology = Column(String(64), nullable=False, index=True)
    raw_prob = Column(Float, nullable=False)
    calibrated_prob = Column(Float, nullable=True)
    triage_threshold = Column(Float, nullable=True)
    confirm_threshold = Column(Float, nullable=True)
    threshold_provenance = Column(String(64), nullable=False, default="model_native_threshold")
    operating_tier = Column(String(16), nullable=False, default="NORMAL")

    study = relationship("StudyRecord", back_populates="predictions")


class ClinicianReviewRecord(Base):
    """Append-only, SHA-256 hash-chained clinician review and HITL feedback."""

    __tablename__ = "clinician_reviews"
    __table_args__ = (
        Index("ix_clinician_reviews_study_rev", "study_id", "revision_no", unique=True),
    )

    id = Column(String(64), primary_key=True)
    study_id = Column(String(64), ForeignKey("studies.id", ondelete="CASCADE"), nullable=False, index=True)
    revision_no = Column(Integer, nullable=False)
    reviewer_id = Column(String(128), nullable=False)
    reviewer_role = Column(String(64), nullable=False)
    status = Column(String(32), nullable=False, index=True)  # DRAFT | SIGNED | OVERRIDDEN
    agreement = Column(String(32), nullable=False, default="AGREE")  # AGREE | PARTIAL | DISAGREE | FALSE_POSITIVE
    impression = Column(Text, nullable=False, default="")
    overrides_json = Column(Text, nullable=False, default="{}")
    hash_version = Column(String(16), nullable=False, default="v2")
    prev_hash = Column(String(64), nullable=False, default="GENESIS")
    record_hash = Column(String(64), nullable=False, unique=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)

    study = relationship("StudyRecord", back_populates="reviews")


class RagAuditLogRecord(Base):
    """Audit trail for every Corrective RAG query executed through the backend."""

    __tablename__ = "rag_audit_logs"

    id = Column(String(64), primary_key=True)
    study_id = Column(String(64), ForeignKey("studies.id", ondelete="SET NULL"), nullable=True, index=True)
    request_id = Column(String(64), nullable=False, default="", index=True)
    question_sha256 = Column(String(64), nullable=False)
    status = Column(String(64), nullable=False, index=True)
    synthesis_mode = Column(String(64), nullable=False, default="offline_extractive")
    faithfulness_verified = Column(Boolean, nullable=False, default=False)
    hallucination_guard_triggered = Column(Boolean, nullable=False, default=False)
    latency_ms = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)

    study = relationship("StudyRecord", back_populates="rag_logs")


class KnowledgeChunkRecord(Base):
    """Versioned guideline knowledge chunk store for persistent hybrid RAG."""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("ix_knowledge_chunks_disease_facet", "disease", "facet"),
    )

    chunk_id = Column(String(128), primary_key=True)
    disease = Column(String(64), nullable=False, index=True)
    facet = Column(String(32), nullable=False)
    icd10 = Column(String(32), nullable=False, default="")
    source_doc = Column(String(256), nullable=False, default="")
    doc_version = Column(String(32), nullable=False, default="1.0.0")
    effective_date = Column(String(32), nullable=False, default="")
    content = Column(Text, nullable=False)
    citations_json = Column(Text, nullable=False, default="[]")
    embedding_json = Column(Text, nullable=False, default="[]")
    content_sha256 = Column(String(64), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


def init_database(engine: Engine, auto_create: bool | None = None) -> sessionmaker:
    """Return a session factory; keep Alembic as schema authority for file-backed DBs.

    - In-memory SQLite (``sqlite:///:memory:``) or explicit ``auto_create=True`` /
      ``LUNGRAY_AUTO_CREATE_SCHEMA=1`` uses ``Base.metadata.create_all``.
    - File-backed SQLite automatically runs ``alembic upgrade head`` when
      ``alembic.ini`` is present and the database is uninitialized, so subsequent
      ``alembic upgrade head`` calls never fail with ``table already exists``.
    - PostgreSQL expects ``alembic upgrade head`` prior to app startup.
    """
    is_sqlite = engine.dialect.name == "sqlite"
    db_url = str(engine.url)
    is_memory = is_sqlite and (":memory:" in db_url or db_url in {"sqlite://", "sqlite:///"})

    if auto_create is None:
        env_flag = os.getenv("LUNGRAY_AUTO_CREATE_SCHEMA", "").strip().lower()
        if env_flag in {"1", "true", "yes"}:
            auto_create = True
        elif env_flag in {"0", "false", "no"}:
            auto_create = False
        else:
            auto_create = is_memory

    if auto_create:
        Base.metadata.create_all(bind=engine)
    elif is_sqlite and not is_memory:
        from sqlalchemy import inspect as sa_inspect

        # Serving profiles may run from a separate checkpoint directory.
        # Keep the database relative to that directory, but load packaged migrations.
        alembic_ini = Path(__file__).resolve().parents[2] / "alembic.ini"
        tables = set(sa_inspect(engine).get_table_names())
        if alembic_ini.is_file() and "alembic_version" not in tables and "studies" not in tables:
            from alembic import command as alembic_command
            from alembic.config import Config as AlembicConfig

            cfg = AlembicConfig(str(alembic_ini))
            cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
            cfg.set_main_option("sqlalchemy.url", db_url)
            alembic_command.upgrade(cfg, "head")

    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)
