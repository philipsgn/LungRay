"""Initial clinical schema: model registry, studies, predictions, HITL reviews, RAG logs, knowledge chunks.

Revision ID: 0001_initial_clinical_schema
Revises:
Create Date: 2026-12-29
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_clinical_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_registry",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=256), nullable=False),
        sa.Column("role", sa.String(length=256), nullable=False, server_default=""),
        sa.Column("checkpoint_path", sa.String(length=512), nullable=False, server_default=""),
        sa.Column("checkpoint_sha256", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("calibration_version", sa.String(length=64), nullable=False, server_default="model_native_uncalibrated"),
        sa.Column("operating_thresholds_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("metrics_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("model_id"),
    )
    op.create_index("ix_model_registry_model_id", "model_registry", ["model_id"], unique=True)

    op.create_table(
        "studies",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("image_sha256", sa.String(length=64), nullable=False),
        sa.Column("filename", sa.String(length=256), nullable=False, server_default="study.png"),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("calibration_version", sa.String(length=64), nullable=False, server_default="model_native_uncalibrated"),
        sa.Column("ood_decision", sa.String(length=64), nullable=False, server_default="UNKNOWN"),
        sa.Column("is_safe", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("energy_score", sa.Float(), nullable=True),
        sa.Column("entropy_score", sa.Float(), nullable=True),
        sa.Column("inference_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("in_lung_energy_ratio", sa.Float(), nullable=True),
        sa.Column("report_status", sa.String(length=32), nullable=False, server_default="BLOCKED"),
        sa.Column("report_is_blocked", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_studies_request_id", "studies", ["request_id"])
    op.create_index("ix_studies_image_sha256", "studies", ["image_sha256"])
    op.create_index("ix_studies_model_id", "studies", ["model_id"])
    op.create_index("ix_studies_is_safe", "studies", ["is_safe"])
    op.create_index("ix_studies_created_at", "studies", ["created_at"])

    op.create_table(
        "study_predictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("study_id", sa.String(length=64), nullable=False),
        sa.Column("head", sa.String(length=16), nullable=False, server_default="head_a"),
        sa.Column("pathology", sa.String(length=64), nullable=False),
        sa.Column("raw_prob", sa.Float(), nullable=False),
        sa.Column("calibrated_prob", sa.Float(), nullable=True),
        sa.Column("triage_threshold", sa.Float(), nullable=True),
        sa.Column("confirm_threshold", sa.Float(), nullable=True),
        sa.Column("threshold_provenance", sa.String(length=64), nullable=False, server_default="model_native_threshold"),
        sa.Column("operating_tier", sa.String(length=16), nullable=False, server_default="NORMAL"),
        sa.ForeignKeyConstraint(["study_id"], ["studies.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_study_predictions_study_id", "study_predictions", ["study_id"])
    op.create_index("ix_study_predictions_pathology", "study_predictions", ["pathology"])
    op.create_index("ix_study_predictions_study_head", "study_predictions", ["study_id", "head"])
    op.create_index("ix_study_predictions_tier", "study_predictions", ["operating_tier"])

    op.create_table(
        "clinician_reviews",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("study_id", sa.String(length=64), nullable=False),
        sa.Column("revision_no", sa.Integer(), nullable=False),
        sa.Column("reviewer_id", sa.String(length=128), nullable=False),
        sa.Column("reviewer_role", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("agreement", sa.String(length=32), nullable=False, server_default="AGREE"),
        sa.Column("impression", sa.Text(), nullable=False, server_default=""),
        sa.Column("overrides_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("hash_version", sa.String(length=16), nullable=False, server_default="v2"),
        sa.Column("prev_hash", sa.String(length=64), nullable=False, server_default="GENESIS"),
        sa.Column("record_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["study_id"], ["studies.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("record_hash"),
    )
    op.create_index("ix_clinician_reviews_study_id", "clinician_reviews", ["study_id"])
    op.create_index("ix_clinician_reviews_status", "clinician_reviews", ["status"])
    op.create_index("ix_clinician_reviews_study_rev", "clinician_reviews", ["study_id", "revision_no"], unique=True)

    op.create_table(
        "rag_audit_logs",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("study_id", sa.String(length=64), nullable=True),
        sa.Column("request_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("question_sha256", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=64), nullable=False),
        sa.Column("synthesis_mode", sa.String(length=64), nullable=False, server_default="offline_extractive"),
        sa.Column("faithfulness_verified", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("hallucination_guard_triggered", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["study_id"], ["studies.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rag_audit_logs_study_id", "rag_audit_logs", ["study_id"])
    op.create_index("ix_rag_audit_logs_request_id", "rag_audit_logs", ["request_id"])
    op.create_index("ix_rag_audit_logs_status", "rag_audit_logs", ["status"])
    op.create_index("ix_rag_audit_logs_created_at", "rag_audit_logs", ["created_at"])

    op.create_table(
        "knowledge_chunks",
        sa.Column("chunk_id", sa.String(length=128), nullable=False),
        sa.Column("disease", sa.String(length=64), nullable=False),
        sa.Column("facet", sa.String(length=32), nullable=False),
        sa.Column("icd10", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("source_doc", sa.String(length=256), nullable=False, server_default=""),
        sa.Column("doc_version", sa.String(length=32), nullable=False, server_default="1.0.0"),
        sa.Column("effective_date", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("citations_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("embedding_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("chunk_id"),
    )
    op.create_index("ix_knowledge_chunks_disease", "knowledge_chunks", ["disease"])
    op.create_index("ix_knowledge_chunks_disease_facet", "knowledge_chunks", ["disease", "facet"])


def downgrade() -> None:
    op.drop_table("knowledge_chunks")
    op.drop_table("rag_audit_logs")
    op.drop_table("clinician_reviews")
    op.drop_table("study_predictions")
    op.drop_table("studies")
    op.drop_table("model_registry")
