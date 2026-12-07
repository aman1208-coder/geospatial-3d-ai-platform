"""Phase 2 3DGS: reconstruction_jobs, reconstruction_artifacts, and reconstruction_dead_letters.

Revision ID: 0002_phase2_3dgs_jobs
Revises: 0001_phase1_foundation
Create Date: 2026-12-07 09:40:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0002_phase2_3dgs_jobs"
down_revision: str | None = "0001_phase1_foundation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "reconstruction_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("feature_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("visibility", sa.String(length=20), nullable=False, server_default="private"),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="queued"),
        sa.Column("stage", sa.String(length=64), nullable=False, server_default="queued"),
        sa.Column("progress_percent", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "input_format", sa.String(length=32), nullable=False, server_default="images_zip"
        ),
        sa.Column("source_bucket", sa.String(length=128), nullable=False),
        sa.Column("source_key", sa.String(length=512), nullable=False),
        sa.Column("source_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("source_sha256", sa.String(length=64), nullable=False),
        sa.Column("image_count", sa.Integer(), nullable=False),
        sa.Column(
            "has_colmap_poses", sa.Boolean(), nullable=False, server_default=sa.text("false")
        ),
        sa.Column(
            "pipeline_engine",
            sa.String(length=64),
            nullable=False,
            server_default="nerfstudio-splatfacto",
        ),
        sa.Column(
            "pipeline_version", sa.String(length=64), nullable=False, server_default="pending"
        ),
        sa.Column("is_mock", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_retries", sa.Integer(), nullable=False, server_default=sa.text("2")),
        sa.Column("timeout_seconds", sa.Integer(), nullable=False, server_default=sa.text("3600")),
        sa.Column(
            "cancel_requested", sa.Boolean(), nullable=False, server_default=sa.text("false")
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name=op.f("ck_reconstruction_jobs_valid_job_status"),
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'public')",
            name=op.f("ck_reconstruction_jobs_valid_job_visibility"),
        ),
        sa.CheckConstraint(
            "progress_percent >= 0 AND progress_percent <= 100",
            name=op.f("ck_reconstruction_jobs_valid_job_progress_bounds"),
        ),
        sa.ForeignKeyConstraint(
            ["feature_id"],
            ["geo_features.id"],
            name=op.f("fk_reconstruction_jobs_feature_id_geo_features"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["owner_id"],
            ["users.id"],
            name=op.f("fk_reconstruction_jobs_owner_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reconstruction_jobs")),
    )
    op.create_index(
        op.f("ix_reconstruction_jobs_owner_id"),
        "reconstruction_jobs",
        ["owner_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_reconstruction_jobs_feature_id"),
        "reconstruction_jobs",
        ["feature_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_reconstruction_jobs_status"),
        "reconstruction_jobs",
        ["status"],
        unique=False,
    )
    op.create_index(
        "ix_reconstruction_jobs_owner_status",
        "reconstruction_jobs",
        ["owner_id", "status"],
        unique=False,
    )
    op.create_index(
        "uq_reconstruction_jobs_owner_idempotency",
        "reconstruction_jobs",
        ["owner_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )

    op.create_table(
        "reconstruction_artifacts",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_type", sa.String(length=32), nullable=False),
        sa.Column("bucket", sa.String(length=128), nullable=False),
        sa.Column("object_key", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("gaussian_count", sa.Integer(), nullable=True),
        sa.Column("pipeline_engine", sa.String(length=64), nullable=False),
        sa.Column("pipeline_version", sa.String(length=64), nullable=False),
        sa.Column("is_mock", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "artifact_type IN ('ply', 'splat', 'cameras_json', 'preview')",
            name=op.f("ck_reconstruction_artifacts_valid_artifact_type"),
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["reconstruction_jobs.id"],
            name=op.f("fk_reconstruction_artifacts_job_id_reconstruction_jobs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reconstruction_artifacts")),
    )
    op.create_index(
        op.f("ix_reconstruction_artifacts_job_id"),
        "reconstruction_artifacts",
        ["job_id"],
        unique=False,
    )

    op.create_table(
        "reconstruction_dead_letters",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=False),
        sa.Column(
            "payload_snapshot",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("failed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reviewed_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("resolution_notes", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["reconstruction_jobs.id"],
            name=op.f("fk_reconstruction_dead_letters_job_id_reconstruction_jobs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reconstruction_dead_letters")),
    )
    op.create_index(
        op.f("ix_reconstruction_dead_letters_job_id"),
        "reconstruction_dead_letters",
        ["job_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_reconstruction_dead_letters_job_id"),
        table_name="reconstruction_dead_letters",
    )
    op.drop_table("reconstruction_dead_letters")

    op.drop_index(
        op.f("ix_reconstruction_artifacts_job_id"),
        table_name="reconstruction_artifacts",
    )
    op.drop_table("reconstruction_artifacts")

    op.drop_index(
        "uq_reconstruction_jobs_owner_idempotency",
        table_name="reconstruction_jobs",
    )
    op.drop_index(
        "ix_reconstruction_jobs_owner_status",
        table_name="reconstruction_jobs",
    )
    op.drop_index(op.f("ix_reconstruction_jobs_status"), table_name="reconstruction_jobs")
    op.drop_index(op.f("ix_reconstruction_jobs_feature_id"), table_name="reconstruction_jobs")
    op.drop_index(op.f("ix_reconstruction_jobs_owner_id"), table_name="reconstruction_jobs")
    op.drop_table("reconstruction_jobs")
