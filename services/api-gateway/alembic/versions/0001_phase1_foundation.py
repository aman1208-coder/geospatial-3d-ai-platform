"""Phase 1 foundation: PostGIS extension, users, geo_features, saved_routes, and GIST indexes.

Revision ID: 0001_phase1_foundation
Revises: None
Create Date: 2026-12-07 00:25:00
"""

from collections.abc import Sequence

import geoalchemy2
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001_phase1_foundation"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")

    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False, server_default="viewer"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "role IN ('viewer', 'editor', 'admin')",
            name=op.f("ck_users_valid_user_role"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
    )
    op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)

    op.create_table(
        "geo_features",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("category", sa.String(length=80), nullable=False),
        sa.Column("visibility", sa.String(length=20), nullable=False, server_default="public"),
        sa.Column("geom_type", sa.String(length=20), nullable=False),
        sa.Column(
            "geom",
            geoalchemy2.types.Geometry(
                geometry_type="GEOMETRY",
                srid=4326,
                from_text="ST_GeomFromEWKT",
                name="geometry",
                nullable=False,
                spatial_index=False,
            ),
            nullable=False,
        ),
        sa.Column(
            "properties",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("es_indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "visibility IN ('public', 'private')",
            name=op.f("ck_geo_features_valid_feature_visibility"),
        ),
        sa.CheckConstraint(
            "geom_type IN ('Point', 'LineString', 'Polygon')",
            name=op.f("ck_geo_features_valid_feature_geom_type"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_id"],
            ["users.id"],
            name=op.f("fk_geo_features_owner_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_geo_features")),
    )
    op.create_index(op.f("ix_geo_features_owner_id"), "geo_features", ["owner_id"], unique=False)
    op.create_index(op.f("ix_geo_features_category"), "geo_features", ["category"], unique=False)
    op.create_index(
        op.f("ix_geo_features_visibility"), "geo_features", ["visibility"], unique=False
    )
    op.create_index(
        "ix_geo_features_visibility_category",
        "geo_features",
        ["visibility", "category"],
        unique=False,
    )
    op.create_index(
        "ix_geo_features_owner_visibility",
        "geo_features",
        ["owner_id", "visibility"],
        unique=False,
    )
    op.create_index(
        "idx_geo_features_geom",
        "geo_features",
        ["geom"],
        unique=False,
        postgresql_using="gist",
    )

    op.create_table(
        "saved_routes",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("profile", sa.String(length=20), nullable=False),
        sa.Column("objective", sa.String(length=20), nullable=False),
        sa.Column(
            "origin_geom",
            geoalchemy2.types.Geometry(
                geometry_type="POINT",
                srid=4326,
                from_text="ST_GeomFromEWKT",
                name="geometry",
                nullable=False,
                spatial_index=False,
            ),
            nullable=False,
        ),
        sa.Column(
            "destination_geom",
            geoalchemy2.types.Geometry(
                geometry_type="POINT",
                srid=4326,
                from_text="ST_GeomFromEWKT",
                name="geometry",
                nullable=False,
                spatial_index=False,
            ),
            nullable=False,
        ),
        sa.Column(
            "waypoints",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "route_geom",
            geoalchemy2.types.Geometry(
                geometry_type="LINESTRING",
                srid=4326,
                from_text="ST_GeomFromEWKT",
                name="geometry",
                nullable=False,
                spatial_index=False,
            ),
            nullable=False,
        ),
        sa.Column("distance_meters", sa.Float(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("is_mock", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "profile IN ('driving', 'walking', 'cycling')",
            name=op.f("ck_saved_routes_valid_route_profile"),
        ),
        sa.CheckConstraint(
            "objective IN ('fastest', 'shortest')",
            name=op.f("ck_saved_routes_valid_route_objective"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_saved_routes_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_saved_routes")),
    )
    op.create_index(op.f("ix_saved_routes_user_id"), "saved_routes", ["user_id"], unique=False)
    op.create_index(
        "idx_saved_routes_route_geom",
        "saved_routes",
        ["route_geom"],
        unique=False,
        postgresql_using="gist",
    )


def downgrade() -> None:
    op.drop_index("idx_saved_routes_route_geom", table_name="saved_routes")
    op.drop_index(op.f("ix_saved_routes_user_id"), table_name="saved_routes")
    op.drop_table("saved_routes")

    op.drop_index("idx_geo_features_geom", table_name="geo_features")
    op.drop_index("ix_geo_features_owner_visibility", table_name="geo_features")
    op.drop_index("ix_geo_features_visibility_category", table_name="geo_features")
    op.drop_index(op.f("ix_geo_features_visibility"), table_name="geo_features")
    op.drop_index(op.f("ix_geo_features_category"), table_name="geo_features")
    op.drop_index(op.f("ix_geo_features_owner_id"), table_name="geo_features")
    op.drop_table("geo_features")

    op.drop_index(op.f("ix_users_email"), table_name="users")
    op.drop_table("users")
