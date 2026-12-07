"""Phase 4 Smart Routing: expand saved_routes.objective for predictive objectives.

Revision ID: 0003_phase4_smart_routing
Revises: 0002_phase2_3dgs_jobs
Create Date: 2026-12-07 22:55:00
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003_phase4_smart_routing"
down_revision: str | None = "0002_phase2_3dgs_jobs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("valid_route_objective", "saved_routes", type_="check")
    op.alter_column(
        "saved_routes",
        "objective",
        existing_type=sa.String(length=20),
        type_=sa.String(length=40),
        existing_nullable=False,
    )
    op.create_check_constraint(
        "valid_route_objective",
        "saved_routes",
        "objective IN ('fastest', 'shortest', 'lowest_predicted_eta', 'balanced_eta_risk')",
    )


def downgrade() -> None:
    op.drop_constraint("valid_route_objective", "saved_routes", type_="check")
    op.execute(
        "UPDATE saved_routes SET objective = 'fastest' "
        "WHERE objective NOT IN ('fastest', 'shortest')"
    )
    op.alter_column(
        "saved_routes",
        "objective",
        existing_type=sa.String(length=40),
        type_=sa.String(length=20),
        existing_nullable=False,
    )
    op.create_check_constraint(
        "valid_route_objective",
        "saved_routes",
        "objective IN ('fastest', 'shortest')",
    )
