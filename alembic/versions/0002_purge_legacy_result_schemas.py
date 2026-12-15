"""Purge results that predate the current published result contract.

Revision ID: 0002_purge_legacy_results
Revises: 0001_initial
Create Date: 2026-12-16

Legacy envelopes cannot be consumed by the current API and may contain
outdated webhook payloads. Keep the jobs and audit history, remove unsupported
result and delivery rows, and make affected jobs eligible for a fresh run.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_purge_legacy_results"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


CURRENT_RESULT_SCHEMA = "2.0.0"


def upgrade() -> None:
    """Delete stale published data and reset affected job result pointers."""
    bind = op.get_bind()
    results = sa.table(
        "results",
        sa.column("id", sa.Integer),
        sa.column("job_id", sa.String),
        sa.column("result_version", sa.Integer),
        sa.column("is_final", sa.Boolean),
        sa.column("schema_version", sa.String),
    )
    deliveries = sa.table(
        "webhook_deliveries",
        sa.column("job_id", sa.String),
        sa.column("result_version", sa.Integer),
    )
    jobs = sa.table(
        "jobs",
        sa.column("id", sa.String),
        sa.column("latest_result_version", sa.Integer),
        sa.column("is_final", sa.Boolean),
    )

    stale = (
        sa.select(
            results.c.job_id.label("job_id"),
            results.c.result_version.label("result_version"),
        )
        .where(results.c.schema_version != CURRENT_RESULT_SCHEMA)
        .subquery()
    )
    affected_job_ids = list(
        bind.execute(sa.select(sa.distinct(stale.c.job_id))).scalars()
    )

    bind.execute(
        sa.delete(deliveries).where(
            sa.exists(
                sa.select(1)
                .select_from(stale)
                .where(
                    stale.c.job_id == deliveries.c.job_id,
                    stale.c.result_version == deliveries.c.result_version,
                )
            )
        )
    )
    bind.execute(
        sa.delete(results).where(
            results.c.schema_version != CURRENT_RESULT_SCHEMA
        )
    )

    # A job's pointer must not refer to a deleted version. If it has any
    # current-format results left, keep pointing at its newest one. Otherwise
    # set it to version zero so the same document can be extracted afresh.
    for job_id in affected_job_ids:
        latest = bind.execute(
            sa.select(results.c.result_version, results.c.is_final)
            .where(results.c.job_id == job_id)
            .order_by(results.c.result_version.desc())
            .limit(1)
        ).first()
        bind.execute(
            sa.update(jobs)
            .where(jobs.c.id == job_id)
            .values(
                latest_result_version=latest.result_version if latest else 0,
                is_final=latest.is_final if latest else False,
            )
        )


def downgrade() -> None:
    """Purged legacy result payloads cannot be reconstructed."""
    # This is intentionally irreversible: obsolete envelopes and their webhook
    # payloads have been explicitly removed by this data migration.
    pass
