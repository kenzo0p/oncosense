"""The API's database (SQLModel on SQLite): patients, their assessments and CT jobs.

Patients are stored under a pseudonymous ``code`` (never a real name; see
``api.schemas.PATIENT_CODE``) with age and sex. The database holds per-patient values
(inputs and predicted risks), so it lives in the gitignored ``paths.api_dir`` (or
``LUNGRISK_DATABASE_URL``), never under reports/, and its contents are never logged.
Uploaded scans are not stored: a CT job keeps only its results (and, in the CT jobs
folder, each nodule's patch and Grad-CAM map).

Times are UTC.

Tables are created when missing; a nullable column added to a model later is added to an
existing database too (:func:`add_missing_columns`), so an older database keeps working.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Column, event, inspect, text
from sqlalchemy.engine import Engine, make_url
from sqlmodel import Field, Session, SQLModel, create_engine

JOB_STATUSES = ("queued", "running", "done", "failed")


def utcnow() -> datetime:
    return datetime.now(UTC)


def as_utc(value: datetime | None) -> datetime | None:
    """A stored time as an aware UTC time (a naive one is taken as UTC)."""
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class Patient(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    code: str = Field(index=True, unique=True, max_length=32)  # pseudonymous, never a name
    age: int | None = None
    sex: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Assessment(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    created_at: datetime = Field(default_factory=utcnow, index=True)
    inputs: dict[str, Any] = Field(sa_column=Column(JSON, nullable=False))
    clinical_risk: float
    plco_risk: float | None = None
    ct_score: float | None = None
    fused_risk: float | None = None
    risk_band: str | None = Field(default=None, index=True)
    model_version: str
    # What the API answered besides the numbers above (notes, SHAP values, band cut-offs,
    # runs, warnings), so the assessment can be shown again as it was made. Null for
    # assessments saved before this column existed.
    details: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))


class CTJob(SQLModel, table=True):
    id: str = Field(primary_key=True, max_length=32)  # uuid4 hex
    patient_id: int = Field(foreign_key="patient.id", index=True)
    status: str = Field(default="queued", index=True)  # JOB_STATUSES
    progress: float = 0.0
    error: str | None = None
    result: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)


def _sqlite_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def make_engine(url: str) -> Engine:
    """An engine for ``url`` with the tables created; an SQLite file's folder is made."""
    parsed = make_url(url)
    kwargs: dict[str, Any] = {}
    if parsed.get_backend_name() == "sqlite":
        # One engine is shared by the request threads and the CT job threads.
        kwargs["connect_args"] = {"check_same_thread": False}
        if parsed.database and parsed.database != ":memory:":
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, **kwargs)
    if parsed.get_backend_name() == "sqlite":
        event.listen(engine, "connect", _sqlite_foreign_keys)
    SQLModel.metadata.create_all(engine)
    add_missing_columns(engine)
    return engine


def add_missing_columns(engine: Engine) -> list[str]:
    """Add the models' nullable columns that an existing database's tables lack (as
    ``table.column``, returned). ``create_all`` only creates missing tables. A missing
    column that is not nullable cannot be added to rows that exist: that raises."""
    existing = inspect(engine)
    added = []
    with engine.begin() as connection:
        for table in SQLModel.metadata.sorted_tables:
            if not existing.has_table(table.name):
                continue
            have = {c["name"] for c in existing.get_columns(table.name)}
            for column in table.columns:
                if column.name in have:
                    continue
                if not column.nullable:
                    raise RuntimeError(
                        f"The database's {table.name} table has no {column.name} column, "
                        "which cannot be null: move the old database aside"
                    )
                kind = column.type.compile(dialect=engine.dialect)
                preparer = engine.dialect.identifier_preparer
                connection.execute(
                    text(
                        f"ALTER TABLE {preparer.quote(table.name)} "
                        f"ADD COLUMN {preparer.quote(column.name)} {kind}"
                    )
                )
                added.append(f"{table.name}.{column.name}")
    return added


def fail_unfinished_jobs(engine: Engine) -> int:
    """Mark CT jobs left queued or running by an earlier process as failed."""
    from sqlmodel import col, select

    with Session(engine) as session:
        jobs = session.exec(select(CTJob).where(col(CTJob.status).in_(("queued", "running"))))
        n = 0
        for job in jobs:
            job.status, job.error, job.updated_at = "failed", "The API restarted", utcnow()
            session.add(job)
            n += 1
        session.commit()
    return n
