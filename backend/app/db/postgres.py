from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


engine = create_engine(get_settings().database_url, pool_pre_ping=True, pool_size=5, max_overflow=5)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope():
    session: Session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db():
    """FastAPI dependency."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def init_schema() -> None:
    from app.db import models  # noqa: F401  (registers tables)

    Base.metadata.create_all(engine)
    # create_all never alters existing tables, so columns added after the first seed are added here (idempotent)
    with engine.begin() as c:
        for ddl in _COLUMN_MIGRATIONS:
            c.execute(text(ddl))


_COLUMN_MIGRATIONS = [
    "ALTER TABLE eval_questions ADD COLUMN IF NOT EXISTS dataset VARCHAR(40) NOT NULL DEFAULT 'project'",
    "ALTER TABLE eval_questions ADD COLUMN IF NOT EXISTS source_ref JSONB NOT NULL DEFAULT '{}'",
    "ALTER TABLE eval_questions ADD COLUMN IF NOT EXISTS gold_answer TEXT",
    "CREATE INDEX IF NOT EXISTS ix_eval_questions_dataset ON eval_questions (dataset)",
    "ALTER TABLE claim_verdicts ALTER COLUMN verifier TYPE VARCHAR(120)",
]
