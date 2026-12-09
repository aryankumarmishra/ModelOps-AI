import json
import logging
import subprocess
from datetime import UTC, datetime
from uuid import uuid4

from filelock import FileLock
from sqlalchemy import JSON, Column, Float, MetaData, String, Table, create_engine, select

from .settings import DATA, DATABASE, DEFAULT_SETTINGS, ROOT

metadata = MetaData()
engine = create_engine(DATABASE, pool_pre_ping=True)


def table(name):
    return Table(
        "mo_" + name, metadata,
        Column("id", String(64), primary_key=True),
        Column("created", Float, index=True, nullable=False),
        Column("state", String(40), index=True, nullable=False),
        Column("payload", JSON, nullable=False),
    )


datasets = table("datasets")
jobs = table("jobs")
models = table("models")
events = table("deployment_events")
traffic = table("prediction_events")
settings = table("workspace_settings")


def now():
    return datetime.now(UTC).timestamp()


def initialize():
    with FileLock(DATA / "database.lock", timeout=60):
        metadata.create_all(engine)


def insert(connection, entity, payload, state="", identifier=None):
    row = {"id": identifier or uuid4().hex[:12], "created": now(), "state": state, "payload": payload}
    connection.execute(entity.insert().values(**row))
    return unpack(row)


def unpack(row):
    if row is None:
        return None
    return {
        **row["payload"], "id": row["id"], "state": row["state"], "created": row["created"],
        "created_at": datetime.fromtimestamp(row["created"], UTC).isoformat(),
    }


def get(connection, entity, identifier):
    return unpack(connection.execute(select(entity).where(entity.c.id == identifier)).mappings().first())


def latest(connection, entity, limit=100, state=None, oldest=False):
    query = select(entity)
    if state is not None:
        query = query.where(entity.c.state == state)
    order = entity.c.created.asc() if oldest else entity.c.created.desc()
    return [unpack(row) for row in connection.execute(query.order_by(order).limit(limit)).mappings()]


def update(connection, entity, identifier, payload, state=None):
    values = {"payload": {k: v for k, v in payload.items() if k not in {"id", "state", "created", "created_at"}}}
    if state is not None:
        values["state"] = state
    connection.execute(entity.update().where(entity.c.id == identifier).values(**values))


def config(connection):
    row = get(connection, settings, "policy")
    return {**DEFAULT_SETTINGS, **(row["values"] if row else {})}


def production(connection):
    pointer = get(connection, settings, "production")
    return get(connection, models, pointer["model_id"]) if pointer else None


def pointer(connection, namespace, payload):
    if get(connection, settings, namespace):
        update(connection, settings, namespace, payload)
    else:
        insert(connection, settings, payload, identifier=namespace)


def revision():
    import os

    if value := os.getenv("MODELOPS_GIT_SHA") or os.getenv("RAILWAY_GIT_COMMIT_SHA"):
        return value
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


class JSONFormatter(logging.Formatter):
    def format(self, record):
        value = {"time": datetime.now(UTC).isoformat(), "level": record.levelname,
                 "logger": record.name, "message": record.getMessage()}
        if record.exc_info:
            value["exception"] = self.formatException(record.exc_info)
        return json.dumps(value)


def configure_logs():
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger = logging.getLogger("modelops")
    logger.setLevel(logging.INFO)
    logger.handlers[:] = [handler]
    logger.propagate = False
