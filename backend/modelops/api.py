import hashlib
import hmac
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictFloat, StrictInt, StrictStr
from sqlalchemy import delete, func, select
from starlette.concurrency import run_in_threadpool

from . import store
from .datasets import DataError, save_dataset
from .monitoring import infer, request_metrics, snapshot
from .settings import API_KEY, MAX_BATCH, MAX_BYTES, PUBLIC, REGISTRY, ROOT, VIEWER_KEY
from .training import ALGORITHMS, change_deployment, list_runs, tracking
from .worker import queue

LOG = logging.getLogger("modelops.api")
GUEST = PUBLIC and os.getenv("MODELOPS_PUBLIC_READ") == "1"
PROBE = {"api": "online", "database": "online", "tracking": "online"}
api_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@asynccontextmanager
async def lifespan(_app):
    if PUBLIC and len(API_KEY) < 24:
        raise RuntimeError("A public instance needs a MODELOPS_API_KEY of at least 24 characters.")
    store.configure_logs()
    store.initialize()
    if GUEST:
        content = (ROOT / "data" / "breast-cancer-wisconsin.csv").read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        with store.engine.connect() as connection:
            stored = connection.execute(select(store.datasets.c.payload)).scalars()
            if any(row["sha256"] != sha or row["target"] != "diagnosis" for row in stored):
                raise RuntimeError("Guest mode requires a fresh workspace containing only the public sample.")
    yield


app = FastAPI(title="ModelOps AI", version="1.0.0", lifespan=lifespan,
              description="Dataset versioning, reproducible training, model releases, inference, and drift monitoring.")


def same(subject, value):
    return bool(subject and value and hmac.compare_digest(subject, value))


def read_access(key: Annotated[str | None, Depends(api_header)]):
    if not API_KEY and not PUBLIC:
        return "operator"
    if same(key, API_KEY):
        return "operator"
    if same(key, VIEWER_KEY) or (GUEST and key is None):
        return "viewer"
    raise HTTPException(401, "Enter a valid workspace API key.")


def write_access(role: Annotated[str, Depends(read_access)]):
    if role != "operator":
        raise HTTPException(403, "An operator API key is required.")
    return role


RATE = defaultdict(deque)
RATE_LOCK = threading.Lock()


def limited(identity, ceiling, period):
    elapsed = time.monotonic()
    with RATE_LOCK:
        if len(RATE) >= 2048 and identity not in RATE:
            stale = [key for key, values in RATE.items() if not values or values[-1] < elapsed - 600]
            for key in stale:
                del RATE[key]
            if len(RATE) >= 2048:
                return True
        history = RATE[identity]
        while history and history[0] < elapsed - period:
            history.popleft()
        if len(history) >= ceiling:
            return True
        history.append(elapsed)
        return False


def log_api(path, status, elapsed):
    with store.engine.begin() as connection:
        store.insert(connection, store.events, {
            "route": path, "status": status, "latency_ms": elapsed,
        }, "inference")
        connection.execute(delete(store.events).where(store.events.c.state == "inference",
                                                        store.events.c.created < store.now() - 86400))


@app.middleware("http")
async def request_controls(request: Request, call_next):
    path = request.url.path
    started = time.perf_counter()
    if path.startswith("/api/"):
        host = request.client.host if request.client else "unknown"
        authenticated = same(request.headers.get("X-API-Key"), API_KEY)
        expensive = request.method in {"POST", "PUT"} and not path.startswith("/api/predict")
        group = "heavy" if expensive else "api"
        period = 60 if expensive else 10
        ceiling = (18 if expensive else 150) if authenticated or not PUBLIC else (8 if expensive else 70)
        if limited((host, authenticated, group), ceiling, period):
            return JSONResponse({"detail": "Request limit reached. Try again shortly."}, 429,
                                headers={"Retry-After": str(period)})
        if request.method in {"POST", "PUT"}:
            value = request.headers.get("content-length")
            if value is None and request.headers.get("transfer-encoding"):
                return JSONResponse({"detail": "Send a Content-Length header."}, 411)
            maximum = MAX_BYTES + 65536 if path == "/api/datasets/upload" else 1_500_000
            if value and (not value.isdigit() or int(value) > maximum):
                return JSONResponse({"detail": "Request body exceeds the upload limit."}, 413)
    response = await call_next(request)
    if path.startswith("/api/predict"):
        try:
            await run_in_threadpool(log_api, path, response.status_code, (time.perf_counter() - started) * 1000)
        except Exception:
            LOG.exception("Could not persist inference telemetry")
    if path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


class Train(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=64)
    algorithms: list[Literal["logistic", "forest", "xgboost"]] = Field(
        default_factory=lambda: list(ALGORITHMS), min_length=1, max_length=3,
    )
    trials: int = Field(3, ge=1, le=3)
    auto_deploy: bool = False
    grids: dict[Literal["logistic", "forest", "xgboost"], list[StrictInt | StrictFloat]] = Field(
        default_factory=dict, max_length=3,
    )


Value = StrictInt | StrictFloat | StrictStr | None


class Predict(BaseModel):
    features: dict[str, Value] = Field(min_length=1, max_length=60)
    truth: str | None = Field(None, max_length=100)


class Batch(BaseModel):
    rows: list[dict[str, Value]] = Field(min_length=1, max_length=MAX_BATCH)
    truth: list[str] | None = Field(None, max_length=MAX_BATCH)


class Policy(BaseModel):
    min_f1: float = Field(ge=0, le=1)
    drift_threshold: float = Field(gt=0, le=1)
    window_size: int = Field(ge=30, le=500)
    min_samples: int = Field(ge=20, le=500)
    cooldown_minutes: int = Field(ge=1, le=1440)
    auto_retrain: bool
    performance_drop: float = Field(.08, gt=0, le=1)
    missing_increase: float = Field(.10, gt=0, le=1)
    retrain_dataset: str | None = None


class Deploy(BaseModel):
    source: Literal["operator", "github-actions"] = "operator"


def safe(action, *args):
    try:
        return action(*args)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (DataError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        LOG.exception("%s failed", action.__name__)
        raise HTTPException(503, "The service could not complete this request. Check system status.") from exc


def health():
    details = PROBE.copy()
    try:
        with store.engine.connect() as connection:
            connection.execute(select(1))
    except Exception:
        details["database"] = "offline"
    try:
        client, _ = tracking()
        client.get_registered_model(REGISTRY)
    except Exception:
        details["tracking"] = "offline"
    return details


@app.get("/health", tags=["System"])
def get_health(request: Request):
    services = health()
    status = "operational" if all(value == "online" for value in services.values()) else "degraded"
    return JSONResponse({"status": status, "services": services}, 200 if status == "operational" else 503)


@app.get("/api/session", tags=["System"])
def session(role: Annotated[str, Depends(read_access)]):
    return {"role": role, "uploads_enabled": not GUEST}


@app.get("/api/overview", tags=["System"])
def overview(role: Annotated[str, Depends(read_access)]):
    with store.engine.connect() as connection:
        count = connection.scalar(select(func.count()).select_from(store.datasets))
        model = store.production(connection)
        recent = [event for event in store.latest(connection, store.events, state="succeeded", limit=8)]
        jobs = store.latest(connection, store.jobs, limit=20)
    return {"datasets": count, "production": model, "events": recent, "jobs": jobs, "services": health(),
            "request_metrics": request_metrics(), "git_commit": store.revision()}


@app.post("/api/datasets/upload", status_code=201, tags=["Datasets"])
async def upload_dataset(role: Annotated[str, Depends(write_access)], file: UploadFile = File(),
                         target: str = Form(min_length=1, max_length=100)):
    if GUEST:
        raise HTTPException(403, "Custom data uploads are disabled in the public demonstration.")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(422, "Choose a .csv file.")
    try:
        content = await file.read(MAX_BYTES + 1)
        return await run_in_threadpool(safe, save_dataset, content, file.filename, target)
    finally:
        await file.close()


@app.get("/api/datasets", tags=["Datasets"])
def datasets(role: Annotated[str, Depends(read_access)]):
    with store.engine.connect() as connection:
        return store.latest(connection, store.datasets)


def start_training(body, reason):
    for name, values in body.grids.items():
        valid = 1 <= len(values) <= 3 and len(set(values)) == len(values)
        if name == "logistic":
            valid = valid and all(.0001 <= value <= 1000 for value in values)
        else:
            maximum = 12 if name == "xgboost" else 20
            valid = valid and all(isinstance(value, int) and 1 <= value <= maximum for value in values)
        if not valid or name not in body.algorithms:
            raise HTTPException(422, f"Invalid tuning grid for {name}. Submit 1–3 distinct bounded values.")
    return safe(queue, body.dataset_id, list(dict.fromkeys(body.algorithms)), body.trials,
                body.auto_deploy, reason, None, body.grids)


@app.post("/api/train", status_code=202, tags=["Training"])
def train(body: Train, role: Annotated[str, Depends(write_access)]):
    return start_training(body, "manual")


@app.post("/api/retrain", status_code=202, tags=["Training"])
def retrain(body: Train, role: Annotated[str, Depends(write_access)]):
    return start_training(body, "retrain")


@app.get("/api/jobs", tags=["Training"])
def jobs(role: Annotated[str, Depends(read_access)]):
    with store.engine.connect() as connection:
        return store.latest(connection, store.jobs, 50)


@app.get("/api/jobs/{job_id}", tags=["Training"])
def job(job_id: str, role: Annotated[str, Depends(read_access)]):
    with store.engine.connect() as connection:
        result = store.get(connection, store.jobs, job_id)
    if not result:
        raise HTTPException(404, "Training job was not found.")
    return result


@app.get("/api/experiments", tags=["Registry"])
def experiments(role: Annotated[str, Depends(read_access)]):
    return safe(list_runs)


@app.get("/api/models", tags=["Registry"])
def models(role: Annotated[str, Depends(read_access)]):
    with store.engine.connect() as connection:
        return store.latest(connection, store.models)


@app.post("/api/models/{model_id}/deploy", tags=["Registry"])
def deploy(model_id: str, role: Annotated[str, Depends(write_access)], body: Deploy | None = None):
    return safe(change_deployment, model_id, "deploy", body.source if body else "operator")


@app.post("/api/models/{model_id}/rollback", tags=["Registry"])
def rollback(model_id: str, role: Annotated[str, Depends(write_access)]):
    return safe(change_deployment, model_id, "rollback")


@app.post("/api/predict", tags=["Inference"])
def predict(body: Predict, role: Annotated[str, Depends(read_access)]):
    return safe(infer, [body.features], [body.truth] if body.truth is not None else None, role == "operator")


@app.post("/api/predict/batch", tags=["Inference"])
def predict_batch(body: Batch, role: Annotated[str, Depends(read_access)]):
    maximum = MAX_BATCH if role == "operator" else 8
    if len(body.rows) > maximum:
        raise HTTPException(422, f"This session can submit at most {maximum} rows per batch.")
    return safe(infer, body.rows, body.truth, role == "operator")


@app.get("/api/monitoring/drift", tags=["Monitoring"])
def drift(role: Annotated[str, Depends(read_access)]):
    return safe(snapshot)


@app.get("/api/monitoring/metrics", tags=["Monitoring"])
def metrics(role: Annotated[str, Depends(read_access)]):
    return request_metrics()


@app.get("/api/monitoring/settings", tags=["Monitoring"])
def settings(role: Annotated[str, Depends(read_access)]):
    with store.engine.connect() as connection:
        return store.config(connection)


@app.put("/api/monitoring/settings", tags=["Monitoring"])
def update_policy(body: Policy, role: Annotated[str, Depends(write_access)]):
    if body.min_samples > body.window_size:
        raise HTTPException(422, "Minimum samples must fit inside the monitoring window.")
    if body.auto_retrain and not body.retrain_dataset:
        raise HTTPException(422, "Choose a labeled dataset for automatic retraining.")
    with store.engine.begin() as connection:
        if body.retrain_dataset and not store.get(connection, store.datasets, body.retrain_dataset):
            raise HTTPException(404, "Retraining dataset does not exist.")
        store.pointer(connection, "policy", {"values": body.model_dump()})
    return body


@lru_cache(maxsize=2)
def github_history(repository, _minute):
    response = httpx.get(f"https://api.github.com/repos/{repository}/actions/runs",
                         params={"per_page": 10}, timeout=3)
    response.raise_for_status()
    return [{key: item[key] for key in ("id", "name", "status", "conclusion", "html_url", "created_at", "head_sha")}
            for item in response.json().get("workflow_runs", [])]


@app.get("/api/deployments", tags=["Registry"])
def deployments(role: Annotated[str, Depends(read_access)]):
    repository = os.getenv("MODELOPS_GITHUB_REPOSITORY", "")
    actions = []
    reason = "GitHub Actions history is unavailable until a public repository is configured."
    if re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
        try:
            actions = github_history(repository, int(time.time() / 60))
            reason = ""
        except httpx.HTTPError:
            reason = "GitHub Actions history is temporarily unavailable."
    with store.engine.connect() as connection:
        releases = store.latest(connection, store.events, state="succeeded")
    return {"releases": releases, "actions": actions, "actions_message": reason}


@app.get("/api/sample.csv", include_in_schema=False)
def sample_download():
    return FileResponse(ROOT / "data" / "breast-cancer-wisconsin.csv", filename="breast-cancer-wisconsin.csv")


bundle_setting = os.getenv("MODELOPS_SOURCE_BUNDLE")
if bundle_setting:
    @app.get("/modelops-ai.zip", include_in_schema=False)
    def source_bundle():
        bundle = Path(bundle_setting)
        if not bundle.is_file():
            raise HTTPException(404, "The workspace source archive is unavailable.")
        return FileResponse(bundle, filename="modelops-ai.zip", media_type="application/zip")


frontend = Path(os.getenv("MODELOPS_UI", ROOT / "frontend" / "dist"))
if (frontend / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

    @app.get("/{page:path}", include_in_schema=False)
    def dashboard(page: str):
        if page.startswith(("api/", "assets/")):
            raise HTTPException(404)
        return FileResponse(frontend / "index.html")


def main():
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "3000")))


if __name__ == "__main__":
    main()
