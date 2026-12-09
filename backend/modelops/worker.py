import logging
import time

from filelock import FileLock, Timeout

from . import store
from .datasets import sample
from .settings import BOOTSTRAP, DATA
from .training import ALGORITHMS, enqueue, execute, set_stage

LOG = logging.getLogger("modelops.worker")


def bootstrap():
    with store.engine.connect() as connection:
        if store.latest(connection, store.jobs, limit=1):
            return
    dataset = sample()
    with store.engine.begin() as connection:
        # Initial training uses all supported algorithms and the same gate as uploaded data.
        enqueue(connection, dataset, list(ALGORITHMS), 3, True, "bootstrap")


def queue(dataset_id, algorithms, trials, auto_deploy, reason, expected_model=None, grids=None):
    from .settings import MAX_QUEUE

    with FileLock(DATA / "queue.lock", timeout=20), store.engine.begin() as connection:
        dataset = store.get(connection, store.datasets, dataset_id)
        if not dataset:
            raise LookupError("Dataset was not found.")
        active = store.latest(connection, store.jobs, limit=MAX_QUEUE, state="queued")
        active += store.latest(connection, store.jobs, limit=MAX_QUEUE, state="running")
        if len(active) >= MAX_QUEUE:
            raise ValueError("The training queue is full.")
        if expected_model:
            production = store.production(connection)
            if not production or production["id"] != expected_model:
                raise ValueError("Production changed before retraining could start.")
        if reason in {"retrain", "drift"}:
            if any(job["reason"] in {"retrain", "drift"} for job in active):
                raise ValueError("A retraining job is already active.")
            cooldown = store.config(connection)["cooldown_minutes"] * 60
            recent = store.latest(connection, store.jobs, limit=100)
            if any(job["reason"] in {"retrain", "drift"} and store.now() - job["created"] < cooldown
                   for job in recent):
                raise ValueError("Retraining is in its cooldown period.")
        return enqueue(connection, dataset, algorithms, trials, auto_deploy, reason, grids)


def automatic():
    from .monitoring import snapshot

    with store.engine.connect() as connection:
        policy = store.config(connection)
    if not policy["auto_retrain"] or not policy["retrain_dataset"]:
        return
    report = snapshot()
    if report["state"] != "warning":
        return
    try:
        job = queue(policy["retrain_dataset"], list(ALGORITHMS), 3, True, "drift", report["model_id"])
        LOG.info("Drift triggered retraining job %s", job["id"])
    except (ValueError, LookupError) as exc:
        LOG.info("Retraining postponed: %s", exc)


def main():
    store.configure_logs()
    store.initialize()
    with FileLock(DATA / "worker.lock", timeout=0):
        with store.engine.begin() as connection:
            for job in store.latest(connection, store.jobs, state="running"):
                job["message"] = "Training worker restarted before the job completed."
                for stage in job["stages"]:
                    if stage["status"] == "running":
                        stage.update(status="failed", finished=store.now(), message=job["message"])
                store.update(connection, store.jobs, job["id"], job, "failed")
        if BOOTSTRAP:
            for attempt in range(8):
                try:
                    bootstrap()
                    break
                except Exception:
                    if attempt == 7:
                        raise
                    LOG.exception("Bootstrap will retry")
                    time.sleep(3)
        next_monitor = 0.0
        while True:
            with store.engine.begin() as connection:
                queued = store.latest(connection, store.jobs, state="queued", oldest=True, limit=1)
                job = queued[0] if queued else None
                if job:
                    store.update(connection, store.jobs, job["id"], job, "running")
            if job:
                try:
                    execute(job)
                except Exception:
                    LOG.exception("Job %s failed", job["id"])
                    set_stage(job, job["stage"], "Training failed. Review worker logs for details.", "failed")
                    with store.engine.begin() as connection:
                        store.update(connection, store.jobs, job["id"], job, "failed")
            if time.monotonic() >= next_monitor:
                try:
                    automatic()
                except Exception:
                    LOG.exception("Automatic monitoring cycle failed")
                next_monitor = time.monotonic() + 15
            if not job:
                time.sleep(.75)


if __name__ == "__main__":
    try:
        main()
    except Timeout as exc:
        raise SystemExit("This runtime already has a training worker.") from exc
