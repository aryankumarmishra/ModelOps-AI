"""Verify the complete lifecycle on a fresh or disposable operator workspace."""

import argparse
import io
import os
import time
from pathlib import Path

import httpx
import numpy as np

from backend.modelops.datasets import inspect_csv, partitions

SAMPLE = Path("data/breast-cancer-wisconsin.csv")
TARGET = "diagnosis"


def wait(client, path, condition, timeout=150):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(path)
        response.raise_for_status()
        status = response.json()
        if condition(status):
            return status
        time.sleep(1)
    raise AssertionError(f"Timed out waiting for {path}: {status}")


def request(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    if response.is_error:
        raise AssertionError(f"{method} {path} returned {response.status_code}: {response.text}")
    return response.json()


def check_job(client, job):
    result = wait(client, f"/api/jobs/{job['id']}", lambda value: value["state"] in {"completed", "failed"})
    assert result["state"] == "completed", result
    assert all(step["status"] == "completed" for step in result["stages"][:-1]), result
    return result


def observe(client, rows, truth):
    return request(client, "POST", "/api/predict/batch", json={"rows": rows, "truth": truth})


def scenario(client):
    probe = request(client, "GET", "/health")
    assert probe["status"] == "operational"
    initial = wait(client, "/api/overview", lambda value: bool(value["production"]))["production"]
    data, schema, labels = inspect_csv(SAMPLE.read_bytes(), TARGET)
    # Change the byte order without changing the underlying feature/label examples.
    content = data.sample(frac=1, random_state=19).to_csv(index=False).encode()
    dataset = request(client, "POST", "/api/datasets/upload",
                      files={"file": ("wisconsin-shuffled.csv", io.BytesIO(content), "text/csv")},
                      data={"target": TARGET})
    assert len(dataset["dvc_hash"]) == 32 and len(dataset["data_git_commit"]) == 40
    assert len(dataset["sha256"]) == 64
    print(f"DVC snapshot {dataset['dvc_hash'][:12]} and data commit {dataset['data_git_commit'][:8]}", flush=True)
    config = {"dataset_id": dataset["id"], "algorithms": ["logistic", "forest", "xgboost"],
              "auto_deploy": False, "trials": 3}
    job = check_job(client, request(client, "POST", "/api/train", json=config))
    registered = next(model for model in request(client, "GET", "/api/models") if model["id"] == job["model_id"])
    assert registered["approved"] and registered["state"] == "candidate"
    runs = [run for run in request(client, "GET", "/api/experiments") if run["job_id"] == job["id"]]
    assert len(runs) == 3 and all(run["metrics"]["f1"] and run["artifact_uri"] for run in runs)
    candidate = request(client, "POST", f"/api/models/{registered['id']}/deploy")
    assert candidate["state"] == "production"
    _, reference = partitions(data, schema, TARGET)
    ref = reference.sample(n=72, random_state=42)
    labels = ref[TARGET].tolist()
    row = ref[list(schema)].iloc[0].to_dict()
    prediction = request(client, "POST", "/api/predict", json={"features": row, "truth": labels[0]})
    assert prediction["model_id"] == candidate["id"] and prediction["predictions"][0]["label"] in labels
    shifted = ref[list(schema)].copy()
    # Inject a controlled shift into real holdout observations to exercise Evidently.
    for key, kind in schema.items():
        if kind == "number":
            shifted[key] += 12 * max(float(np.std(ref[key])), .01)
    response = observe(client, shifted.to_dict("records"), labels)
    assert len(response["predictions"]) == len(ref)
    report = request(client, "GET", "/api/monitoring/drift")
    assert report["state"] == "warning" and report["drift_share"] > .75 and report["performance"]["labeled_rows"] == len(ref) + 1, report
    assert report["quality"]["current"] and report["features"][0]["distribution"], report
    assert report["performance_degraded"], report
    print(f"Evidently drift {report['drift_share']:.0%}, labeled rows {report['performance']['labeled_rows']}", flush=True)
    policy = request(client, "GET", "/api/monitoring/settings")
    request(client, "PUT", "/api/monitoring/settings",
            json={**policy, "auto_retrain": True, "retrain_dataset": dataset["id"], "cooldown_minutes": 2})
    try:
        job_list = wait(client, "/api/jobs", lambda values: any(
            item["reason"] == "drift" and item["created"] > job["created"] for item in values
        ))
        automatic = next(item for item in job_list if item["reason"] == "drift" and item["created"] > job["created"])
        automatic = check_job(client, automatic)
        current = request(client, "GET", "/api/overview")["production"]
        assert current["id"] == automatic["model_id"] and current["incumbent_f1"] is not None, current
        cooldown = client.post("/api/retrain", json=config)
        assert cooldown.status_code == 422 and "cooldown" in cooldown.text
        print(f"Drift retraining promoted v{current['version']}; cooldown verified", flush=True)
    finally:
        request(client, "PUT", "/api/monitoring/settings", json=policy)
    rolled = request(client, "POST", f"/api/models/{initial['id']}/rollback")
    assert rolled["id"] == initial["id"]
    response = observe(client, ref[list(schema)].to_dict("records"), labels)
    assert response["model_id"] == initial["id"]
    metrics = request(client, "GET", "/api/monitoring/metrics")
    assert metrics["requests"] >= 3 and metrics["p95_ms"] >= 0
    releases = request(client, "GET", "/api/deployments")["releases"]
    assert releases[0]["action"] == "rollback"
    assert client.get("/openapi.json").json()["paths"]["/api/predict"]["post"]
    print(f"PASS — rollback v{rolled['version']}, production accuracy {rolled['metrics']['accuracy']:.4f}, "
          f"F1 {rolled['metrics']['f1']:.4f}, {len(runs)} tracked MLflow runs", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:3000")
    args = parser.parse_args()
    headers = {"X-API-Key": os.environ["MODELOPS_API_KEY"]} if os.getenv("MODELOPS_API_KEY") else {}
    with httpx.Client(base_url=args.base, timeout=60, headers=headers) as client:
        scenario(client)


if __name__ == "__main__":
    main()
