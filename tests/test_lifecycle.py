from pathlib import Path

from fastapi.testclient import TestClient

from backend.modelops import store
from backend.modelops.api import app
from backend.modelops.datasets import VERSION_ROOT, load_dataset
from backend.modelops.training import execute, tracking


def body(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def finish(job):
    with store.engine.connect() as connection:
        row = store.get(connection, store.jobs, job["id"])
    execute(row)


def test_real_tracking_versioning_quality_gate_and_releases(monkeypatch):
    csv = Path("data/breast-cancer-wisconsin.csv").read_bytes()
    with TestClient(app) as client:
        body(client.get("/health"))
        upload = body(client.post("/api/datasets/upload", data={"target": "diagnosis"},
                                  files={"file": ("dataset.csv", csv, "text/csv")}), 201)
        assert upload["rows"] == 569 and len(upload["dvc_hash"]) == 32
        snapshot = VERSION_ROOT / upload["path"]
        snapshot.unlink()
        assert len(load_dataset(upload)) == 569 and snapshot.exists()
        settings = body(client.get("/api/monitoring/settings"))
        body(client.put("/api/monitoring/settings", json={**settings, "min_f1": 1.0}))
        settings = body(client.get("/api/monitoring/settings"))
        options = {"dataset_id": upload["id"], "algorithms": ["logistic"], "trials": 1, "auto_deploy": True}
        rejected = body(client.post("/api/train", json=options), 202)
        finish(rejected)
        version = body(client.get("/api/models"))[0]
        assert version["state"] == "rejected"
        assert client.post(f"/api/models/{version['id']}/deploy").status_code == 422
        assert client.post("/api/predict", json={"features": {"mean radius": 1}}).status_code == 404

        body(client.put("/api/monitoring/settings", json={**settings, "min_f1": .85}))
        finish(body(client.post("/api/train", json=options), 202))
        production = body(client.get("/api/overview"))["production"]
        assert production["state"] == "production" and production["metrics"]["f1"] >= .85
        finish(body(client.post("/api/train", json={**options, "auto_deploy": False}), 202))
        next_model = body(client.get("/api/models"))[0]
        assert next_model["state"] == "candidate"
        body(client.post(f"/api/models/{next_model['id']}/deploy"))
        restored = body(client.post(f"/api/models/{production['id']}/rollback"))
        assert restored["state"] == "production"
        tracked, _ = tracking()
        assert int(tracked.get_model_version_by_alias("modelops-classifier", "production").version) == restored["version"]
        sample = {key: upload["preview"][0][key] for key in upload["schema"]}
        result = body(client.post("/api/predict/batch", json={"rows": [sample, sample]}))
        assert result["version"] == restored["version"] and len(result["predictions"]) == 2
        assert len(body(client.get("/api/experiments"))) == 3
        assert body(client.get("/api/monitoring/drift"))["state"] == "collecting"
        assert body(client.get("/api/monitoring/metrics"))["requests"] >= 2

        monkeypatch.setattr("backend.modelops.api.API_KEY", "operator-test-key")
        assert client.get("/api/datasets").status_code == 401
        monkeypatch.setattr("backend.modelops.api.VIEWER_KEY", "viewer-test-key")
        viewer = {"X-API-Key": "viewer-test-key"}
        assert client.post("/api/train", headers=viewer, json=options).status_code == 403
        body(client.get("/api/datasets", headers={"X-API-Key": "operator-test-key"}))
