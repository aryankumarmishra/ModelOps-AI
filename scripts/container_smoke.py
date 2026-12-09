import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = os.getenv("MODELOPS_BASE_URL", "http://127.0.0.1:3000").rstrip("/")
KEY = os.getenv("MODELOPS_API_KEY", "")


def call(path, payload=None, method=None):
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["X-API-Key"] = KEY
    request = Request(BASE + path, data=None if payload is None else json.dumps(payload).encode(),
                      headers=headers, method=method)
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def example(model):
    dataset = next(item for item in call("/api/datasets") if item["id"] == model["dataset_id"])
    return {key: dataset["preview"][0].get(key) for key in model["schema"]}


def prediction_smoke(model):
    row = example(model)
    response = call("/api/predict", {"features": row})
    assert response["version"] == model["version"], "Unexpected serving version"
    assert response["predictions"][0]["label"] in model["labels"], "Unexpected class label"
    batch = call("/api/predict/batch", {"rows": [row, row]})
    assert len(batch["predictions"]) == 2 and batch["version"] == model["version"]
    print(f"Single and batch prediction verified on v{model['version']}.")


def main():
    for _ in range(90):
        try:
            status = call("/health")
            production = call("/api/overview")["production"] if status["status"] == "operational" else None
        except HTTPError as exc:
            if exc.code not in {502, 503, 504}:
                raise
        except (URLError, TimeoutError):
            pass
        else:
            if production:
                prediction_smoke(production)
                return
        time.sleep(2)
    raise SystemExit("No production model became ready.")


if __name__ == "__main__":
    main()
