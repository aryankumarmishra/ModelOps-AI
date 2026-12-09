"""Run the real training pipeline and export comparison metrics for DVC/CI."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    with TemporaryDirectory(prefix="modelops-benchmark-") as directory:
        for name in ("DATABASE_URL", "MLFLOW_TRACKING_URI", "MODELOPS_ARTIFACT_ROOT"):
            os.environ.pop(name, None)
        os.environ["MODELOPS_DATA"] = directory
        from backend.modelops import store
        from backend.modelops.training import ci_train, list_runs

        ci_train()
        with store.engine.connect() as connection:
            model = store.latest(connection, store.models, limit=1)[0]
            dataset = store.get(connection, store.datasets, model["dataset_id"])
        result = {
            "dataset": dataset["name"], "dataset_rows": dataset["rows"], "training_rows": dataset["train_rows"],
            "holdout_rows": dataset["test_rows"], "dataset_sha256": dataset["sha256"], "source_commit": model["git_commit"],
            "selected": model["algorithm"], "approved": model["approved"],
            "runs": [{"algorithm": run["name"], "metrics": run["metrics"], "params": run["params"]}
                     for run in list_runs()],
        }
        Path("benchmark.local.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
