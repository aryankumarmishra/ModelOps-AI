import logging
import os
from functools import lru_cache
from time import perf_counter

import mlflow
import mlflow.sklearn
from filelock import FileLock
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import store
from .datasets import load_dataset, partitions
from .settings import ARTIFACT_ROOT, DATA, EXPERIMENT, REGISTRY, SEED, TRACKING

LOG = logging.getLogger("modelops.training")
ALGORITHMS = {
    "logistic": (LogisticRegression(random_state=SEED, max_iter=350), "C", [.1, 1., 10.]),
    "forest": (RandomForestClassifier(random_state=SEED, n_estimators=90, n_jobs=1), "max_depth", [4, 8, 14]),
    "xgboost": (XGBClassifier(random_state=SEED, n_jobs=1, n_estimators=100, tree_method="hist",
                              eval_metric="logloss"), "max_depth", [2, 4, 6]),
}
STAGES = [
    ("validate", "Validate data"), ("version", "Version dataset"), ("prepare", "Preprocess"),
    ("train", "Train models"), ("evaluate", "Evaluate"), ("register", "Register"), ("deploy", "Deploy"),
]


@lru_cache(maxsize=1)
def tracking():
    with FileLock(DATA / "mlflow-init.lock", timeout=60):
        mlflow.set_tracking_uri(TRACKING)
        client = MlflowClient()
        experiment = client.get_experiment_by_name(EXPERIMENT)
        if experiment is None:
            experiment_id = client.create_experiment(
                EXPERIMENT, artifact_location=ARTIFACT_ROOT if not TRACKING.startswith("http") else None,
            )
        else:
            experiment_id = experiment.experiment_id
        try:
            client.get_registered_model(REGISTRY)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            client.create_registered_model(REGISTRY)
        return client, experiment_id


def pipeline(schema, estimator):
    numbers = [name for name, kind in schema.items() if kind == "number"]
    categories = [name for name, kind in schema.items() if kind == "category"]
    numeric = Pipeline([("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="__missing__")),
                            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=64))])
    transform = ColumnTransformer([("numeric", numeric, numbers), ("categorical", categorical, categories)])
    return Pipeline([("features", transform), ("classifier", estimator)])


def scores(actual, predicted, probabilities, n_classes):
    auc = roc_auc_score(actual, probabilities[:, 1]) if n_classes == 2 else roc_auc_score(
        actual, probabilities, multi_class="ovr", average="macro", labels=list(range(n_classes)),
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, average="macro", zero_division=0)),
        "recall": float(recall_score(actual, predicted, average="macro", zero_division=0)),
        "f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "roc_auc": float(auc),
    }


def set_stage(job, stage, message, status="running", finish=False):
    stamp = store.now()
    for step in job["stages"]:
        if step["key"] == stage:
            step.update(status=status, started=stamp, message=message)
            if finish:
                step["finished"] = stamp
            break
        if step["status"] == "running" and status != "failed":
            step.update(status="completed", finished=stamp)
    job["stage"] = stage
    job["message"] = message
    with store.engine.begin() as connection:
        store.update(connection, store.jobs, job["id"], job, "completed" if finish else "running")


def enqueue(connection, dataset, algorithms, trials, deploy, reason, grids=None):
    return store.insert(connection, store.jobs, {
        "dataset_id": dataset["id"], "dataset_name": dataset["name"],
        "algorithms": algorithms, "trials": trials, "grids": grids or {}, "auto_deploy": deploy, "reason": reason,
        "stage": "validate", "message": "Waiting for a CPU worker",
        "stages": [{"key": key, "label": title, "status": "pending"} for key, title in STAGES],
    }, "queued")


def list_runs():
    client, experiment_id = tracking()
    return [{
        "id": run.info.run_id, "name": run.info.run_name, "state": run.info.status.lower(),
        "created": run.info.start_time / 1000, "metrics": run.data.metrics,
        "params": run.data.params, "dataset_id": run.data.tags.get("dataset_id"),
        "dataset_hash": run.data.tags.get("dataset_sha256"), "git_commit": run.data.tags.get("git_commit"),
        "job_id": run.data.tags.get("job_id"), "artifact_uri": run.info.artifact_uri,
    } for run in client.search_runs([experiment_id], max_results=100, order_by=["attributes.start_time DESC"])]


@lru_cache(maxsize=3)
def estimator_for(run_id):
    return mlflow.sklearn.load_model(f"runs:/{run_id}/model")


def change_deployment(model_id, action, source="operator"):
    client, _ = tracking()
    with FileLock(DATA / "deploy.lock", timeout=45):
        old = None
        alias_changed = False
        try:
            with store.engine.begin() as connection:
                model = store.get(connection, store.models, model_id)
                old = store.production(connection)
                if model is None:
                    raise LookupError("Model version was not found.")
                if old and old["id"] == model_id:
                    return old
                if action == "rollback":
                    if model["state"] != "archived":
                        raise ValueError("Choose a previously deployed version for rollback.")
                elif not model["approved"] or model["metrics"]["f1"] < store.config(connection)["min_f1"]:
                    raise ValueError("Model version did not pass the deployment quality gate.")
                estimator_for(model["run_id"])
                if action == "deploy" and model.get("retraining") and old:
                    dataset = store.get(connection, store.datasets, model["dataset_id"])
                    _, held_out = partitions(load_dataset(dataset), dataset["schema"], dataset["target"])
                    label_map = {label: index for index, label in enumerate(model["labels"])}
                    ytest = held_out[dataset["target"]].map(label_map).to_numpy()
                    incumbent = compare_incumbent(old, dataset, held_out, model["labels"], ytest)
                    if incumbent is None or model["metrics"]["f1"] + 1e-12 < incumbent:
                        raise ValueError("The retrained model failed comparison with the current production version.")
                client.set_registered_model_alias(REGISTRY, "production", model["version"])
                alias_changed = True
                if old:
                    store.update(connection, store.models, old["id"], old, "archived")
                store.update(connection, store.models, model_id, model, "production")
                store.pointer(connection, "production", {"model_id": model_id})
                store.insert(connection, store.events, {
                    "action": action, "model_id": model_id, "version": model["version"],
                    "previous_version": old["version"] if old else None, "source": source,
                    "job_id": model["job_id"], "f1": model["metrics"]["f1"],
                    "message": f"Production alias switched to model v{model['version']}.",
                }, "succeeded")
                result = store.get(connection, store.models, model_id)
            return result
        except Exception:
            if alias_changed:
                if old:
                    client.set_registered_model_alias(REGISTRY, "production", old["version"])
                else:
                    client.delete_registered_model_alias(REGISTRY, "production")
            raise


def compare_incumbent(current, dataset, test, labels, ytest):
    if not current:
        return None
    if (current["schema"] != dataset["schema"] or current["labels"] != labels
            or current["target"] != dataset["target"]):
        return None
    estimator = estimator_for(current["run_id"])
    features = test[list(current["schema"])]
    return scores(ytest, estimator.predict(features), estimator.predict_proba(features), len(labels))["f1"]


def execute(job):
    start = perf_counter()
    with store.engine.connect() as connection:
        dataset = store.get(connection, store.datasets, job["dataset_id"])
    set_stage(job, "validate", f"Checking {dataset['name']}")
    frame = load_dataset(dataset)
    set_stage(job, "version", f"DVC snapshot {dataset['dvc_hash'][:12]}")
    set_stage(job, "prepare", "Creating a stable, duplicate-safe holdout split")
    target = dataset["target"]
    train, test = partitions(frame, dataset["schema"], target)
    features = list(dataset["schema"])
    labels = sorted(dataset["labels"])
    label_map = {label: index for index, label in enumerate(labels)}
    ytrain = train[target].map(label_map).to_numpy()
    ytest = test[target].map(label_map).to_numpy()
    client, experiment_id = tracking()
    git = store.revision()
    set_stage(job, "train", f"Tuning {len(job['algorithms'])} algorithms with 3-fold cross-validation")
    results = []
    for algorithm in job["algorithms"]:
        estimator, parameter, options = ALGORITHMS[algorithm]
        selected = (job.get("grids", {}).get(algorithm) or options)[:job["trials"]]
        clock = perf_counter()
        with mlflow.start_run(experiment_id=experiment_id, run_name=algorithm, tags={
            "dataset_id": dataset["id"], "dataset_sha256": dataset["sha256"], "dvc_hash": dataset["dvc_hash"],
            "data_git_commit": dataset["data_git_commit"], "job_id": job["id"], "git_commit": git or "unknown",
        }) as run:
            search = GridSearchCV(pipeline(dataset["schema"], estimator),
                                  {f"classifier__{parameter}": selected}, scoring="f1_macro",
                                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1, error_score="raise")
            search.fit(train[features], ytrain)
            best = search.best_estimator_
            metrics = scores(ytest, best.predict(test[features]), best.predict_proba(test[features]), len(labels))
            metrics.update(duration_seconds=perf_counter() - clock, cv_f1=float(search.best_score_))
            mlflow.log_params({"algorithm": algorithm, "seed": SEED, "cv_folds": 3, "train_rows": len(train),
                               "holdout_rows": len(test), "target": target, **search.best_params_})
            mlflow.log_metrics(metrics)
            mlflow.log_dict({"trials": [{"params": params, "mean_f1": float(score), "std_f1": float(std)}
                                       for params, score, std in zip(search.cv_results_["params"],
                                                                      search.cv_results_["mean_test_score"],
                                                                      search.cv_results_["std_test_score"], strict=True)]},
                            "hyperparameters.json")
            mlflow.log_dict({"schema": dataset["schema"], "labels": labels, "dataset_sha256": dataset["sha256"]},
                            "lineage.json")
            mlflow.sklearn.log_model(best, "model", pip_requirements=[
                "scikit-learn==1.6.1", "xgboost-cpu==2.1.4", "pandas==2.2.3", "numpy==1.26.4",
            ])
            results.append({"algorithm": algorithm, "metrics": metrics, "run_id": run.info.run_id,
                            "params": search.best_params_})
    set_stage(job, "evaluate", "Selecting by cross-validation F1 and applying the held-out quality gate")
    winner = max(results, key=lambda result: result["metrics"]["cv_f1"])
    with store.engine.connect() as connection:
        current = store.production(connection)
        policy = store.config(connection)
    incumbent_f1 = compare_incumbent(current, dataset, test, labels, ytest)
    is_retrain = job["reason"] in {"drift", "retrain"}
    comparable = not current or incumbent_f1 is not None
    passed = winner["metrics"]["f1"] >= policy["min_f1"]
    approved = passed and (not is_retrain or (comparable and (incumbent_f1 is None
                            or winner["metrics"]["f1"] + 1e-12 >= incumbent_f1)))
    reasons = []
    if not passed:
        reasons.append(f"F1 below {policy['min_f1']:.2f}")
    if is_retrain and not comparable:
        reasons.append("Production schema or labels differ")
    if is_retrain and incumbent_f1 is not None and winner["metrics"]["f1"] + 1e-12 < incumbent_f1:
        reasons.append("Candidate F1 fell below production on the same holdout")
    set_stage(job, "register", f"Registering {winner['algorithm']} in MLflow")
    record = mlflow.register_model(f"runs:/{winner['run_id']}/model", REGISTRY)
    with store.engine.begin() as connection:
        model = store.insert(connection, store.models, {
            **winner, "version": int(record.version), "dataset_id": dataset["id"], "dvc_hash": dataset["dvc_hash"],
            "dataset_hash": dataset["sha256"], "data_git_commit": dataset["data_git_commit"],
            "git_commit": git, "schema": dataset["schema"], "target": target, "labels": labels,
            "job_id": job["id"], "approved": approved, "gate": reasons or ["Quality gate passed"],
            "incumbent_f1": incumbent_f1, "retraining": is_retrain,
        }, "candidate" if approved else "rejected")
    job.update(model_id=model["id"], results=results, duration_seconds=perf_counter() - start)
    if approved and job["auto_deploy"]:
        set_stage(job, "deploy", "Switching production after artifact load")
        change_deployment(model["id"], "deploy", job["reason"])
        set_stage(job, "deploy", f"Promoted model v{model['version']} to production", "completed", finish=True)
    else:
        message = "Awaiting operator promotion" if approved else "; ".join(reasons)
        set_stage(job, "deploy", message, "skipped", finish=True)
    LOG.info("Completed job %s with model v%s", job["id"], model["version"])


def ci_train():
    from .datasets import sample

    store.initialize()
    dataset = sample()
    with store.engine.begin() as connection:
        job = enqueue(connection, dataset, list(ALGORITHMS), 3, False, "ci")
    execute(job)
    with store.engine.connect() as connection:
        model = store.get(connection, store.models, job["model_id"])
    print(f"F1={model['metrics']['f1']:.6f}, model v{model['version']}")
    if not model["approved"]:
        raise SystemExit(1)


if __name__ == "__main__":
    if os.getenv("MODELOPS_CI_TRAIN") == "1":
        ci_train()
