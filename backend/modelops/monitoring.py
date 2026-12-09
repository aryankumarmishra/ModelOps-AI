import time
from functools import lru_cache

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report
from sqlalchemy import delete

from . import store
from .datasets import load_dataset, partitions
from .settings import MAX_BATCH
from .training import estimator_for


def frame_for(rows, schema, maximum=MAX_BATCH):
    if not 1 <= len(rows) <= maximum:
        raise ValueError(f"Submit between 1 and {maximum} records.")
    fields = set(schema)
    normalized = []
    for i, row in enumerate(rows, start=1):
        if row.keys() - fields:
            raise ValueError(f"Row {i} includes unexpected fields: {', '.join(sorted(row.keys() - fields))}.")
        if not (fields & row.keys()):
            raise ValueError(f"Row {i} needs at least one known feature.")
        item = {}
        for field, kind in schema.items():
            value = row.get(field)
            if value is None:
                item[field] = np.nan
            elif kind == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or abs(value) > 1e18 or not np.isfinite(value):
                    raise ValueError(f"'{field}' must be a finite number or null.")
                item[field] = float(value)
            elif not isinstance(value, str) or len(value) > 512:
                raise ValueError(f"'{field}' must be text up to 512 characters or null.")
            else:
                item[field] = value.strip() or np.nan
        normalized.append(item)
    frame = pd.DataFrame(normalized, columns=list(schema))
    categories = [field for field, kind in schema.items() if kind == "category"]
    return frame.astype({field: object for field in categories})


def infer(rows, truth, record=True):
    started = time.perf_counter()
    with store.engine.connect() as connection:
        model = store.production(connection)
    if not model:
        raise LookupError("Deploy a model before requesting predictions.")
    if truth is not None and (len(rows) != len(truth) or set(truth) - set(model["labels"])):
        raise ValueError("Provide one valid ground-truth label per row.")
    frame = frame_for(rows, model["schema"])
    probabilities = estimator_for(model["run_id"]).predict_proba(frame)
    indices = probabilities.argmax(axis=1)
    labels = model["labels"]
    predictions = [{"label": labels[index], "confidence": float(values[index]),
                    "probabilities": dict(zip(labels, map(float, values), strict=True))}
                   for index, values in zip(indices, probabilities, strict=True)]
    latency = (time.perf_counter() - started) * 1000
    if record:
        with store.engine.begin() as connection:
            for i, row in enumerate(frame.astype(object).where(frame.notna(), None).to_dict("records")):
                store.insert(connection, store.traffic, {
                    "features": row, "prediction": predictions[i]["label"],
                    "truth": truth[i] if truth else None,
                }, model["id"])
            connection.execute(delete(store.traffic).where(store.traffic.c.created < store.now() - 7 * 86400))
            excess = store.traffic.select().with_only_columns(store.traffic.c.id).order_by(
                store.traffic.c.created.desc()).offset(2000).limit(1000)
            connection.execute(delete(store.traffic).where(store.traffic.c.id.in_(excess)))
    return {"model_id": model["id"], "version": model["version"], "predictions": predictions, "latency_ms": latency}


def request_metrics():
    from sqlalchemy import select

    cutoff = store.now() - 86400
    with store.engine.connect() as connection:
        rows = connection.execute(select(store.events).where(
            store.events.c.state == "inference", store.events.c.created >= cutoff,
        ).order_by(store.events.c.created.desc()).limit(10000)).mappings().all()
    latencies = [row["payload"]["latency_ms"] for row in rows]
    failures = sum(row["payload"]["status"] >= 400 for row in rows)
    return {"requests": len(rows), "p50_ms": float(np.percentile(latencies, 50)) if rows else None,
            "p95_ms": float(np.percentile(latencies, 95)) if rows else None,
            "error_rate": failures / len(rows) if rows else None, "window_hours": 24}


def display_number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def distribution(reference, current, kind):
    if kind == "number":
        if reference.dropna().empty:
            return []
        edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, 7)))
        if len(edges) == 1:
            edges = np.array([edges[0] - 1, edges[0] + 1])
        bins = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
        ref_count = np.histogram(reference.dropna(), bins=bins)[0]
        cur_count = np.histogram(current.dropna(), bins=bins)[0]
        labels = [f"≤ {right:.3g}" if not np.isfinite(left) else
                  f"> {left:.3g}" if not np.isfinite(right) else f"{left:.3g}–{right:.3g}"
                  for left, right in zip(bins[:-1], bins[1:], strict=True)]
        if len(labels) == 1:
            labels = ["All values"]
        return [{"label": label, "reference": int(a), "current": int(b)}
                for label, a, b in zip(labels, ref_count, cur_count, strict=True)]
    values = pd.concat([reference, current]).value_counts().head(12).index
    return [{"label": str(value), "reference": int(reference.eq(value).sum()),
             "current": int(current.eq(value).sum())} for value in values]


@lru_cache(maxsize=3)
def report_window(model_id, identifiers):
    with store.engine.connect() as connection:
        model = store.get(connection, store.models, model_id)
        dataset = store.get(connection, store.datasets, model["dataset_id"])
        recent = [store.get(connection, store.traffic, identifier) for identifier in identifiers]
    recent = [row for row in recent if row]
    if not recent:
        return None
    _, reference = partitions(load_dataset(dataset), model["schema"], model["target"])
    reference = reference[list(model["schema"])].copy()
    prediction = "__modelops_prediction"
    while prediction in reference:
        prediction += "_"
    reference[prediction] = [model["labels"][index] for index in estimator_for(model["run_id"]).predict(reference)]
    current = frame_for([row["features"] for row in recent], model["schema"], maximum=500)
    current[prediction] = [row["prediction"] for row in recent]
    mapping = ColumnMapping(target=None, prediction=None,
                            numerical_features=[name for name, kind in model["schema"].items() if kind == "number"],
                            categorical_features=[name for name, kind in model["schema"].items() if kind == "category"]
                            + [prediction])
    drift = Report(metrics=[DataDriftPreset()])
    readable = [column for column in current if current[column].notna().any() and reference[column].notna().any()]
    subset = ColumnMapping(target=None, prediction=None,
                           numerical_features=[key for key in mapping.numerical_features if key in readable],
                           categorical_features=[key for key in mapping.categorical_features if key in readable])
    drift.run(reference_data=reference[readable], current_data=current[readable], column_mapping=subset)
    by_feature = next(part["result"]["drift_by_columns"] for part in drift.as_dict()["metrics"]
                      if "drift_by_columns" in part["result"])
    quality = Report(metrics=[DataQualityPreset()])
    quality.run(reference_data=reference, current_data=current, column_mapping=mapping)
    quality_results = quality.as_dict()["metrics"]
    summary = next(part["result"] for part in quality_results if part["metric"] == "DatasetSummaryMetric")
    fields = []
    for column, kind in {**model["schema"], prediction: "category"}.items():
        detail = by_feature.get(column, {})
        fields.append({"name": "Prediction" if column == prediction else column, "prediction": column == prediction,
                       "score": display_number(detail.get("drift_score")), "drifted": detail.get("drift_detected"),
                       "method": detail.get("stattest_name"), "threshold": detail.get("stattest_threshold"),
                       "missing_current": float(current[column].isna().mean()),
                       "missing_reference": float(reference[column].isna().mean()),
                       "distribution": distribution(reference[column], current[column], kind)})
    labeled = [row for row in recent if row["truth"] is not None]
    performance = None
    if labeled:
        from sklearn.metrics import accuracy_score, f1_score

        actual = [row["truth"] for row in labeled]
        predicted = [row["prediction"] for row in labeled]
        performance = {"labeled_rows": len(labeled), "accuracy": accuracy_score(actual, predicted),
                       "f1": f1_score(actual, predicted, average="macro", zero_division=0),
                       "reference_f1": model["metrics"]["f1"]}
    # Evidently's dataset quality summary includes frame-wide missing/duplicate statistics.
    return {"features": fields, "rows": len(recent), "reference_rows": len(reference),
            "drift_share": sum(bool(field["drifted"]) for field in fields[:-1]) / max(1, sum(
                field["drifted"] is not None for field in fields[:-1])),
            "prediction_drift": fields[-1]["drifted"], "performance": performance,
            "quality": {label: {key: value for key, value in summary.get(label, {}).items() if key in {
                "number_of_rows", "number_of_missing_values", "share_of_missing_values",
                "number_of_duplicated_rows", "share_of_duplicated_rows",
            }} for label in ("current", "reference")}}


def snapshot():
    from sqlalchemy import select

    with store.engine.connect() as connection:
        model = store.production(connection)
        policy = store.config(connection)
        ids = connection.execute(select(store.traffic.c.id).where(
            store.traffic.c.state == (model["id"] if model else ""), store.traffic.c.created >= store.now() - 7 * 86400,
        ).order_by(store.traffic.c.created.desc()).limit(policy["window_size"])).scalars().all()
    base = {"rows": len(ids), "minimum": policy["min_samples"], "threshold": policy["drift_threshold"],
            "state": "collecting", "features": [], "drift_share": None, "model_id": model["id"] if model else None}
    if len(ids) < policy["min_samples"]:
        return base
    report = report_window(model["id"], tuple(ids))
    if not report:
        return base
    performance = report["performance"]
    degraded = None if not performance else performance["reference_f1"] - performance["f1"] >= policy["performance_drop"]
    missing = [field["name"] for field in report["features"] if not field["prediction"]
               and field["missing_current"] - field["missing_reference"] >= policy["missing_increase"]]
    return {**base, **report, "state": "warning" if report["drift_share"] >= policy["drift_threshold"] else "healthy",
            "performance_degraded": degraded, "missing_warnings": missing}
