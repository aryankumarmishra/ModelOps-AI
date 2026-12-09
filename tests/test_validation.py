from pathlib import Path

import pandas as pd
import pytest

from backend.modelops.datasets import DataError, inspect_csv, partitions
from backend.modelops.monitoring import frame_for
from backend.modelops.training import pipeline
from sklearn.linear_model import LogisticRegression

SAMPLE = Path("data/breast-cancer-wisconsin.csv").read_bytes()


@pytest.mark.parametrize("content, target, message", [
    (b"", "target", "nonempty CSV"),
    (b"x,x\n1,2", "target", "unique headers"),
    (b"x,y\n1,2,3", "y", "Row 2"),
    (b"x,y\n1,2\n", "absent", "match a CSV header"),
    (b"x,y\n1,\n", "y", "labels must be present"),
    (b"x,y\n1,0\x00", "y", "control characters"),
])
def test_invalid_csv(content, target, message):
    with pytest.raises(DataError, match=message):
        inspect_csv(content, target)


def test_holdout_is_stable_and_excludes_duplicates():
    frame, schema, _ = inspect_csv(SAMPLE, "diagnosis")
    train, held = partitions(frame, schema, "diagnosis")
    other = pd.concat([frame, frame.iloc[:15]], ignore_index=True).sample(frac=1, random_state=42)
    other_train, other_held = partitions(other, schema, "diagnosis")
    assert sorted(held.to_records(index=False).tolist()) == sorted(other_held.to_records(index=False).tolist())
    assert len(train) == len(other_train) and len(train) + len(held) == len(frame)


def test_conflicting_duplicate_is_rejected():
    frame, schema, _ = inspect_csv(SAMPLE, "diagnosis")
    row = frame.iloc[[0]].copy()
    row["diagnosis"] = "benign" if row["diagnosis"].iloc[0] == "malignant" else "malignant"
    with pytest.raises(DataError, match="conflicting labels"):
        partitions(pd.concat([frame, row]), schema, "diagnosis")


def test_inference_accepts_missing_and_unknown_categories():
    schema = {"mass": "number", "color": "category"}
    training = frame_for([{"mass": 1, "color": "red"}, {"mass": 2, "color": "yellow"},
                          {"mass": None, "color": "red"}, {"mass": 3, "color": "red"}], schema)
    model = pipeline(schema, LogisticRegression()).fit(training, [0, 1, 0, 1])
    assert len(model.predict(frame_for([{"mass": 2}, {"color": "new"}], schema))) == 2
    with pytest.raises(ValueError, match="unexpected fields"):
        frame_for([{"other": 1}], schema)
    with pytest.raises(ValueError, match="finite number"):
        frame_for([{"mass": float("inf")}], schema)


def test_boolean_features_are_serializable_as_categories():
    frame, schema, _ = inspect_csv(SAMPLE, "diagnosis")
    frame["indicator"] = frame["mean radius"] > 14
    parsed, kinds, _ = inspect_csv(frame.to_csv(index=False).encode(), "diagnosis")
    assert kinds["indicator"] == "category"
    assert set(parsed["indicator"]) == {"True", "False"}
