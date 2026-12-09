from pathlib import Path

from backend.modelops.datasets import inspect_csv, partitions

path = Path("data/breast-cancer-wisconsin.csv")
frame, schema, counts = inspect_csv(path.read_bytes(), "diagnosis")
train, holdout = partitions(frame, schema, "diagnosis")
print(f"{len(frame)} rows, {len(schema)} features, classes {counts}")
print(f"{len(train)} training rows and {len(holdout)} held-out rows")
