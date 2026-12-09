import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from . import store
from .settings import DATA, MAX_BYTES, MAX_FEATURES, MAX_ROWS, ROOT

VERSION_ROOT = DATA / "data-repo"
INVALID_CELL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
TARGET_LIMIT = 12


class DataError(ValueError):
    """Safe dataset validation error."""


def clean(frame):
    for column in frame.select_dtypes(exclude="number"):
        frame[column] = frame[column].map(lambda value: value.strip() or np.nan if isinstance(value, str) else value)
    return frame


def inspect_csv(content, target):
    if not content or len(content) > MAX_BYTES:
        raise DataError("Upload a nonempty CSV up to 5 MB.")
    try:
        raw = content.decode("utf-8-sig")
        if INVALID_CELL.search(raw):
            raise DataError("The CSV contains unsupported control characters.")
        rows = csv.reader(io.StringIO(raw), strict=True)
        headers = next(rows, [])
        if not 2 <= len(headers) <= MAX_FEATURES + 1 or len(set(headers)) != len(headers):
            raise DataError(f"Use unique headers and between 1 and {MAX_FEATURES} feature columns.")
        if any(not name or name != name.strip() or len(name) > 100 for name in headers):
            raise DataError("Column names must be trimmed and between 1 and 100 characters.")
        for index, row in enumerate(rows, start=2):
            if index > MAX_ROWS + 1:
                raise DataError(f"The dataset exceeds {MAX_ROWS:,} rows.")
            if len(row) != len(headers) or any(len(cell) > 512 for cell in row):
                raise DataError(f"Row {index} has an invalid column count or a cell longer than 512 characters.")
        frame = clean(pd.read_csv(io.StringIO(raw), keep_default_na=False, na_values=["", "NaN", "null"]))
    except (UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise DataError("Use a well-formed, UTF-8, comma-delimited CSV.") from exc
    if target not in headers:
        raise DataError("The target must match a CSV header.")
    if frame[target].isna().any():
        raise DataError("Target labels must be present on every row.")
    if len(frame) < 60:
        raise DataError("Supply at least 60 labeled rows.")
    kinds = {}
    for name in frame.columns.drop(target):
        series = frame[name]
        if series.isna().all():
            raise DataError(f"Feature '{name}' is entirely missing.")
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric = series.dropna().to_numpy(dtype=float)
            if not np.isfinite(numeric).all() or np.abs(numeric).max() > 1e18:
                raise DataError(f"Feature '{name}' contains unsupported numeric values.")
            kinds[name] = "number"
        else:
            if series.nunique() > 200:
                raise DataError(f"Feature '{name}' has over 200 categories. Remove identifiers or encode the feature.")
            frame[name] = series.map(lambda value: str(value) if pd.notna(value) else np.nan)
            kinds[name] = "category"
    labels = frame[target].astype(str).value_counts()
    if not 2 <= len(labels) <= TARGET_LIMIT or labels.min() < 12:
        raise DataError(f"Supply between 2 and {TARGET_LIMIT} classes with at least 12 rows per class.")
    if any(len(label) > 100 for label in labels.index):
        raise DataError("Target labels must be at most 100 characters.")
    frame[target] = frame[target].astype(str)
    return frame, kinds, {str(label): int(count) for label, count in labels.items()}


def fingerprint(frame, kinds):
    """Stable across input ordering and CSV integer/float inference."""
    columns = sorted(kinds)
    values = frame[columns].itertuples(index=False, name=None)
    return np.array([
        int(hashlib.sha256(json.dumps([
            None if pd.isna(value) else float(value) if kinds[column] == "number" else str(value)
            for column, value in zip(columns, row, strict=True)
        ], separators=(",", ":")).encode()).hexdigest()[:12], 16)
        for row in values
    ], dtype=np.int64)


def partitions(frame, kinds, target):
    fingerprints = fingerprint(frame, kinds)
    indexed = frame.copy()
    marker = "_fingerprint"
    while marker in frame:
        marker += "_"
    indexed[marker] = fingerprints
    if indexed.groupby(marker)[target].nunique().max() > 1:
        raise DataError("Identical feature rows have conflicting labels.")
    unique = indexed.drop_duplicates(marker)
    held_out = unique[marker] % 5 == 0
    train = unique.loc[~held_out, frame.columns]
    test = unique.loc[held_out, frame.columns]
    if (len(test) < 8 or len(train) < 30 or set(test[target]) != set(train[target])
            or train[target].value_counts().min() < 3 or test[target].value_counts().min() < 2):
        raise DataError("Add distinct labeled rows so every class has enough training and holdout examples.")
    return train, test


def run(*args, cwd=VERSION_ROOT):
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=75)
    if result.returncode:
        raise RuntimeError(f"{args[0]} {args[1]} failed: {result.stderr.strip()[:1000]}")
    return result.stdout.strip()


def dvc_store(content, sha):
    VERSION_ROOT.mkdir(exist_ok=True)
    if not (VERSION_ROOT / ".git").exists():
        run("git", "init", "-q")
        run("git", "config", "user.name", "ModelOps Data Registry")
        run("git", "config", "user.email", "registry@modelops.invalid")
    if not (VERSION_ROOT / ".dvc").exists():
        run("dvc", "init", "-q")
    if not (VERSION_ROOT / "snapshots").exists():
        (VERSION_ROOT / "snapshots").mkdir()
    remote = DATA / "dvc-remote"
    if not remote.exists():
        remote.mkdir()
    run("dvc", "remote", "add", "-f", "-d", "local", str(remote))
    relative = f"snapshots/{sha}.csv"
    path = VERSION_ROOT / relative
    path.write_bytes(content)
    run("dvc", "add", relative, "-q")
    run("dvc", "push", f"{relative}.dvc", "-q")
    run("git", "add", "-A")
    if run("git", "status", "--porcelain"):
        run("git", "commit", "-qm", f"Version dataset {sha[:12]}")
    import yaml

    document = yaml.safe_load((VERSION_ROOT / f"{relative}.dvc").read_text())
    return relative, document["outs"][0]["md5"], run("git", "rev-parse", "HEAD")


def save_dataset(content, filename, target):
    frame, kinds, labels = inspect_csv(content, target)
    train, test = partitions(frame, kinds, target)
    sha = hashlib.sha256(content).hexdigest()
    identifier = hashlib.sha256(f"{sha}:{target}".encode()).hexdigest()[:12]
    with FileLock(DATA / "dvc.lock", timeout=120), store.engine.begin() as connection:
        existing = store.get(connection, store.datasets, identifier)
        if existing:
            return existing
        relative, md5, commit = dvc_store(content, sha)
        preview = json.loads(frame.head(8).to_json(orient="records"))
        return store.insert(connection, store.datasets, {
            "name": Path(filename).name[:110],
            "target": target,
            "rows": len(frame),
            "features": len(kinds),
            "schema": kinds,
            "labels": labels,
            "missing": int(frame.isna().sum().sum()),
            "duplicates": len(frame) - len(train) - len(test),
            "train_rows": len(train),
            "test_rows": len(test),
            "sha256": sha,
            "dvc_hash": md5,
            "data_git_commit": commit,
            "path": relative,
            "preview": preview,
        }, "validated", identifier)


def load_dataset(dataset):
    path = VERSION_ROOT / dataset["path"]
    if not path.exists():
        with FileLock(DATA / "dvc.lock", timeout=120):
            run("dvc", "pull", f"{dataset['path']}.dvc", "-q")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != dataset["sha256"]:
        raise DataError("Stored dataset failed its SHA-256 verification.")
    return inspect_csv(content, dataset["target"])[0]


def sample():
    path = ROOT / "data" / "breast-cancer-wisconsin.csv"
    return save_dataset(path.read_bytes(), path.name, "diagnosis")
