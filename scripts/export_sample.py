from pathlib import Path

from sklearn.datasets import load_breast_cancer

sample = load_breast_cancer(as_frame=True)
data = sample.data.copy()
data["diagnosis"] = sample.target.map(dict(enumerate(sample.target_names)))
data.to_csv(Path(__file__).resolve().parents[1] / "data" / "breast-cancer-wisconsin.csv", index=False)
