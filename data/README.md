# Sample data

`breast-cancer-wisconsin.csv` is an export of `sklearn.datasets.load_breast_cancer` using scikit-learn 1.6.1. It contains 569 public diagnostic examples with 30 numerical features and a `diagnosis` label of `benign` or `malignant`.

The data comes from William H. Wolberg, W. Nick Street, and Olvi L. Mangasarian. The UCI Machine Learning Repository lists it under CC BY 4.0 and DOI 10.24432/C5DW2B. [Dataset and license](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

Regenerate the CSV with `python scripts/export_sample.py`. Runtime upload writes an immutable DVC snapshot, while the bundled CSV is tracked in Git so a fresh checkout can bootstrap without a remote download.
