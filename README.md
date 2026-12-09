# ModelOps AI

ModelOps AI is a CPU-only MLOps platform for tabular classification. It versions a CSV dataset, fits and tunes three estimators, registers the selected model, serves gated releases, and monitors production inputs. Its dashboard reads actual job, model, and inference data.

![ModelOps AI overview](docs/screenshots/overview.png)

[Model Registry screenshot](docs/screenshots/registry.png) · [Monitoring screenshot](docs/screenshots/monitoring.png) · [Mobile screenshot](docs/screenshots/mobile.png)

## Run locally with Docker

Use Docker Engine with Compose v2. The platform builds a shared application image and starts PostgreSQL, MLflow, FastAPI, and a separate training worker. The worker imports the included sample and starts its first training job automatically.

```sh
cp .env.example .env
docker compose build api
docker compose up -d --wait
```

| Service | Address |
| --- | --- |
| Dashboard | http://localhost:3000 |
| OpenAPI and Swagger | http://localhost:3000/docs |
| Readiness | http://localhost:3000/health |
| MLflow UI | http://localhost:5000 |

Both published ports bind to loopback. The workspace, database, and MLflow artifact volumes persist across restarts. See job progress on the Pipeline Visualizer or run `docker compose logs -f worker`. To preserve source Git lineage when building from a checkout, export `MODELOPS_GIT_SHA` from `git rev-parse HEAD` before the build.

## Run without Docker

Use Python 3.12, Node.js 22 or newer, npm, and Git. This option uses SQLite for application and MLflow metadata and writes artifacts and DVC objects to `.runtime/`. Set `DATABASE_URL` and `MLFLOW_TRACKING_URI` to use an existing PostgreSQL and MLflow instance.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
npm --prefix frontend ci
npm --prefix frontend run build
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DVC_NO_ANALYTICS=1
python scripts/serve.py
```

For separate development processes, run `python -m backend.modelops.worker` in one terminal, `PORT=8010 python -m backend.modelops.api` in another, and `npm --prefix frontend run dev` for Vite.

## Architecture

```mermaid
flowchart LR
  B["React dashboard"] --> A["FastAPI"]
  A --> Q[("PostgreSQL metadata and job queue")]
  A --> D[("DVC cache and remote")]
  A --> I["Prediction and request telemetry"]
  W["CPU training worker"] --> Q
  W --> D
  W --> M["MLflow tracking and registry"]
  M --> P[("Artifact storage")]
  M --> Q
  I --> M
  I --> Q
  Q --> E["Evidently monitoring"]
  E --> A
  E --> W
  G["GitHub Actions"] --> A
```

```mermaid
flowchart LR
  A["Upload and validate CSV"] --> B["Commit DVC pointer"]
  B --> C["Split by stable row fingerprint"]
  C --> D["Tune within training folds"]
  D --> E["Evaluate on holdout"]
  E --> F["Register best CV candidate"]
  F --> G{"Quality gate and approval"}
  G -->|Pass| H["Set production alias"]
  G -->|Fail| R["Record rejected candidate"]
  H --> I["Serve single and batch predictions"]
  I --> J["Compare recent inputs with holdout"]
  J -->|Drift threshold and cooldown pass| C
  H --> K["Roll back to previous stable version"]
```

### Training and data lineage

- The upload requires UTF-8 CSV with unique headers, a complete classification target, at least 60 rows, and between 2 and 12 classes. Caps are 5 MB, 20,000 rows, and 60 feature columns. Dataset Manager shows upload validation, preview, SHA-256, DVC MD5, and the data repository commit.
- A stable feature fingerprint keeps duplicates together across file orderings and compatible dataset snapshots. A holdout partition is excluded from tuning. Imputation, scaling, and encoding fit inside the CV pipeline. The worker rejects conflicting labels on identical feature rows.
- Grid search uses three stratified folds and seed 42. The winner is selected on CV macro F1, evaluated against an independent holdout score, and registered in MLflow. MLflow retains model artifacts and per-trial metrics for every algorithm. The default minimum holdout macro F1 is 0.85.
- Approved versions can be promoted manually or configured for automatic deployment. Retraining also evaluates the incumbent on the same holdout, and rejects incompatible schema or weaker F1. Rollback restores the alias and serving pointer to an archived release.

### Monitoring

- Evidently compares labeled or unlabeled current inference inputs with the deployed version’s holdout, including per-feature tests, prediction drift, missingness, and dataset quality. The UI displays feature distributions, thresholds, and labeled performance degradation when ground truth accompanies inference.
- Configure the recent sample window, drift threshold, minimum inputs, allowed F1 drop, missingness increase, and retraining cooldown. Automatic retraining uses an explicitly selected labeled snapshot. Operators can also request a retrain directly.
- Latency and error rate are based on actual inference requests in the past 24 hours. Feature telemetry is bounded and expires after seven days. The dashboard reports insufficient samples until the configured threshold is reached.

## Measured benchmark

The included [Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) has 569 rows. The same split produced 451 training and 118 held-out rows. Precision, recall, and F1 use macro averaging.

| Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **98.31%** | **98.53%** | **98.08%** | **98.27%** | **99.33%** | **97.80%** |
| Random Forest | 92.37% | 92.59% | 91.96% | 92.21% | 97.84% | 96.12% |
| XGBoost | 94.92% | 95.39% | 94.43% | 94.79% | 98.75% | 96.37% |

[Raw metrics and tuned parameters](docs/benchmark.json) · [Dataset provenance](data/README.md)

## Tests and reproducibility

```sh
ruff check backend scripts tests
python -m pytest -q
dvc repro
npm --prefix frontend run build
```

`dvc repro` validates the bundled sample, runs the three-estimator benchmark in an isolated MLflow store, and writes `benchmark.local.json`. A reproducibility run needs Git metadata. If starting from a ZIP, initialize a checkout with `git init -b main` and commit the extracted files before running the DVC stages.

`python -m scripts.verify_live` runs an end-to-end verification against a **disposable** operator workspace. It uploads a distinct CSV snapshot, tunes models, checks MLflow runs, promotes a candidate, sends real single and batch requests, introduces a measured shift in observed holdout rows, verifies automatic retraining and cooldown, and rolls back. Pass `--base URL` for another host and set `MODELOPS_API_KEY` when authentication is enabled.

## Deployment and API

- [Deployment guide](docs/deployment.md) covers Railway, hosted authentication, and GitHub Actions model promotion.
- [API reference](docs/api.md) includes endpoint roles, request shapes, and examples. FastAPI also generates the interactive OpenAPI documentation.
- [Verification record](docs/verification.md) documents the tests and hosting status for this delivery.

## Known limitations

- The hosted deployment pattern assumes one application replica and one CPU training worker sharing a persistent volume. Cross-host scheduling, distributed rate limits, SSO, and tenant isolation are beyond this implementation.
- Continuous monitoring uses limited recent inference traffic and the selected reference data. Extra evaluation data and a review of statistical significance are appropriate for production model decisions.
- Model quality evaluation covers tabular classification with a stable holdout. Time-series, regression, high-cardinality features, and arbitrary model uploads are outside the supported interface.
- Prediction features are retained in the operating workspace for drift analysis. Use public sample data for a guest demonstration and restrict the instance to approved data.
- The sample model demonstrates tooling and has received no clinical validation.

## License

The project source is MIT licensed. The bundled public dataset retains its original attribution and license.
