# API reference

Open `/docs` for interactive Swagger or `/openapi.json` for the OpenAPI schema. Protected workspaces take `X-API-Key`. An operator key grants all operations. A viewer key grants reads and bounded inference. Guest mode grants viewer access only in the public sample workspace. Viewer requests contribute to API latency but do not record their feature values.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | API, database, and registry readiness |
| GET | `/api/session` | Current access level and upload availability |
| POST | `/api/datasets/upload` | Version a multipart CSV with `file` and `target` |
| GET | `/api/datasets` | Validated datasets and lineage |
| POST | `/api/train` | Enqueue a CPU training run |
| GET | `/api/jobs`, `/api/jobs/{id}` | List jobs or inspect a pipeline execution |
| GET | `/api/experiments` | MLflow experiment metrics and artifact lineage |
| GET | `/api/models` | Model versions and quality-gate status |
| POST | `/api/models/{id}/deploy` | Promote an approved version |
| POST | `/api/models/{id}/rollback` | Restore an archived production model |
| POST | `/api/predict` | Predict one example |
| POST | `/api/predict/batch` | Predict 1–200 examples for operators or 1–8 for viewers |
| GET | `/api/monitoring/drift` | Evidently drift and data quality with optional performance |
| GET | `/api/monitoring/metrics` | Inference latency and error rate |
| GET, PUT | `/api/monitoring/settings` | Read and update threshold policy |
| POST | `/api/retrain` | Enqueue a champion–challenger evaluation |
| GET | `/api/deployments` | Local release history and configured public GitHub Actions runs |
| GET | `/api/overview` | Dashboard service health and production status |
| GET | `/api/sample.csv` | Download the bundled CSV |

All dataset uploads, training, policy changes, and releases require an operator. Use the model `id` from the registry for release endpoints. It is distinct from the integer MLflow version.

## Upload and train

```sh
curl -fsS -X POST http://localhost:3000/api/datasets/upload \
  -F 'target=diagnosis' -F 'file=@data/breast-cancer-wisconsin.csv'
```

Provide the dataset ID returned by the upload. The API returns HTTP 202 and a job ID. Poll `GET /api/jobs/{id}` for stage progress.

```json
{
  "dataset_id": "<dataset-id>",
  "algorithms": ["logistic", "forest", "xgboost"],
  "trials": 3,
  "grids": {"logistic": [0.1, 1, 10]},
  "auto_deploy": false
}
```

Each custom grid takes 1–3 distinct values. Logistic regression tunes `C` between 0.0001 and 1000. Random forest and XGBoost tune integer maximum depth, capped at 20 and 12 respectively. The trial count limits how many listed values are evaluated in each grid.

## Predict

```sh
curl -fsS -X POST http://localhost:3000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":{"mean radius":13.24,"mean texture":20.13},"truth":"benign"}'
```

Use model feature names as JSON keys. An omitted feature or `null` value uses the deployed pipeline’s imputer. At least one known feature is required. For batch inference, send `{"rows":[{...},{...}],"truth":["benign","malignant"]}`. Ground truth is optional in either endpoint.

Errors use FastAPI’s `detail` response, including 401 for missing or invalid authorization, 403 for insufficient privileges, 404 for missing resources, 422 for validation and deployment-gate failures, 429 for rate limiting, and 503 for unavailable dependencies.
