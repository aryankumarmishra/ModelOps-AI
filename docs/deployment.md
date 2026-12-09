# Deployment

## Railway

Create a project with a PostgreSQL service and one app service connected to the repository. The root Dockerfile builds the React workspace and runs the API and a separate worker process. The `railway.toml` config sets the readiness path and uses one replica.

1. Add a persistent volume at `/var/lib/modelops`. Give the container process (UID 10001) ownership of this directory. On hosts that mount all volumes as root, initialize ownership before serving traffic or configure the hosted container’s run UID as described in Railway’s volume documentation.
2. Set `DATABASE_URL` and `MLFLOW_TRACKING_URI` to the private PostgreSQL connection string. Both schemas may share the database because workspace tables have a separate prefix. Run MLflow directly against the database in this topology and keep its model artifacts on the same mounted volume.
3. Set `MODELOPS_PUBLIC=1` and `MODELOPS_API_KEY` to a unique secret of at least 24 characters. Generate a random value with `openssl rand -hex 32`. Keep the key in Railway's variable manager. Add a separate `MODELOPS_VIEWER_KEY` if read-only access should also require a key.
4. For a public recruiter demo on a fresh workspace, set `MODELOPS_PUBLIC_READ=1`. Guest access can inspect the sample workspace and make bounded predictions. Custom uploads are disabled in this mode, and an operator key is still required for training, deployment, and policy changes.
5. Keep `MODELOPS_BOOTSTRAP=1` for first-run training. Optionally set `MODELOPS_MIN_F1` and `MODELOPS_GITHUB_REPOSITORY`. Generate a public HTTPS domain for the app and confirm `/health`, `/docs`, and a sample prediction.

Keep the database private and schedule backups of the database and mounted workspace. If using the Compose-style standalone MLflow server, keep its HTTP API private as well. Back up the workspace and MLflow artifact volumes separately where applicable.

## GitHub Actions

- **Validate, benchmark, and build** runs Ruff, Pytest, DVC validation, gated training, and the frontend build on pull requests and the main branch. It builds the application and runs Compose smoke tests after validation succeeds. It uploads the real benchmark JSON as a workflow artifact.
- **Promote an approved model** is a manual workflow. Configure the repository’s `production` GitHub environment with `MODELOPS_BASE_URL` and `MODELOPS_MIN_F1` variables and an operator `MODELOPS_API_KEY` secret. Configure environment reviewers as needed. Enter a model ID already registered in the target workspace. The workflow repeats tests and the benchmark gate, verifies the target model’s approval and F1, promotes through the API, and smoke tests the serving version. If smoke testing fails and a prior production model exists, it attempts rollback.
- Set `MODELOPS_GITHUB_REPOSITORY` to the published public repository’s `owner/name` for Deployment Center to display workflow executions and link their logs.

When a code release and model release must be coordinated, deploy the tested app revision through the host before promoting a model trained for that runtime version. The production model workflow changes the model alias through the API.

## Verification commands

```sh
export MODELOPS_BASE_URL=https://your-app.example
python3 scripts/container_smoke.py
```

Set the operator key in the shell environment when the workspace requires it. Use `python -m scripts.verify_live --base URL` only on a disposable workspace because it creates model versions, changes monitoring settings, and performs releases.
