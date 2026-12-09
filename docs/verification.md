# Verification record

| Check | Observed result |
| --- | --- |
| Backend quality | Ruff passed. Pytest reported 11 passing tests. |
| Frontend build | TypeScript and the Vite production build passed. The npm audit reported zero advisories. |
| Reproducibility | DVC validation and benchmark ran, generated a lockfile, and recorded three MLflow experiments. |
| PostgreSQL and MLflow | Ran the frontend and API against a PostgreSQL container and a standalone MLflow tracking server with persistent artifact storage. |
| End-to-end lifecycle | Uploaded and versioned a CSV, trained three estimators, promoted a registered candidate, served both inference formats, measured drift, retrained, promoted v6, verified cooldown, and rolled back to v1. |
| Drift stress test | A controlled shift on actual holdout observations flagged all numerical features as drifted across 73 labeled predictions. Evidently also returned observed performance and quality data. |
| Browser | Verified all ten pages at desktop and mobile sizes, including upload, interactive charts, model comparison, advanced training, promotion, rollback, inference, theme switching, and Swagger. |
| Containers | Compose configuration validated and the Docker frontend stage built. The workspace disk filled during Debian package installation in the runtime image. The full image and Compose smoke test remain unverified. |
| GitHub | The connected integration returned HTTP 403 for repository creation. The source is packaged from the local Git repository. |
| Hosted deployment | The authenticated Cloud preview runs the app. The GitHub-backed Railway deployment was unavailable because the repository could not be published. |

The screenshots and benchmark are recorded from real executions. The sample benchmark evaluated 118 independent holdout records. Deployment checks exercised the serving model, excluding the controlled drift traffic from the benchmark.
