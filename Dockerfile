# syntax=docker/dockerfile:1.7
FROM node:22.16.0-alpine AS ui
WORKDIR /build
RUN --mount=type=bind,source=frontend,target=/source \
    cp -r /source/. . && npm ci --no-audit --no-fund && npm run build \
    && find . -mindepth 1 -maxdepth 1 ! -name dist -exec rm -rf {} +

FROM python:3.12.10-slim-bookworm AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DVC_NO_ANALYTICS=1
ARG GIT_SHA
ENV MODELOPS_GIT_SHA=${GIT_SHA} PORT=3000 MODELOPS_DATA=/var/lib/modelops
WORKDIR /app
RUN --mount=type=bind,target=/source \
    --mount=type=bind,from=ui,source=/build/dist,target=/ui \
    apt-get update && apt-get install --no-install-recommends -y git ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 modelops && useradd -m -u 10001 -g modelops modelops \
    && install -d -o modelops -g modelops /var/lib/modelops /var/lib/mlflow \
    && python -m pip install --disable-pip-version-check -r /source/requirements.txt \
    && cp -r /source/backend /source/data . \
    && mkdir -p scripts frontend && cp /source/scripts/serve.py scripts/ \
    && cp -r /ui frontend/dist
USER modelops
EXPOSE 3000
CMD ["python", "scripts/serve.py"]
