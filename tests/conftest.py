import os
from tempfile import TemporaryDirectory

# Isolate real MLflow and DVC storage from development state.
RUNTIME = TemporaryDirectory(prefix="modelops-tests-")
os.environ["MODELOPS_DATA"] = RUNTIME.name
for name in ("DATABASE_URL", "MLFLOW_TRACKING_URI", "MODELOPS_ARTIFACT_ROOT", "MODELOPS_PUBLIC",
             "MODELOPS_PUBLIC_READ", "MODELOPS_API_KEY"):
    os.environ.pop(name, None)
os.environ["DVC_NO_ANALYTICS"] = "1"
