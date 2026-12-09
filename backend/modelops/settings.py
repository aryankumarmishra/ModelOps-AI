import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("MODELOPS_DATA", ROOT / ".runtime")).resolve()
DATA.mkdir(parents=True, exist_ok=True)
DATABASE = os.getenv("DATABASE_URL", f"sqlite:///{DATA / 'platform.db'}")
DATABASE = DATABASE.replace("postgres://", "postgresql://", 1)
TRACKING = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{DATA / 'mlflow.db'}").replace(
    "postgres://", "postgresql://", 1,
)
REGISTRY = "modelops-classifier"
EXPERIMENT = "ModelOps AI / classification"
API_KEY = os.getenv("MODELOPS_API_KEY", "")
VIEWER_KEY = os.getenv("MODELOPS_VIEWER_KEY", "")
PUBLIC = os.getenv("MODELOPS_PUBLIC") == "1"
BOOTSTRAP = os.getenv("MODELOPS_BOOTSTRAP", "1") == "1"
SEED = 42
MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 20_000
MAX_FEATURES = 60
MAX_BATCH = 200
MAX_QUEUE = 3
ARTIFACT_ROOT = os.getenv("MODELOPS_ARTIFACT_ROOT", (DATA / "artifacts").as_uri())
DEFAULT_SETTINGS = {
    "min_f1": float(os.getenv("MODELOPS_MIN_F1", ".85")),
    "drift_threshold": .35,
    "window_size": 120,
    "min_samples": 30,
    "performance_drop": .08,
    "missing_increase": .10,
    "cooldown_minutes": 60,
    "auto_retrain": False,
    "retrain_dataset": None,
}
