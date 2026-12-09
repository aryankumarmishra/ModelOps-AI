import os
from urllib.parse import urlparse

from container_smoke import BASE, KEY, call, prediction_smoke


def main():
    if urlparse(BASE).scheme != "https" or not KEY:
        raise SystemExit("Configure an HTTPS MODELOPS_BASE_URL and the production MODELOPS_API_KEY.")
    assert call("/health")["status"] == "operational"
    versions = call("/api/models")
    requested = os.environ["MODELOPS_MODEL_ID"]
    candidate = next((version for version in versions if version["id"] == requested), None)
    baseline = next((version for version in versions if version["state"] == "production"), None)
    if not candidate or not candidate["approved"] or candidate["metrics"]["f1"] < float(
        os.getenv("MODELOPS_MIN_F1", ".85"),
    ):
        raise SystemExit("Candidate failed the release quality gate.")
    deployed = call(f"/api/models/{candidate['id']}/deploy", {"source": "github-actions"})
    try:
        prediction_smoke(deployed)
    except Exception:
        if baseline and baseline["id"] != candidate["id"]:
            call(f"/api/models/{baseline['id']}/rollback", method="POST")
            print(f"Restored v{baseline['version']} after a failed deployment smoke test.")
        raise


if __name__ == "__main__":
    main()
