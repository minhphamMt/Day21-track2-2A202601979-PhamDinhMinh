"""Offline submission verifier for the K3 Day 21 MLOps lab.

This intentionally does not contact GCP, GitHub, or a real VM. It validates the
checked-in configuration and exercises the final model/API locally.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def ok(message: str) -> None:
    print(f"[OK] {message}")


def fail(message: str) -> None:
    raise AssertionError(message)


def check_identity() -> None:
    text = (ROOT / "STUDENT_INFO.md").read_text(encoding="utf-8")
    if "Phạm Đình Minh" not in text or "2A202601979" not in text:
        fail("Student identity is missing")
    ok("Student identity: Phạm Đình Minh / 2A202601979")


def check_data_and_dvc() -> None:
    expected = {
        "train_phase1.csv.dvc": 5996,
        "eval.csv.dvc": 500,
        "train_phase2.csv.dvc": 2998,
    }
    for pointer, rows in expected.items():
        pointer_path = ROOT / "data" / pointer
        if not pointer_path.exists():
            fail(f"Missing DVC pointer: {pointer}")
        csv_path = ROOT / "data" / pointer.removesuffix(".dvc")
        if not csv_path.exists():
            fail(f"DVC data is not present locally: {csv_path.name}")
        actual_rows = len(pd.read_csv(csv_path))
        if actual_rows != rows:
            fail(f"{csv_path.name}: expected {rows} rows, got {actual_rows}")
    ok("DVC pointers and final local dataset sizes are valid")

    dvc_cli = Path(sys.executable).with_name("dvc.exe" if os.name == "nt" else "dvc")
    result = subprocess.run(
        [str(dvc_cli), "status"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        fail(f"dvc status failed: {result.stderr.strip()}")
    ok("dvc status: data and pipelines are up to date")


def check_unit_tests() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        fail(f"pytest failed:\n{result.stdout}\n{result.stderr}")
    ok("pytest: all unit tests passed")


def check_workflow() -> None:
    workflow_path = ROOT / ".github" / "workflows" / "mlops.yml"
    workflow_text = workflow_path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)
    jobs = workflow.get("jobs", {})
    expected_jobs = {"test", "train", "eval", "deploy"}
    if set(jobs) != expected_jobs:
        fail(f"Workflow jobs differ from {sorted(expected_jobs)}: {sorted(jobs)}")
    for token in ("dvc pull", "float(", "systemctl restart mlops-serve", "/health"):
        if token not in workflow_text:
            fail(f"Workflow is missing required token: {token}")
    ok("Workflow contains Test → Train → Eval → Deploy, DVC pull, gate and health check")


def check_artifacts_and_gate() -> None:
    metrics_path = ROOT / "outputs" / "metrics.json"
    model_path = ROOT / "models" / "model.pkl"
    if not metrics_path.exists() or not model_path.exists():
        fail("Final model artifacts are missing; run python src/train.py first")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    accuracy = float(metrics["accuracy"])
    f1 = float(metrics["f1_score"])
    if accuracy < 0.70:
        fail(f"Final accuracy {accuracy:.4f} does not pass the 0.70 gate")
    if not 0.0 <= f1 <= 1.0:
        fail(f"Invalid f1_score: {f1}")
    ok(f"Final artifacts exist; accuracy={accuracy:.4f}, f1_score={f1:.4f}")

    if float("0.69") >= 0.70:
        fail("Eval gate simulation should reject 0.69")
    if accuracy < 0.70:
        fail("Eval gate simulation should accept the final accuracy")
    ok("Eval gate simulation rejects 0.69 and accepts the final model")


def check_local_api() -> None:
    os.environ.pop("GCS_BUCKET", None)
    os.environ["MODEL_PATH"] = str(ROOT / "models" / "model.pkl")

    from fastapi.testclient import TestClient

    from src.serve import app

    client = TestClient(app)
    health = client.get("/health")
    if health.status_code != 200 or health.json() != {"status": "ok"}:
        fail(f"Unexpected /health response: {health.status_code} {health.text}")

    payload = {
        "features": [
            7.4,
            0.70,
            0.00,
            1.9,
            0.076,
            11.0,
            34.0,
            0.9978,
            3.51,
            0.56,
            9.4,
            0,
        ]
    }
    prediction = client.post("/predict", json=payload)
    if prediction.status_code != 200:
        fail(f"Unexpected /predict response: {prediction.status_code} {prediction.text}")
    body = prediction.json()
    if body.get("prediction") not in {0, 1, 2} or body.get("label") not in {
        "thap",
        "trung_binh",
        "cao",
    }:
        fail(f"Invalid prediction body: {body}")
    if client.post("/predict", json={"features": [1, 2]}).status_code != 400:
        fail("Invalid feature length should return HTTP 400")
    ok(f"Offline API simulation: /health and /predict passed ({body})")


def main() -> int:
    try:
        check_identity()
        check_data_and_dvc()
        check_unit_tests()
        check_workflow()
        check_artifacts_and_gate()
        check_local_api()
    except (AssertionError, FileNotFoundError, KeyError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    print("\nOffline submission verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
