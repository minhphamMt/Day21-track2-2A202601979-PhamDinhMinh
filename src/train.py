import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
import json
import joblib
import os
from pathlib import Path
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

EVAL_THRESHOLD = 0.70


def train(
    params: dict,
    data_path: str = "data/train_phase1.csv",
    eval_path: str = "data/eval.csv",
) -> float:
    """
    Huan luyen mo hinh va ghi nhan ket qua vao MLflow.

    Tham so:
        params     : dict chua cac sieu tham so cho RandomForestClassifier.
        data_path  : duong dan den file du lieu huan luyen.
        eval_path  : duong dan den file du lieu danh gia.

    Tra ve:
        accuracy (float): do chinh xac tren tap danh gia.
    """

    df_train = pd.read_csv(data_path)
    df_eval = pd.read_csv(eval_path)

    if "target" not in df_train.columns or "target" not in df_eval.columns:
        raise ValueError("Both training and evaluation data must contain a 'target' column")

    X_train = df_train.drop(columns=["target"])
    y_train = df_train["target"]
    X_eval = df_eval.drop(columns=["target"])
    y_eval = df_eval["target"]

    if list(X_train.columns) != list(X_eval.columns):
        raise ValueError("Training and evaluation features must have the same columns in the same order")

    # Keep the local default self-contained while still allowing a remote MLflow
    # tracking URI to be supplied by the caller (for example, DagsHub).
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "wine-quality")
    mlflow.set_tracking_uri(tracking_uri)

    # SQLite is the local lab default. Create the experiment explicitly so
    # MLFLOW_ARTIFACT_ROOT is respected on a clean checkout instead of letting
    # MLflow silently create a sibling ``mlruns`` directory.
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None and tracking_uri.startswith("sqlite:"):
        artifact_root = Path(
            os.getenv("MLFLOW_ARTIFACT_ROOT", "./mlartifacts")
        ).resolve().as_uri()
        client.create_experiment(
            experiment_name,
            artifact_location=artifact_root,
        )
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run():
        model_params = dict(params)
        mlflow_params = {
            key: ("None" if value is None else value)
            for key, value in model_params.items()
        }
        mlflow.log_params(mlflow_params)

        model = RandomForestClassifier(**model_params, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_eval)
        acc = float(accuracy_score(y_eval, preds))
        f1 = float(f1_score(y_eval, preds, average="weighted"))

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_param("train_rows", len(df_train))
        mlflow.log_param("eval_rows", len(df_eval))
        mlflow.sklearn.log_model(model, "model")

        print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")

        os.makedirs("outputs", exist_ok=True)
        with open("outputs/metrics.json", "w", encoding="utf-8") as f:
            json.dump({"accuracy": acc, "f1_score": f1}, f, indent=2)

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/model.pkl")

    return acc


if __name__ == "__main__":
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    train(params)
