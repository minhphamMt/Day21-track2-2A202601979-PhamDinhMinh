from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.cloud import storage
import pandas as pd
import joblib
import os

app = FastAPI()

GCS_BUCKET = os.getenv("GCS_BUCKET")
GCS_MODEL_KEY = "models/latest/model.pkl"
MODEL_PATH = os.path.expanduser(os.getenv("MODEL_PATH", "~/models/model.pkl"))


def download_model():
    """
    Tai file model.pkl tu GCS ve may khi server khoi dong.

    Ham nay duoc goi mot lan khi module duoc import. Su dung
    GOOGLE_APPLICATION_CREDENTIALS de xac thuc (duoc dat trong systemd service).
    """
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)

    if GCS_BUCKET:
        client = storage.Client()
        bucket = client.bucket(GCS_BUCKET)
        blob = bucket.blob(GCS_MODEL_KEY)
        blob.download_to_filename(MODEL_PATH)
        print(f"Model da duoc tai xuong tu gs://{GCS_BUCKET}/{GCS_MODEL_KEY}.")
    elif not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            "GCS_BUCKET is not configured and no local model exists at "
            f"{MODEL_PATH}"
        )


download_model()
model = joblib.load(MODEL_PATH)

API_FEATURE_NAMES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "pH", "sulphates", "alcohol", "wine_type",
]


class PredictRequest(BaseModel):
    features: list[float]


@app.get("/health")
def health():
    """
    Endpoint kiem tra suc khoe server.
    GitHub Actions goi endpoint nay sau khi deploy de xac nhan server dang chay.

    Tra ve: {"status": "ok"}
    """
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    """
    Endpoint suy luan chinh.

    Dau vao : JSON {"features": [f1, f2, ..., f12]}
    Dau ra  : JSON {"prediction": <0|1|2>, "label": <"thap"|"trung_binh"|"cao">}

    Thu tu 12 dac trung (khop voi thu tu trong FEATURE_NAMES cua test):
        fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
        chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
        pH, sulphates, alcohol, wine_type
    """
    if len(req.features) != len(API_FEATURE_NAMES):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(API_FEATURE_NAMES)} features, received {len(req.features)}",
        )

    model_feature_names = getattr(model, "feature_names_in_", None)
    if model_feature_names is not None and len(model_feature_names) == 12:
        input_data = pd.DataFrame([req.features], columns=model_feature_names)
    else:
        input_data = [req.features]
    pred = int(model.predict(input_data)[0])
    labels = {0: "thap", 1: "trung_binh", 2: "cao"}
    if pred not in labels:
        raise HTTPException(status_code=500, detail=f"Unexpected model prediction: {pred}")

    return {"prediction": pred, "label": labels[pred]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
