from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import boto3
import joblib
import os

app = FastAPI()

ARTIFACT_BUCKET = os.environ["ARTIFACT_BUCKET"]
MODEL_KEY = "artifacts/current/model.joblib"
MODEL_PATH = os.path.expanduser("~/models/model.joblib")


def download_model():
    """Tai model tu cloud storage ve may khi server khoi dong."""
    s3 = boto3.client('s3')                         # TODO 1: su dung boto3 client cho S3
    s3.download_file(ARTIFACT_BUCKET, MODEL_KEY, MODEL_PATH) # TODO 2, 3, 4: tai file
    print("Model da duoc tai xuong tu cloud storage.")  # TODO 5


download_model()                 # chay 1 lan khi module duoc import
model = joblib.load(MODEL_PATH)


class ScoreRequest(BaseModel):
    features: list[float]


@app.get("/healthz")
def healthz():
    return {"status": "ok"}      # TODO 6


@app.post("/score")
def score(req: ScoreRequest):
    if len(req.features) != 10:  # TODO 7
        raise HTTPException(
            status_code=400,
            detail="Expected 10 features (adult income)",
        )
    pred = model.predict([req.features])            # TODO 8
    prediction = int(pred[0])
    label = "thu_nhap_cao" if prediction == 1 else "thu_nhap_thap"
    return {"prediction": prediction, "label": label}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)