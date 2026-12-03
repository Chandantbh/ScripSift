"""FastAPI service for ScripSift email predictions."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model.predict import MODEL_PATH, predict_email_details


class PredictionRequest(BaseModel):
    text: str


app = FastAPI(
    title="ScripSift API",
    description="Email spam classification using the ScripSift prediction pipeline.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    model_available = MODEL_PATH.is_file()
    return {
        "status": "ok" if model_available else "unavailable",
        "model_available": model_available,
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        return predict_email_details(request.text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
