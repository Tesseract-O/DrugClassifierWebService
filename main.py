"""FastAPI web application serving the PyTorch DrugClassifier model."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model import DrugClassifier, load_model, predict_drug

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "drug_classification_model.pth"
STATIC_DIR = BASE_DIR / "static"

_model_store: dict[str, DrugClassifier] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the PyTorch model once on startup and release on shutdown."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    _model_store["classifier"] = load_model(MODEL_PATH)
    yield
    _model_store.clear()


app = FastAPI(
    title="Drug Classification API",
    description="Kaggle Drug Classification veri seti ile eğitilmiş PyTorch sınıflandırma servisi",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PatientInput(BaseModel):
    """Validated patient clinical input matching the Kaggle drug200 schema."""

    age: int = Field(..., ge=1, le=120, description="Hasta yaşı (1-120)")
    sex: Literal["F", "M"] = Field(..., description="Cinsiyet: F veya M")
    bp: Literal["LOW", "NORMAL", "HIGH"] = Field(..., description="Tansiyon: LOW, NORMAL veya HIGH")
    cholesterol: Literal["NORMAL", "HIGH"] = Field(..., description="Kolesterol: NORMAL veya HIGH")
    na_to_k: float = Field(..., gt=0, le=100, description="Sodyum / Potasyum oranı")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page HTML frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health_check() -> dict:
    """Return service and model readiness status."""
    return {
        "status": "ok",
        "model_loaded": "classifier" in _model_store,
    }


@app.post("/api/predict")
async def predict(payload: PatientInput) -> dict:
    """Predict the most suitable drug class for a patient profile."""
    model = _model_store.get("classifier")
    if model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi.")

    result = predict_drug(
        model=model,
        age=payload.age,
        sex=payload.sex,
        bp=payload.bp,
        cholesterol=payload.cholesterol,
        na_to_k=payload.na_to_k,
    )
    return {
        "input": payload.model_dump(),
        **result,
    }
