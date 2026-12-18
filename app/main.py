"""API de inferencia FastAPI (sin mlflow ni taller1 en runtime)."""
import hashlib
import json
import os
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import math
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from scipy.special import expit, logit

from app.schemas import (
    CantonPredictionResponse,
    CantonPredictRequest,
    PanelFeaturesInput,
    PredictionResponse,
)

CAT_COLS = {"region", "provincia"}


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _apply_platt(p_raw: float, a: float, b: float) -> float:
    q = float(np.clip(p_raw, 1e-6, 1.0 - 1e-6))
    return float(expit(b + a * logit(q)))


def _norm_key(text: str) -> str:
    s = unicodedata.normalize("NFKD", text.strip().upper())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _predict_single(payload: dict, state) -> tuple[int, float, float]:
    cols = state.input_columns
    row = {c: payload[c] for c in cols}
    frame = pd.DataFrame([row], columns=cols)
    for c in cols:
        if c not in CAT_COLS:
            frame[c] = frame[c].astype("float64")
    model = state.model
    pos_idx = list(model.classes_).index(1)
    p_raw = float(model.predict_proba(frame)[0, pos_idx])
    p_cal = _apply_platt(p_raw, state.platt_a, state.platt_b)
    return int(p_cal >= 0.5), p_cal, p_raw


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = Path(os.getenv("RELEASE_DIR", "release"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    model_path = root / "model.joblib"
    canton_path = root / "canton_features_futuro.json"

    if _sha256_bytes(model_path) != manifest["model_sha256"]:
        raise RuntimeError("Integridad del artefacto inválida: model.joblib")
    if _sha256_bytes(canton_path) != manifest["canton_features_sha256"]:
        raise RuntimeError("Integridad del artefacto inválida: canton_features_futuro.json")

    app.state.model = joblib.load(model_path)
    app.state.registered_model = manifest["registered_model"]
    app.state.version = str(manifest["model_version"])
    app.state.run_id = manifest["run_id"]
    app.state.model_sha256 = manifest["model_sha256"]
    app.state.platt_a = float(manifest["platt_a"])
    app.state.platt_b = float(manifest["platt_b"])
    app.state.input_columns = list(manifest["input_columns"])

    canton_records = json.loads(canton_path.read_text(encoding="utf-8"))
    app.state.canton_by_id = {rec["canton_id"]: rec for rec in canton_records}
    app.state.canton_by_name = {_norm_key(rec["canton"]): rec for rec in canton_records}
    yield


app = FastAPI(
    title="API de Afectación Vial Cantón-Semana",
    version="1.0.0",
    lifespan=lifespan,
)


def _json_safe(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(_json_safe(exc.errors()))})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "registered_model": app.state.registered_model,
        "model_version": app.state.version,
        "model_sha256": app.state.model_sha256,
        "n_features": len(app.state.input_columns),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: PanelFeaturesInput):
    pred, p_cal, p_raw = _predict_single(features.model_dump(), app.state)
    return PredictionResponse(
        afectacion_predicha=pred,
        probability=p_cal,
        probability_raw=p_raw,
        calibrated=True,
        model_version=app.state.version,
        run_id=app.state.run_id,
    )


@app.post("/predict/canton", response_model=CantonPredictionResponse)
def predict_canton(req: CantonPredictRequest):
    rec = None
    if req.canton_id is not None:
        rec = app.state.canton_by_id.get(req.canton_id.strip())
    elif req.canton is not None:
        rec = app.state.canton_by_name.get(_norm_key(req.canton))
    if rec is None:
        raise HTTPException(status_code=404, detail="Cantón no encontrado en tabla precomputada")

    pred, p_cal, p_raw = _predict_single(rec["features"], app.state)
    return CantonPredictionResponse(
        afectacion_predicha=pred,
        probability=p_cal,
        probability_raw=p_raw,
        calibrated=True,
        model_version=app.state.version,
        run_id=app.state.run_id,
        canton_id=rec["canton_id"],
        canton=rec["canton"],
        provincia=rec["provincia"],
        region=rec["region"],
        semana=rec["semana"],
    )
