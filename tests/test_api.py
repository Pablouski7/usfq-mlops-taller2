import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit, logit

from app.main import app


def _direct_predict(sample: dict, manifest: dict) -> tuple[float, float]:
    model = joblib.load("release/model.joblib")
    cols = manifest["input_columns"]
    df = pd.DataFrame([{c: sample[c] for c in cols}], columns=cols)
    for c in cols:
        if c not in ("region", "provincia"):
            df[c] = df[c].astype("float64")
    p_raw = float(model.predict_proba(df)[0, list(model.classes_).index(1)])
    q = float(np.clip(p_raw, 1e-6, 1.0 - 1e-6))
    p_cal = float(expit(manifest["platt_b"] + manifest["platt_a"] * logit(q)))
    return p_raw, p_cal


def test_health_y_predict_paridad():
    manifest = json.loads(Path("release/manifest.json").read_text(encoding="utf-8"))
    examples = json.loads(Path("release/input_example.json").read_text(encoding="utf-8"))

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hb = h.json()
        assert hb["status"] == "ok"
        assert hb["model_version"] == manifest["model_version"]
        assert hb["model_sha256"] == manifest["model_sha256"]
        assert hb["n_features"] == 61
        assert hb["n_features"] == len(manifest["input_columns"])

        for sample in examples:
            r = client.post("/predict", json=sample)
            assert r.status_code == 200
            body = r.json()
            assert body["afectacion_predicha"] in (0, 1)
            assert 0.0 <= body["probability"] <= 1.0
            assert 0.0 <= body["probability_raw"] <= 1.0
            assert body["calibrated"] is True
            assert body["model_version"] == hb["model_version"]
            assert body["run_id"] == manifest["run_id"]

            exp_raw, exp_cal = _direct_predict(sample, manifest)
            assert abs(body["probability_raw"] - exp_raw) <= 1e-12
            assert abs(body["probability"] - exp_cal) <= 1e-12


def test_predict_entradas_invalidas_422():
    sample = json.loads(Path("release/input_example.json").read_text(encoding="utf-8"))[0]
    with TestClient(app) as client:
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={**sample, "campo_extra": 1}).status_code == 422
        assert client.post("/predict", json={**sample, "y_lag1": -1.0}).status_code == 422
        assert client.post("/predict", json={**sample, "tasa_hist": 1.5}).status_code == 422
        assert client.post("/predict", json={**sample, "provincia": ""}).status_code == 422
        assert client.post("/predict", json={**sample, "provincia": "   "}).status_code == 422
        assert client.post("/predict", json={**sample, "region": "desconocida"}).status_code == 422
        assert client.post("/predict", json={**sample, "lon_c": 10.0}).status_code == 422
        assert client.post("/predict", json={**sample, "y_lag1": "no_es_numero"}).status_code == 422
        # NaN literal en JSON es rechazado por allow_inf_nan=False
        raw_nan = json.dumps({**sample, "tasa_hist": 0.5}).replace('"tasa_hist": 0.5', '"tasa_hist": NaN')
        assert client.post("/predict", content=raw_nan, headers={"content-type": "application/json"}).status_code == 422


def test_predict_canton_valido_invalido_y_404():
    cantons = json.loads(Path("release/canton_features_futuro.json").read_text(encoding="utf-8"))
    quito = next(c for c in cantons if c["canton"].lower() == "quito")

    with TestClient(app) as client:
        r_name = client.post("/predict/canton", json={"canton": "Quito"})
        assert r_name.status_code == 200
        b_name = r_name.json()
        assert b_name["canton"] == "Quito"
        assert b_name["semana"] == "2026-08-31"
        assert 0.0 <= b_name["probability"] <= 1.0

        r_id = client.post("/predict/canton", json={"canton_id": quito["canton_id"]})
        assert r_id.status_code == 200
        assert abs(r_id.json()["probability"] - b_name["probability"]) <= 1e-12

        r_direct = client.post("/predict", json=quito["features"])
        assert r_direct.status_code == 200
        assert abs(r_direct.json()["probability"] - b_name["probability"]) <= 1e-12

        r_isabela = client.post("/predict/canton", json={"canton": "Isabela"})
        assert r_isabela.status_code == 200
        assert r_isabela.json()["region"] == "insular"
        assert r_isabela.json()["semana"] == "2026-08-31"

        assert client.post("/predict/canton", json={"canton": "CantonInexistente"}).status_code == 404
        assert client.post("/predict/canton", json={}).status_code == 422
        assert client.post("/predict/canton", json={"canton": "Quito", "canton_id": quito["canton_id"]}).status_code == 422


def test_lifespan_rechaza_artefacto_alterado(tmp_path, monkeypatch):
    for f in Path("release").iterdir():
        shutil.copy2(f, tmp_path / f.name)
    (tmp_path / "model.joblib").write_bytes((tmp_path / "model.joblib").read_bytes() + b"tampered")
    monkeypatch.setenv("RELEASE_DIR", str(tmp_path))

    with pytest.raises(RuntimeError, match="Integridad del artefacto inválida"):
        with TestClient(app):
            pass
