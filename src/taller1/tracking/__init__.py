"""Utilidades MLflow comunes: URI obligatoria, hashes de datos, tags y artefactos de evaluación."""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import PrecisionRecallDisplay  # noqa: E402

from taller1.config import (AUTHOR, COURSE, EXPERIMENT, GOLD_PANEL, GOLD_PANEL_HIST, SILVER_CANTONES,
                            SILVER_CANTONES_HIST, SILVER_MIT, SILVER_RAIN, SILVER_RAIN_HIST, SILVER_SGR,
                            SILVER_SGR_HIST, TOP_K)
from taller1.models.metrics import ap_by_region, precision_at_k_weekly  # noqa: E402
from taller1.utils import sha256_file  # noqa: E402

SPLIT_DESC = "train 2025-01..2025-12 | val 2026-01..2026-04 | test 2026-05..2026-08 (solo train/final.py)"


def require_tracking_uri(experiment: str = EXPERIMENT) -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri.startswith("http"):
        raise SystemExit("Defina MLFLOW_TRACKING_URI=http://... de un servidor con --serve-artifacts (README, Reproducir).")
    mlflow.set_experiment(experiment)
    return uri


def data_hashes() -> dict:
    return {"gold_panel": sha256_file(GOLD_PANEL), "silver_sgr": sha256_file(SILVER_SGR),
            "silver_mit": sha256_file(SILVER_MIT), "silver_cantones": sha256_file(SILVER_CANTONES),
            "silver_lluvia": sha256_file(SILVER_RAIN)}


def hist_data_hashes() -> dict:
    return {"gold_panel": sha256_file(GOLD_PANEL_HIST), "silver_sgr": sha256_file(SILVER_SGR_HIST),
            "silver_cantones": sha256_file(SILVER_CANTONES_HIST),
            "silver_lluvia": sha256_file(SILVER_RAIN_HIST)}


def tags(stage, extra=None) -> dict:
    t = {"stage": stage, "author": AUTHOR, "course": COURSE, "problem": "afectacion vial canton-semana t+1",
         "dataset": "panel canton-semana SGR + MIT + Open-Meteo (snapshot 2026-12-05)", "split": SPLIT_DESC}
    t.update(extra or {})
    return t


def _clean(d):
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def log_eval_artifacts(df, y, p, ctx, target=None):
    """Curva PR + calibración (png) y detalle por región / precision@k (json) en artifacts/eval/."""
    from taller1.data.gold import TARGET
    tgt = target or TARGET
    y, p = np.asarray(y, int), np.asarray(p, float)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    PrecisionRecallDisplay.from_predictions(y, p, ax=ax[0], name=ctx, plot_chance_level=True)
    ax[0].set_title(f"Curva precisión-recall ({ctx})")
    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[1].plot(mean_p, frac, "o-")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set_xlabel("probabilidad media predicha")
    ax[1].set_ylabel("fracción observada")
    ax[1].set_title(f"Calibración ({ctx})")
    fig.tight_layout()
    mlflow.log_figure(fig, f"eval/{ctx}_pr_calibracion.png")
    plt.close(fig)
    mlflow.log_dict({"ap_por_region": _clean(ap_by_region(df, p, target=tgt)),
                     f"precision_at_{TOP_K}_semanal": precision_at_k_weekly(df, p, TOP_K, target=tgt),
                     "n": int(len(y)), "positivos": int(y.sum())}, f"eval/{ctx}_detalle.json")


def log_datasets(frames: dict, features: list[str] | None = None, target: str | None = None):
    """frames = {'train': df, 'validation': df, ...}; registra cada dataset (con digest) como input del run."""
    from taller1.data.gold import FEATURES_MAIN, TARGET
    tgt = target or TARGET
    cols = list(features or FEATURES_MAIN) + [tgt]
    for ctx, df in frames.items():
        ds = mlflow.data.from_pandas(df[cols], name=f"panel-{ctx}", targets=tgt)
        mlflow.log_input(ds, context=ctx)
