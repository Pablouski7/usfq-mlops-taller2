import numpy as np
import pandas as pd

from taller1.data.gold import TARGET
from taller1.models.calibration import apply_platt, fit_temporal_platt
from taller1.models.metrics import (
    boot_ci,
    calibration_slope_intercept,
    ece_quantile,
    log_loss_safe,
    metrics,
    oe_ratio,
    precision_at_k_weekly,
)


def _df():
    return pd.DataFrame({"semana": pd.to_datetime(["2026-01-05"] * 4 + ["2026-01-12"] * 4),
                         TARGET: [1, 0, 0, 1, 0, 0, 1, 0], "region": ["sierra"] * 8})


def test_precision_at_k_semanal_promedia_por_semana():
    p = np.array([.9, .8, .1, .2, .9, .1, .2, .3])
    # semana 1: top-2 = (y=1, y=0) -> 0.5 ; semana 2: top-2 = filas .9 (y=0) y .3 (y=0) -> 0.0
    assert precision_at_k_weekly(_df(), p, k=2) == 0.25


def test_boot_ci_ordena_limites_y_da_uno_con_prediccion_perfecta():
    df = _df()
    lo, hi = boot_ci(df, df[TARGET].to_numpy(float), reps=50)
    assert lo <= hi and hi == 1.0


def test_metricas_calibracion_y_platt_temporal():
    y = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1] * 4)
    p = np.array([0.1, 0.2, 0.15, 0.85, 0.25, 0.75, 0.3, 0.8, 0.9, 0.95] * 4)
    assert np.isfinite(log_loss_safe(y, p))
    assert abs(oe_ratio(y, p) - y.sum() / p.sum()) < 1e-9
    slope, intercept = calibration_slope_intercept(y, p)
    assert slope > 0.5 and np.isfinite(intercept)
    assert 0.0 <= ece_quantile(y, p, k=5) <= 1.0
    m = metrics(y, p, "val_")
    assert {"val_logloss", "val_oe", "val_slope", "val_ece"} <= set(m)

    from sklearn.linear_model import LogisticRegression
    X = pd.DataFrame({"x": np.linspace(-2.0, 2.0, len(y))})
    a, b = fit_temporal_platt(lambda: LogisticRegression(), X, y, calib_frac=0.25)
    p_cal = apply_platt(np.array([0.1, 0.5, 0.9]), a, b)
    assert p_cal.shape == (3,) and np.all((p_cal > 0) & (p_cal < 1))
