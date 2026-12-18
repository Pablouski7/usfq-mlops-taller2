"""Calibración sigmoide temporal (Platt) sin clases custom para compatibilidad con skops y joblib."""
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def fit_temporal_platt(make_fn, X, y, calib_frac: float = 0.25) -> tuple[float, float]:
    """Ajusta el estimador base en el primer (1 - calib_frac) bloque temporal y calibra logits en el resto.
    Devuelve los escalares (a, b) de P_cal = sigmoid(b + a * logit(p_raw))."""
    n = len(y)
    cut = int(n * (1.0 - calib_frac))
    if cut <= 0 or cut >= n:
        raise ValueError(f"calib_frac={calib_frac} invalido para n={n}")
    y_arr = np.asarray(y, dtype=int)
    est_cal = make_fn().fit(X.iloc[:cut], y_arr[:cut])
    p_cal = np.clip(est_cal.predict_proba(X.iloc[cut:])[:, 1], 1e-6, 1.0 - 1e-6)
    logits = np.log(p_cal / (1.0 - p_cal)).reshape(-1, 1)
    cal = LogisticRegression(C=10.0, max_iter=1000).fit(logits, y_arr[cut:])
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


def apply_platt(p, a: float, b: float) -> np.ndarray:
    """Aplica calibración Platt escalar P_cal = expit(b + a * logit(clip(p)))."""
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return expit(b + a * logit(q))
