"""Métricas de evaluación e intervalo bootstrap por semanas para el panel cantón-semana."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from taller1.config import SEED, TOP_K
from taller1.data.gold import TARGET


def log_loss_safe(y, p) -> float:
    q = np.clip(np.asarray(p, dtype=float), 1e-9, 1.0 - 1e-9)
    return float(log_loss(y, q))


def oe_ratio(y, p) -> float:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    return float(y_arr.sum() / np.maximum(p_arr.sum(), 1e-12))


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Devuelve (pendiente, intercepto) de regresión logística sobre logit(p)."""
    y_arr = np.asarray(y, dtype=float)
    eps = 1e-12
    q = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    X = np.column_stack([np.ones_like(q), np.log(q) - np.log1p(-q)])

    def ll(b):
        eta = X @ b
        return float(np.sum(y_arr * eta - np.logaddexp(0, eta)))

    beta = np.array([0.0, 1.0])
    cur = ll(beta)
    for _ in range(100):
        mu = expit(X @ beta)
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H + 1e-9 * np.eye(2), X.T @ (y_arr - mu))
        t = 1.0
        while t > 1e-8 and ll(beta + t * step) < cur:
            t /= 2
        nxt = beta + t * step
        imp = ll(nxt) - cur
        beta, cur = nxt, cur + imp
        if np.abs(t * step).max() < 1e-10 or imp < 1e-12:
            break
    return float(beta[1]), float(beta[0])


def ece_quantile(y, p, k: int = 10) -> float:
    """Expected Calibration Error en k bins por cuantiles de probabilidad."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p_arr, np.linspace(0, 1, k + 1)))
    if len(edges) < 2:
        return float(abs(np.mean(p_arr) - np.mean(y_arr)))
    idx = np.clip(np.searchsorted(edges, p_arr, side="right") - 1, 0, len(edges) - 2)
    return float(sum((idx == b).sum() * abs(p_arr[idx == b].mean() - y_arr[idx == b].mean()) for b in np.unique(idx)) / len(p_arr))


def metrics(y, p, prefix=""):
    slope, _ = calibration_slope_intercept(y, p)
    return {f"{prefix}average_precision": float(average_precision_score(y, p)),
            f"{prefix}roc_auc": float(roc_auc_score(y, p)),
            f"{prefix}brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
            f"{prefix}logloss": log_loss_safe(y, p),
            f"{prefix}oe": oe_ratio(y, p),
            f"{prefix}slope": slope,
            f"{prefix}ece": ece_quantile(y, p),
            f"{prefix}prevalencia": float(np.mean(y))}


def ap_by_region(df, p, target=TARGET):
    out = {}
    for r, idx in df.groupby("region").indices.items():
        y = df[target].to_numpy()[idx]
        out[r] = float(average_precision_score(y, p[idx])) if 0 < y.sum() < len(y) else float("nan")
    return out


def boot_ci(df, p, reps=500, target=TARGET):
    """IC 95% del AP por bootstrap de SEMANAS (bloques; preserva la dependencia entre cantones)."""
    rng = np.random.default_rng(SEED)
    weeks = df["semana"].to_numpy()
    uw = np.unique(weeks)
    idx = {w: np.where(weeks == w)[0] for w in uw}
    y = df[target].to_numpy()
    out = []
    for _ in range(reps):
        sel = np.concatenate([idx[w] for w in rng.choice(uw, len(uw))])
        if 0 < y[sel].sum() < len(sel):
            out.append(average_precision_score(y[sel], p[sel]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def precision_at_k_weekly(df, p, k=TOP_K, target=TARGET):
    """Media semanal de la precisión entre los k cantones con mayor score (lectura operativa: priorizar k cantones)."""
    d = pd.DataFrame({"semana": df["semana"].to_numpy(), "y": df[target].to_numpy(), "p": np.asarray(p, float)})
    return float(np.mean([g.nlargest(k, "p")["y"].mean() for _, g in d.groupby("semana")]))
