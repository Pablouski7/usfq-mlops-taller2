"""Métricas de evaluación e intervalo bootstrap por semanas para el panel cantón-semana."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from taller1.config import SEED, TOP_K
from taller1.data.gold import TARGET


def metrics(y, p, prefix=""):
    return {f"{prefix}average_precision": float(average_precision_score(y, p)),
            f"{prefix}roc_auc": float(roc_auc_score(y, p)),
            f"{prefix}brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
            f"{prefix}prevalencia": float(np.mean(y))}


def ap_by_region(df, p):
    out = {}
    for r, idx in df.groupby("region").indices.items():
        y = df[TARGET].to_numpy()[idx]
        out[r] = float(average_precision_score(y, p[idx])) if 0 < y.sum() < len(y) else float("nan")
    return out


def boot_ci(df, p, reps=500):
    """IC 95% del AP por bootstrap de SEMANAS (bloques; preserva la dependencia entre cantones)."""
    rng = np.random.default_rng(SEED)
    weeks = df["semana"].to_numpy()
    uw = np.unique(weeks)
    idx = {w: np.where(weeks == w)[0] for w in uw}
    y = df[TARGET].to_numpy()
    out = []
    for _ in range(reps):
        sel = np.concatenate([idx[w] for w in rng.choice(uw, len(uw))])
        if 0 < y[sel].sum() < len(sel):
            out.append(average_precision_score(y[sel], p[sel]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def precision_at_k_weekly(df, p, k=TOP_K):
    """Media semanal de la precisión entre los k cantones con mayor score (lectura operativa: priorizar k cantones)."""
    d = pd.DataFrame({"semana": df["semana"].to_numpy(), "y": df[TARGET].to_numpy(), "p": np.asarray(p, float)})
    return float(np.mean([g.nlargest(k, "p")["y"].mean() for _, g in d.groupby("semana")]))
