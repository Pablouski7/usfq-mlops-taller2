"""Validación cruzada temporal de ventana creciente para el panel cantón-semana."""
import time

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from taller1.data.gold import TARGET
from taller1.models.baselines import Climatology, persistence_score


def panel_cv_splits(df, n_splits=4):
    """Ventana creciente: cada fold incluye solo cantones con algún evento a su corte de train."""
    from sklearn.model_selection import TimeSeriesSplit
    weeks = np.sort(df["semana"].unique())
    out = []
    for tr_w, va_w in TimeSeriesSplit(n_splits=n_splits).split(weeks):
        in_train = df["semana"].isin(weeks[tr_w])
        observed = df["n_sgr"].gt(0) | df["n_mit"].gt(0)
        eligible = df["canton_id"].isin(df.loc[in_train & observed, "canton_id"])
        tr = np.flatnonzero(in_train & eligible)
        va = np.flatnonzero(df["semana"].isin(weeks[va_w]) & eligible)
        if not len(tr) or not len(va):
            raise ValueError("Fold del panel sin cantones elegibles al corte de entrenamiento")
        out.append((tr, va))
    return out


def panel_cv(make_pipe, df, features, splits):
    t0 = time.perf_counter()
    y = df[TARGET].to_numpy().astype(int)
    ap, auc, br = [], [], []
    for tr, va in splits:
        pipe = make_pipe()
        pipe.fit(df.iloc[tr][features], y[tr])
        p = pipe.predict_proba(df.iloc[va][features])[:, 1]
        ap.append(average_precision_score(y[va], p))
        auc.append(roc_auc_score(y[va], p))
        br.append(brier_score_loss(y[va], p))
    return {"ap_folds": ap, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1)),
            "auc_mean": float(np.mean(auc)), "brier_mean": float(np.mean(br)), "time_s": time.perf_counter() - t0}


def baseline_cv(df, splits):
    y = df[TARGET].to_numpy().astype(int)
    out = {}
    for name in ("persistencia", "climatologia"):
        ap = []
        for tr, va in splits:
            if name == "persistencia":
                p = persistence_score(df.iloc[va])
            else:
                p = Climatology().fit(df.iloc[tr]).score(df.iloc[va])
            ap.append(average_precision_score(y[va], p))
        out[name] = {"ap_folds": ap, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1))}
    return out
