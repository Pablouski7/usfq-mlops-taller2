"""Validación cruzada temporal de ventana creciente para el panel cantón-semana."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from taller1.config import TOP_K
from taller1.data.gold import TARGET
from taller1.models.baselines import Climatology, persistence_score
from taller1.models.calibration import apply_platt, fit_temporal_platt
from taller1.models.metrics import (
    calibration_slope_intercept,
    ece_quantile,
    log_loss_safe,
    oe_ratio,
    precision_at_k_weekly,
)
from taller1.models.pipelines import to_float


def panel_cv_splits(df, n_splits=4):
    """Ventana creciente: cada fold incluye solo cantones con algún evento a su corte de train."""
    from sklearn.model_selection import TimeSeriesSplit
    weeks = np.sort(df["semana"].unique())
    out = []
    for tr_w, va_w in TimeSeriesSplit(n_splits=n_splits).split(weeks):
        in_train = df["semana"].isin(weeks[tr_w])
        observed = df["n_sgr"].gt(0) | (df["n_mit"].gt(0) if "n_mit" in df.columns else False)
        eligible = df["canton_id"].isin(df.loc[in_train & observed, "canton_id"])
        tr = np.flatnonzero(in_train & eligible)
        va = np.flatnonzero(df["semana"].isin(weeks[va_w]) & eligible)
        if not len(tr) or not len(va):
            raise ValueError("Fold del panel sin cantones elegibles al corte de entrenamiento")
        out.append((tr, va))
    return out


def annual_expanding_cv_splits(df, val_years=(2016, 2017, 2018, 2019, 2020, 2021)):
    """Folds anuales en ventana creciente: cada fold entrena < yr y valida en el año ISO yr."""
    thu_yr = (pd.to_datetime(df["semana"]) + pd.Timedelta(days=3)).dt.year
    observed = df["n_sgr"].gt(0) | (df["n_mit"].gt(0) if "n_mit" in df.columns else False)
    out = []
    for yr in val_years:
        in_train = thu_yr < yr
        eligible = df["canton_id"].isin(df.loc[in_train & observed, "canton_id"])
        tr = np.flatnonzero(in_train & eligible)
        va = np.flatnonzero((thu_yr == yr) & eligible)
        if not len(tr) or not len(va):
            raise ValueError(f"Fold anual {yr} sin filas elegibles")
        out.append((tr, va))
    return out


def _summarize_oof(oy, op, ap, auc, br, ll, p10, t0):
    slope, intercept = calibration_slope_intercept(oy, op)
    return {
        "ap_folds": ap,
        "ap_mean": float(np.mean(ap)),
        "ap_std": float(np.std(ap, ddof=1)),
        "auc_mean": float(np.mean(auc)),
        "brier_mean": float(np.mean(br)),
        "logloss_mean": float(np.mean(ll)),
        "p10_mean": float(np.mean(p10)),
        "oof_oe": oe_ratio(oy, op),
        "oof_slope": slope,
        "oof_intercept": intercept,
        "oof_ece": ece_quantile(oy, op),
        "time_s": time.perf_counter() - t0,
    }


def panel_cv(make_pipe, df, features, splits, calib_frac=None, target=TARGET, float_dtype="float64"):
    t0 = time.perf_counter()
    y = df[target].to_numpy().astype(int)
    ap, auc, br, ll, p10 = [], [], [], [], []
    oof_y, oof_p = [], []
    for tr, va in splits:
        Xtr, ytr = to_float(df.iloc[tr], features, dtype=float_dtype), y[tr]
        Xva, yva = to_float(df.iloc[va], features, dtype=float_dtype), y[va]
        if calib_frac is not None:
            a, b = fit_temporal_platt(make_pipe, Xtr, ytr, calib_frac=calib_frac)
        pipe = make_pipe()
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xva)[:, 1]
        if calib_frac is not None:
            p = apply_platt(p, a, b)
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        ap.append(average_precision_score(yva, p))
        auc.append(roc_auc_score(yva, p))
        br.append(brier_score_loss(yva, p))
        ll.append(log_loss_safe(yva, p))
        p10.append(precision_at_k_weekly(df.iloc[va], p, TOP_K, target=target))
        oof_y.append(yva)
        oof_p.append(p)
    oy = np.concatenate(oof_y)
    op = np.concatenate(oof_p)
    return _summarize_oof(oy, op, ap, auc, br, ll, p10, t0)


def baseline_cv(df, splits, target=TARGET, clim_freq_col="mes"):
    y = df[target].to_numpy().astype(int)
    out = {}
    for name in ("persistencia", "climatologia"):
        ap = []
        for tr, va in splits:
            if name == "persistencia":
                p = persistence_score(df.iloc[va])
            else:
                p = Climatology(target=target, freq_col=clim_freq_col).fit(df.iloc[tr]).score(df.iloc[va])
            ap.append(average_precision_score(y[va], p))
        out[name] = {"ap_folds": ap, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1))}
    return out
