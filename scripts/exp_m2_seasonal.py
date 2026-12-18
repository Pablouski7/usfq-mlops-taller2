#!/usr/bin/env python3
"""Experimentos M2.2: evalúa mejoras estacionales SOLO en CV temporal de 4 folds sobre `train+val` frente a v1.
NUNCA lee ni usa la partición `test`.

Uso:
    /home/pablo-herrera/.venvs/mlops-b/bin/python scripts/exp_m2_seasonal.py
"""
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from taller1.config import CALIB_FRAC, CV_SPLITS, EVIDENCE, SEED, SILVER_SGR, TIE_STD_K  # noqa: E402
from taller1.data.gold import (  # noqa: E402
    FEATURES_BLEND,
    FEATURES_F123,
    FEATURES_LR_STABLE,
    TARGET,
    load_gold,
    week_start,
)
from taller1.models.calibration import apply_platt, fit_temporal_platt  # noqa: E402
from taller1.models.cv import panel_cv_splits  # noqa: E402
from taller1.models.metrics import calibration_slope_intercept, ece_quantile, log_loss_safe, oe_ratio  # noqa: E402
from taller1.models.pipelines import _single_pipeline, to_float  # noqa: E402
from taller1.utils import md_table  # noqa: E402
from sklearn.ensemble import VotingClassifier  # noqa: E402


def add_m2_candidate_features(trva: pd.DataFrame) -> pd.DataFrame:
    """Añade features estacionales candidatas (<= t-1) sobre train+val sin tocar gold.py ni test."""
    df = trva.sort_values(["canton_id", "semana"]).copy()
    s = pd.read_csv(SILVER_SGR, keep_default_na=False, na_values=[""], dtype={"canton_id": str})
    s = s[s["canton_id"] != ""].copy()
    s["semana"] = week_start(s["fecha"])
    s["vial"] = s["categoriadelavia"].notna()
    ev = s["evento"].astype(str)
    # Excluir incendios forestales y fallos de servicios ajenos a amenazas hidrometeorológicas/geodinámicas
    ajeno = ev.str.contains("Incendio|Fallo generalizado", case=False, na=False)
    s["nov_clean"] = (~s["vial"] & ~ajeno).astype(int)
    g_sgr = s.groupby(["canton_id", "semana"])["nov_clean"].sum().rename("n_nov_clean").reset_index()
    df = df.merge(g_sgr, on=["canton_id", "semana"], how="left")
    df["n_nov_clean"] = df["n_nov_clean"].fillna(0.0)

    df = df.sort_values(["canton_id", "semana"]).reset_index(drop=True)
    g = df.groupby("canton_id", sort=False)
    df["nov_clean_lag1"] = g["n_nov_clean"].shift(1)
    df["nov_clean_sum4"] = g["n_nov_clean"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    df["nov_clean_sum12"] = g["n_nov_clean"].transform(lambda x: x.shift(1).rolling(12, min_periods=1).sum())

    # Interacciones estación x región y lluvia x región (acotadas, sin armónicos de orden 2)
    for reg in ("amazonia", "costa", "sierra"):
        ind = (df["region"] == reg).astype(float)
        df[f"{reg}_lluviosa"] = ind * df["lluviosa"]
        df[f"{reg}_rain_log1p_lag1"] = ind * df["rain_log1p_lag1"]
        df[f"{reg}_rain_anom_ratio"] = ind * df["rain_anom_ratio"]

    return df.sort_values(["semana", "canton_id"]).reset_index(drop=True)


def fit_seasonal_platt(make_fn, X: pd.DataFrame, y: np.ndarray, calib_frac: float = 0.5, reg_C: float = 1.0) -> dict:
    """Ajusta Platt temporal con intercepto y pendiente global + ajuste regularizado para época seca."""
    n = len(y)
    cut = int(n * (1.0 - calib_frac))
    est_cal = make_fn().fit(X.iloc[:cut], y[:cut])
    X_cal = X.iloc[cut:]
    y_cal = y[cut:]
    p_cal = np.clip(est_cal.predict_proba(X_cal)[:, 1], 1e-6, 1.0 - 1e-6)
    z = np.log(p_cal / (1.0 - p_cal))
    is_seca = (X_cal["lluviosa"].to_numpy(float) == 0.0).astype(float)

    # Si no hay suficientes muestras en alguna estación, hacer fallback a Platt global
    n_seca = int((is_seca == 1.0).sum())
    n_lluv = int((is_seca == 0.0).sum())
    pos_seca = int(y_cal[is_seca == 1.0].sum()) if n_seca > 0 else 0
    pos_lluv = int(y_cal[is_seca == 0.0].sum()) if n_lluv > 0 else 0
    if pos_seca < 10 or pos_lluv < 10:
        cal = LogisticRegression(C=10.0, max_iter=1000).fit(z.reshape(-1, 1), y_cal)
        a0, b0 = float(cal.coef_[0, 0]), float(cal.intercept_[0])
        return {"lluviosa": (a0, b0), "seca": (a0, b0), "mode": "global_fallback"}

    # Ajuste base global + regularización L2 sobre desviación estacional
    cal_g = LogisticRegression(C=10.0, max_iter=1000).fit(z.reshape(-1, 1), y_cal)
    a0, b0 = float(cal_g.coef_[0, 0]), float(cal_g.intercept_[0])

    # Ajuste separado regularizado hacia (a0, b0) con pesos o C=reg_C por estación
    def fit_sub(mask):
        cal_s = LogisticRegression(C=reg_C, max_iter=1000).fit(z[mask].reshape(-1, 1), y_cal[mask])
        return float(cal_s.coef_[0, 0]), float(cal_s.intercept_[0])

    a_lluv, b_lluv = fit_sub(is_seca == 0.0)
    a_seca, b_seca = fit_sub(is_seca == 1.0)
    return {"lluviosa": (a_lluv, b_lluv), "seca": (a_seca, b_seca), "mode": f"seasonal_C{reg_C}"}


def fit_joint_seasonal_platt(make_fn, X: pd.DataFrame, y: np.ndarray, calib_frac: float = 0.5, reg_C: float = 1.0) -> dict:
    """Ajusta modelo logístico único sobre [z, is_seca, is_seca*z] con regularización L2."""
    n = len(y)
    cut = int(n * (1.0 - calib_frac))
    est_cal = make_fn().fit(X.iloc[:cut], y[:cut])
    X_cal = X.iloc[cut:]
    y_cal = y[cut:]
    p_cal = np.clip(est_cal.predict_proba(X_cal)[:, 1], 1e-6, 1.0 - 1e-6)
    z = np.log(p_cal / (1.0 - p_cal))
    is_seca = (X_cal["lluviosa"].to_numpy(float) == 0.0).astype(float)

    pos_seca = int(y_cal[is_seca == 1.0].sum()) if (is_seca == 1.0).any() else 0
    pos_lluv = int(y_cal[is_seca == 0.0].sum()) if (is_seca == 0.0).any() else 0
    if pos_seca < 10 or pos_lluv < 10:
        cal = LogisticRegression(C=10.0, max_iter=1000).fit(z.reshape(-1, 1), y_cal)
        a0, b0 = float(cal.coef_[0, 0]), float(cal.intercept_[0])
        return {"lluviosa": (a0, b0), "seca": (a0, b0), "mode": "global_fallback"}

    Xc = np.column_stack([z, is_seca, is_seca * z])
    cal = LogisticRegression(C=reg_C, max_iter=1000).fit(Xc, y_cal)
    b0 = float(cal.intercept_[0])
    a_z, d_b, d_a = [float(v) for v in cal.coef_[0]]
    return {
        "lluviosa": (a_z, b0),
        "seca": (a_z + d_a, b0 + d_b),
        "mode": f"joint_C{reg_C}",
    }


def apply_seasonal_platt(p_raw: np.ndarray, X: pd.DataFrame, params: dict) -> np.ndarray:
    q = np.clip(np.asarray(p_raw, float), 1e-6, 1.0 - 1e-6)
    z = logit(q)
    is_seca = (X["lluviosa"].to_numpy(float) == 0.0)
    a_l, b_l = params["lluviosa"]
    a_s, b_s = params["seca"]
    a = np.where(is_seca, a_s, a_l)
    b = np.where(is_seca, b_s, b_l)
    return expit(b + a * z)


def make_blend(hgb_feats, lr_feats, hgb_params, logreg_C, w):
    pipe_hgb = _single_pipeline("hgb", hgb_feats, **hgb_params)
    pipe_lr = _single_pipeline("logreg", lr_feats, C=logreg_C)
    return VotingClassifier(estimators=[("hgb", pipe_hgb), ("lr", pipe_lr)], voting="soft", weights=[w, 1.0 - w])


def eval_variant(
    name: str,
    df: pd.DataFrame,
    splits,
    hgb_feats: list[str],
    lr_feats: list[str],
    hgb_params: dict,
    logreg_C: float,
    w: float,
    calib_mode: str = "global",
    calib_frac: float = CALIB_FRAC,
    reg_C: float = 1.0,
    seca_weight: float = 1.0,
    ref_ap_folds: list[float] | None = None,
) -> dict:
    t0 = time.perf_counter()
    feats = list(dict.fromkeys(hgb_feats + lr_feats))
    y = df[TARGET].to_numpy().astype(int)

    def make():
        return make_blend(hgb_feats, lr_feats, hgb_params, logreg_C, w)

    ap_f, auc_f, br_f, ll_f = [], [], [], []
    oof_y, oof_p, oof_seca = [], [], []
    for tr, va in splits:
        Xtr, ytr = to_float(df.iloc[tr], feats), y[tr]
        Xva, yva = to_float(df.iloc[va], feats), y[va]

        def make_weighted():
            if seca_weight == 1.0:
                return make()
            # Wrapper ligero sin clase custom para prueba CV de pesos por estación
            sw = np.where(Xtr["lluviosa"].to_numpy(float) == 0.0, seca_weight, 1.0)
            est = make()
            # Nota: VotingClassifier no pasa sample_weight a Pipeline sin metadata routing;
            # evaluamos por ajuste directo en cada sub-estimador para explorar (iv).
            return _WeightedVoting(est, sw)

        if calib_mode == "global":
            a, b = fit_temporal_platt(make, Xtr, ytr, calib_frac=calib_frac)
            cal_params = {"lluviosa": (a, b), "seca": (a, b)}
        elif calib_mode == "seasonal_split":
            cal_params = fit_seasonal_platt(make, Xtr, ytr, calib_frac=calib_frac, reg_C=reg_C)
        elif calib_mode == "seasonal_joint":
            cal_params = fit_joint_seasonal_platt(make, Xtr, ytr, calib_frac=calib_frac, reg_C=reg_C)
        else:
            raise ValueError(calib_mode)

        if seca_weight == 1.0:
            pipe = make().fit(Xtr, ytr)
            p_raw = pipe.predict_proba(Xva)[:, 1]
        else:
            sw = np.where(Xtr["lluviosa"].to_numpy(float) == 0.0, seca_weight, 1.0)
            p_hgb = _single_pipeline("hgb", hgb_feats, **hgb_params).fit(Xtr, ytr, clf__sample_weight=sw).predict_proba(Xva)[:, 1]
            p_lr = _single_pipeline("logreg", lr_feats, C=logreg_C).fit(Xtr, ytr, clf__sample_weight=sw).predict_proba(Xva)[:, 1]
            p_raw = w * p_hgb + (1.0 - w) * p_lr

        p = apply_seasonal_platt(p_raw, Xva, cal_params)
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        ap_f.append(float(average_precision_score(yva, p)))
        auc_f.append(float(roc_auc_score(yva, p)))
        br_f.append(float(brier_score_loss(yva, p)))
        ll_f.append(log_loss_safe(yva, p))
        oof_y.append(yva)
        oof_p.append(p)
        oof_seca.append(Xva["lluviosa"].to_numpy(float) == 0.0)

    oy = np.concatenate(oof_y)
    op = np.concatenate(oof_p)
    oseca = np.concatenate(oof_seca)
    slope, _ = calibration_slope_intercept(oy, op)
    res = {
        "name": name,
        "n_features": len(feats),
        "cv_ap_mean": float(np.mean(ap_f)),
        "cv_ap_std": float(np.std(ap_f, ddof=1)),
        "cv_ap_folds": [round(x, 4) for x in ap_f],
        "cv_auc_mean": float(np.mean(auc_f)),
        "cv_logloss_mean": float(np.mean(ll_f)),
        "cv_brier_mean": float(np.mean(br_f)),
        "oof_oe": oe_ratio(oy, op),
        "oof_slope": slope,
        "oof_ece": ece_quantile(oy, op),
        "seca_ap": float(average_precision_score(oy[oseca], op[oseca])),
        "seca_oe": oe_ratio(oy[oseca], op[oseca]),
        "seca_ece": ece_quantile(oy[oseca], op[oseca]),
        "lluv_ap": float(average_precision_score(oy[~oseca], op[~oseca])),
        "lluv_oe": oe_ratio(oy[~oseca], op[~oseca]),
        "time_s": round(time.perf_counter() - t0, 2),
    }
    if ref_ap_folds is not None:
        d = np.array(ap_f) - np.array(ref_ap_folds)
        sd_diff = float(d.std(ddof=1))
        res["delta_ap_mean"] = float(d.mean())
        res["delta_ap_std"] = sd_diff
        res["wins_folds"] = int((d > 0).sum())
        res["beats_tie_rule"] = bool(d.mean() >= TIE_STD_K * sd_diff and d.mean() > 0)
    return res


def main():
    sel = json.loads((EVIDENCE / "selection.json").read_text(encoding="utf-8"))
    p_v1 = sel["params"]
    hgb_v1 = {k[4:]: v for k, v in p_v1.items() if k.startswith("hgb_")}
    lr_c_v1 = float(p_v1["logreg_C"])
    w_v1 = float(p_v1["w"])

    panel = load_gold()
    trva_raw = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    trva = add_m2_candidate_features(trva_raw)
    splits = panel_cv_splits(trva, CV_SPLITS)

    F_HGB_V1 = list(FEATURES_F123)
    F_LR_V1 = list(FEATURES_LR_STABLE)

    # (ii) Reemplazar nov_* por nov_clean_* (sin incendios); probar también quitar inc_sum4
    F_HGB_CLEAN = [
        {"nov_lag1": "nov_clean_lag1", "nov_sum4": "nov_clean_sum4", "nov_sum12": "nov_clean_sum12"}.get(c, c)
        for c in F_HGB_V1
    ]
    F_HGB_CLEAN_NOINC = [c for c in F_HGB_CLEAN if c != "inc_sum4"]

    # (iii) Interacciones estación x región y lluvia x región en LogReg
    INTER_SEASON_REG = ["amazonia_lluviosa", "costa_lluviosa", "sierra_lluviosa"]
    INTER_RAIN_REG = [
        "amazonia_rain_log1p_lag1", "costa_rain_log1p_lag1", "sierra_rain_log1p_lag1",
        "amazonia_rain_anom_ratio", "costa_rain_anom_ratio", "sierra_rain_anom_ratio",
    ]
    INTER_FOURIER1_REG = [
        "amazonia_f_sin1", "amazonia_f_cos1", "sierra_f_sin1", "sierra_f_cos1", "costa_f_sin1", "costa_f_cos1",
    ]

    F_LR_SEAS_REG = F_LR_V1 + INTER_SEASON_REG
    F_LR_RAIN_REG = F_LR_V1 + INTER_RAIN_REG
    F_LR_SEAS_RAIN_REG = F_LR_V1 + INTER_SEASON_REG + INTER_RAIN_REG
    F_LR_SEAS_F1_REG = F_LR_V1 + INTER_SEASON_REG + INTER_FOURIER1_REG

    ref = eval_variant(
        "00_v1_referencia", trva, splits, F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1,
        calib_mode="global", calib_frac=0.25,
    )
    ref_folds = ref["cv_ap_folds"]
    rows = [ref]

    experiments = [
        # (i) Calibración por estación
        ("01_i_platt_joint_cf0.50_C1.0", F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "seasonal_joint", 0.50, 1.0, 1.0),
        ("02_i_platt_joint_cf0.50_C0.25", F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "seasonal_joint", 0.50, 0.25, 1.0),
        ("03_i_platt_split_cf0.50_C0.50", F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "seasonal_split", 0.50, 0.50, 1.0),
        ("04_i_platt_global_cf0.50", F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "global", 0.50, 1.0, 1.0),
        # (ii) Limpiar nov_* de incendios
        ("05_ii_nov_clean", F_HGB_CLEAN, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        ("06_ii_nov_clean_sin_inc", F_HGB_CLEAN_NOINC, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        # (iii) Interacciones en LogReg
        ("07_iii_lr_estacion_x_region", F_HGB_V1, F_LR_SEAS_REG, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        ("08_iii_lr_lluvia_x_region", F_HGB_V1, F_LR_RAIN_REG, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        ("09_iii_lr_est_y_lluvia_x_reg", F_HGB_V1, F_LR_SEAS_RAIN_REG, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        ("10_iii_lr_est_y_fourier1_x_reg", F_HGB_V1, F_LR_SEAS_F1_REG, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        # Combinaciones (ii) + (iii) + (i)
        ("11_comb_ii_clean_iii_est_lluv", F_HGB_CLEAN, F_LR_SEAS_RAIN_REG, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        ("12_comb_ii_clean_noinc_iii_est", F_HGB_CLEAN_NOINC, F_LR_SEAS_REG, hgb_v1, lr_c_v1, w_v1, "global", 0.25, 1.0, 1.0),
        ("13_comb_ii_clean_iii_est_platt", F_HGB_CLEAN, F_LR_SEAS_REG, hgb_v1, lr_c_v1, w_v1, "seasonal_joint", 0.50, 0.5, 1.0),
        ("14_comb_ii_noinc_iii_est_lluv_platt", F_HGB_CLEAN_NOINC, F_LR_SEAS_RAIN_REG, hgb_v1, lr_c_v1, w_v1, "seasonal_joint", 0.50, 0.5, 1.0),
        # (iv) Pesos de muestra para época seca
        ("15_iv_sw_seca_1.5_platt_joint", F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "seasonal_joint", 0.50, 0.5, 1.5),
        ("16_iv_sw_seca_2.0_platt_joint", F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "seasonal_joint", 0.50, 0.5, 2.0),
    ]

    for nm, fh, fl, hp, lc, wv, cm, cf, rc, sw in experiments:
        r = eval_variant(nm, trva, splits, fh, fl, hp, lc, wv, cm, cf, rc, sw, ref_ap_folds=ref_folds)
        rows.append(r)

    out_df = pd.DataFrame(rows)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(EVIDENCE / "m2_experiments.csv", index=False)
    (EVIDENCE / "m2_experiments.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    cols_show = [
        "name", "n_features", "cv_ap_mean", "cv_ap_std", "delta_ap_mean", "delta_ap_std",
        "wins_folds", "beats_tie_rule", "cv_auc_mean", "cv_logloss_mean", "oof_oe", "oof_ece",
        "seca_ap", "seca_oe", "seca_ece", "lluv_ap", "lluv_oe", "time_s",
    ]
    print("\n=== M2.2 EXPERIMENTOS ESTACIONALES — CV TEMPORAL 4 FOLDS (SOLO TRAIN+VAL) ===")
    print(md_table(out_df[cols_show].round(4)))


if __name__ == "__main__":
    main()
