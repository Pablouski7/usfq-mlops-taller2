#!/usr/bin/env python3
"""Evaluación complementaria de calibración estacional (sin recorte del 50% en est_cal) + interacción estación x región.
Solo CV temporal sobre train+val; nunca toca test.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from exp_m2_seasonal import add_m2_candidate_features, apply_seasonal_platt, make_blend  # noqa: E402
from taller1.config import CV_SPLITS, EVIDENCE, TIE_STD_K  # noqa: E402
from taller1.data.gold import FEATURES_F123, FEATURES_LR_STABLE, TARGET, load_gold  # noqa: E402
from taller1.models.calibration import fit_temporal_platt  # noqa: E402
from taller1.models.cv import panel_cv_splits  # noqa: E402
from taller1.models.metrics import calibration_slope_intercept, ece_quantile, log_loss_safe, oe_ratio  # noqa: E402
from taller1.models.pipelines import to_float  # noqa: E402
from taller1.utils import md_table  # noqa: E402


def fit_expanding_seasonal_platt(make_fn, X: pd.DataFrame, y: np.ndarray, reg_C: float = 0.5) -> dict:
    """Calibración Platt temporal expansiva (bloques 50->75% y 75->100%) para cubrir ambas estaciones."""
    n = len(y)
    c1, c2 = int(n * 0.50), int(n * 0.75)
    p1 = make_fn().fit(X.iloc[:c1], y[:c1]).predict_proba(X.iloc[c1:c2])[:, 1]
    p2 = make_fn().fit(X.iloc[:c2], y[:c2]).predict_proba(X.iloc[c2:])[:, 1]
    p_oof = np.clip(np.concatenate([p1, p2]), 1e-6, 1.0 - 1e-6)
    z = np.log(p_oof / (1.0 - p_oof))
    y_cal = y[c1:]
    is_seca = (X.iloc[c1:]["lluviosa"].to_numpy(float) == 0.0).astype(float)

    pos_seca = int(y_cal[is_seca == 1.0].sum()) if (is_seca == 1.0).any() else 0
    pos_lluv = int(y_cal[is_seca == 0.0].sum()) if (is_seca == 0.0).any() else 0
    if pos_seca < 10 or pos_lluv < 10:
        cal = LogisticRegression(C=10.0, max_iter=1000).fit(z.reshape(-1, 1), y_cal)
        a0, b0 = float(cal.coef_[0, 0]), float(cal.intercept_[0])
        return {"lluviosa": (a0, b0), "seca": (a0, b0)}

    Xc = np.column_stack([z, is_seca, is_seca * z])
    cal = LogisticRegression(C=reg_C, max_iter=1000).fit(Xc, y_cal)
    b0 = float(cal.intercept_[0])
    a_z, d_b, d_a = [float(v) for v in cal.coef_[0]]
    return {"lluviosa": (a_z, b0), "seca": (a_z + d_a, b0 + d_b)}


def eval_calib(name, df, splits, hgb_feats, lr_feats, hgb_p, lr_c, w, mode, reg_C=0.5, ref_folds=None):
    feats = list(dict.fromkeys(hgb_feats + lr_feats))
    y = df[TARGET].to_numpy().astype(int)

    def make():
        return make_blend(hgb_feats, lr_feats, hgb_p, lr_c, w)

    ap_f, auc_f, br_f, ll_f = [], [], [], []
    oof_y, oof_p, oof_seca = [], [], []
    for tr, va in splits:
        Xtr, ytr = to_float(df.iloc[tr], feats), y[tr]
        Xva, yva = to_float(df.iloc[va], feats), y[va]
        if mode == "global_25":
            a, b = fit_temporal_platt(make, Xtr, ytr, calib_frac=0.25)
            cp = {"lluviosa": (a, b), "seca": (a, b)}
        elif mode == "expanding_global":
            cp = fit_expanding_seasonal_platt(make, Xtr, ytr, reg_C=0.0) if False else None
            # global sobre bloques expansivos 50->100
            n = len(ytr)
            c1, c2 = int(n * 0.50), int(n * 0.75)
            p1 = make().fit(Xtr.iloc[:c1], ytr[:c1]).predict_proba(Xtr.iloc[c1:c2])[:, 1]
            p2 = make().fit(Xtr.iloc[:c2], ytr[:c2]).predict_proba(Xtr.iloc[c2:])[:, 1]
            p_oof = np.clip(np.concatenate([p1, p2]), 1e-6, 1.0 - 1e-6)
            z = np.log(p_oof / (1.0 - p_oof)).reshape(-1, 1)
            cal = LogisticRegression(C=10.0, max_iter=1000).fit(z, ytr[c1:])
            a0, b0 = float(cal.coef_[0, 0]), float(cal.intercept_[0])
            cp = {"lluviosa": (a0, b0), "seca": (a0, b0)}
        elif mode == "expanding_seasonal":
            cp = fit_expanding_seasonal_platt(make, Xtr, ytr, reg_C=reg_C)
        else:
            raise ValueError(mode)

        pipe = make().fit(Xtr, ytr)
        p = apply_seasonal_platt(pipe.predict_proba(Xva)[:, 1], Xva, cp)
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
        "cv_ap_mean": float(np.mean(ap_f)),
        "cv_ap_std": float(np.std(ap_f, ddof=1)),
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
    }
    if ref_folds is not None:
        d = np.array(ap_f) - np.array(ref_folds)
        sd_diff = float(d.std(ddof=1))
        res["delta_ap_mean"] = float(d.mean())
        res["delta_ap_std"] = sd_diff
        res["wins_folds"] = int((d > 0).sum())
        res["beats_tie_rule"] = bool(d.mean() >= TIE_STD_K * sd_diff and d.mean() > 0)
    res["cv_ap_folds"] = [round(x, 4) for x in ap_f]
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
    F_LR_SEAS_REG = F_LR_V1 + ["amazonia_lluviosa", "costa_lluviosa", "sierra_lluviosa"]

    r0 = eval_calib("v1_ref_global25", trva, splits, F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "global_25")
    rf = r0["cv_ap_folds"]
    rows = [
        r0,
        eval_calib("v1_expanding_global", trva, splits, F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "expanding_global", ref_folds=rf),
        eval_calib("v1_expanding_seasonal_C0.5", trva, splits, F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "expanding_seasonal", 0.5, ref_folds=rf),
        eval_calib("v1_expanding_seasonal_C0.1", trva, splits, F_HGB_V1, F_LR_V1, hgb_v1, lr_c_v1, w_v1, "expanding_seasonal", 0.1, ref_folds=rf),
        eval_calib("iii_seas_reg_global25", trva, splits, F_HGB_V1, F_LR_SEAS_REG, hgb_v1, lr_c_v1, w_v1, "global_25", ref_folds=rf),
        eval_calib("iii_seas_reg_exp_seas_C0.5", trva, splits, F_HGB_V1, F_LR_SEAS_REG, hgb_v1, lr_c_v1, w_v1, "expanding_seasonal", 0.5, ref_folds=rf),
    ]
    df = pd.DataFrame(rows)
    (EVIDENCE / "m2_experiments_calib.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md_table(df.drop(columns=["cv_ap_folds"]).round(4)))


if __name__ == "__main__":
    main()
