#!/usr/bin/env python3
"""Desglose de métricas por estación (`lluviosa` / `seca`), por región y por estación × región
para el modelo v1 (OOF de CV temporal en `train+val` y evaluación en `test` viejo).

Uso:
    PYTHONPATH=.:src python scripts/season_breakdown.py
"""
import json
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from taller1.config import CALIB_FRAC, CV_SPLITS, EVIDENCE, FIGURES, ROOT  # noqa: E402
from taller1.data.gold import TARGET, load_gold  # noqa: E402
from taller1.models.calibration import apply_platt, fit_temporal_platt  # noqa: E402
from taller1.models.cv import panel_cv_splits  # noqa: E402
from taller1.models.metrics import calibration_slope_intercept, ece_quantile, log_loss_safe, oe_ratio  # noqa: E402
from taller1.models.pipelines import build_pipeline, to_float  # noqa: E402
from taller1.utils import md_table  # noqa: E402


def _group_metrics(df: pd.DataFrame, p: np.ndarray, group_col: str | list[str], target: str = TARGET) -> list[dict]:
    rows = []
    y_all = df[target].to_numpy().astype(int)
    for key, idx in df.groupby(group_col, sort=True).indices.items():
        y = y_all[idx]
        pk = p[idx]
        n = int(len(y))
        pos = int(y.sum())
        has_both = 0 < pos < n
        ap = float(average_precision_score(y, pk)) if has_both else float("nan")
        auc = float(roc_auc_score(y, pk)) if has_both else float("nan")
        oe = oe_ratio(y, pk)
        ece = ece_quantile(y, pk)
        slope = calibration_slope_intercept(y, pk)[0] if has_both else float("nan")
        ll = log_loss_safe(y, pk) if has_both else float("nan")
        label = " × ".join(map(str, key)) if isinstance(key, tuple) else str(key)
        rows.append({
            "segmento": label,
            "n": n,
            "positivos": pos,
            "prevalencia": float(pos / n),
            "ap": ap,
            "roc_auc": auc,
            "logloss": ll,
            "oe": oe,
            "slope": slope,
            "ece": ece,
        })
    return rows


def compute_oof_v1(trva: pd.DataFrame, manifest: dict, sel: dict) -> tuple[pd.DataFrame, np.ndarray]:
    feats = list(manifest["input_columns"])
    params = dict(sel["params"])
    fam = manifest.get("model_family", "blend")
    splits = panel_cv_splits(trva, CV_SPLITS)
    y = trva[TARGET].to_numpy().astype(int)

    def make():
        return build_pipeline(fam, feats, **params)

    oof_idx, oof_p = [], []
    for tr, va in splits:
        Xtr, ytr = to_float(trva.iloc[tr], feats), y[tr]
        Xva = to_float(trva.iloc[va], feats)
        a, b = fit_temporal_platt(make, Xtr, ytr, calib_frac=CALIB_FRAC)
        pipe = make().fit(Xtr, ytr)
        p = apply_platt(pipe.predict_proba(Xva)[:, 1], a, b)
        oof_idx.append(va)
        oof_p.append(np.clip(p, 1e-9, 1.0 - 1e-9))

    idx = np.concatenate(oof_idx)
    p_oof = np.concatenate(oof_p)
    return trva.iloc[idx].reset_index(drop=True), p_oof


def main():
    manifest = json.loads((ROOT / "release" / "manifest.json").read_text(encoding="utf-8"))
    sel = json.loads((EVIDENCE / "selection.json").read_text(encoding="utf-8"))
    test_ref = json.loads((EVIDENCE / "test_once.json").read_text(encoding="utf-8"))

    panel = load_gold()
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    te = panel[panel["particion"] == "test"].sort_values(["semana", "canton_id"]).reset_index(drop=True)

    oof_df, p_oof = compute_oof_v1(trva, manifest, sel)
    oof_df = oof_df.copy()
    oof_df["estacion"] = np.where(oof_df["lluviosa"] == 1.0, "lluviosa", "seca")
    oof_df["estacion_region"] = oof_df["estacion"] + "_" + oof_df["region"]

    # Paridad con O/E de v1 registrado en selection/comparison
    assert abs(oe_ratio(oof_df[TARGET].to_numpy().astype(int), p_oof) - 0.823540) < 1e-4

    feats = list(manifest["input_columns"])
    model = joblib.load(ROOT / "release" / "model.joblib")
    p_te_raw = model.predict_proba(to_float(te, feats))[:, 1]
    p_te = apply_platt(p_te_raw, float(manifest["platt_a"]), float(manifest["platt_b"]))
    assert abs(average_precision_score(te[TARGET].to_numpy().astype(int), p_te) - test_ref["modelo"]["test_average_precision"]) < 1e-9

    te = te.copy()
    te["estacion"] = np.where(te["lluviosa"] == 1.0, "lluviosa", "seca")
    te["estacion_region"] = te["estacion"] + "_" + te["region"]

    out = {
        "modelo": f"{manifest['registered_model']} v{manifest['model_version']} ({sel['run']})",
        "definicion_estacion": "lluviosa si mes ISO in {1,2,3,4,5} (lluviosa==1.0), seca en caso contrario",
        "cv_oof": {
            "global": _group_metrics(oof_df.assign(_all="global"), p_oof, "_all")[0],
            "por_estacion": _group_metrics(oof_df, p_oof, "estacion"),
            "por_region": _group_metrics(oof_df, p_oof, "region"),
            "por_estacion_region": _group_metrics(oof_df, p_oof, ["estacion", "region"]),
        },
        "test_viejo": {
            "global": _group_metrics(te.assign(_all="global"), p_te, "_all")[0],
            "por_estacion": _group_metrics(te, p_te, "estacion"),
            "por_region": _group_metrics(te, p_te, "region"),
            "por_estacion_region": _group_metrics(te, p_te, ["estacion", "region"]),
        },
    }

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "season_breakdown.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    sections = [
        "# Desglose por estación y región — Modelo v1 (`finalista-blend-trial027`)\n",
        f"Definición de estación: `{out['definicion_estacion']}`.\n",
        "## 1. CV temporal OOF (`train+val`, 4 folds)\n",
        "### Por estación\n" + md_table(pd.DataFrame(out["cv_oof"]["por_estacion"]).round(4)),
        "\n### Por región\n" + md_table(pd.DataFrame(out["cv_oof"]["por_region"]).round(4)),
        "\n### Por estación × región\n" + md_table(pd.DataFrame(out["cv_oof"]["por_estacion_region"]).round(4)),
        "\n## 2. Test viejo (`2026-05-04`..`2026-08-24`, no ciego)\n",
        "### Por estación\n" + md_table(pd.DataFrame(out["test_viejo"]["por_estacion"]).round(4)),
        "\n### Por región\n" + md_table(pd.DataFrame(out["test_viejo"]["por_region"]).round(4)),
        "\n### Por estación × región\n" + md_table(pd.DataFrame(out["test_viejo"]["por_estacion_region"]).round(4)),
    ]
    (EVIDENCE / "season_breakdown.md").write_text("\n".join(sections) + "\n", encoding="utf-8")

    # Figura comparativa por estación y región (CV OOF vs Test viejo)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cv_est = pd.DataFrame(out["cv_oof"]["por_estacion"])
    te_est = pd.DataFrame(out["test_viejo"]["por_estacion"])
    x = np.arange(len(cv_est))
    w = 0.35
    axes[0].bar(x - w / 2, cv_est["ap"], w, label="CV OOF AP", color="#4c78a8")
    axes[0].bar(x + w / 2, te_est["ap"], w, label="Test viejo AP", color="#e45756")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cv_est["segmento"])
    axes[0].set_ylabel("AP")
    axes[0].set_title("AP por estación (v1)")
    axes[0].legend()

    cv_reg = pd.DataFrame(out["cv_oof"]["por_region"]).dropna(subset=["ap"])
    te_reg = pd.DataFrame(out["test_viejo"]["por_region"]).set_index("segmento").reindex(cv_reg["segmento"]).reset_index()
    xr = np.arange(len(cv_reg))
    axes[1].bar(xr - w / 2, cv_reg["oe"], w, label="CV OOF O/E", color="#54a24b")
    axes[1].bar(xr + w / 2, te_reg["oe"], w, label="Test viejo O/E", color="#f58518")
    axes[1].axhline(1.0, color="k", ls="--", lw=1, label="Calibración ideal (1.0)")
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(cv_reg["segmento"])
    axes[1].set_ylabel("Razón O/E")
    axes[1].set_title("Calibración O/E por región (v1)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "season_breakdown.png", dpi=130)
    plt.close(fig)
    print("\n".join(sections))


if __name__ == "__main__":
    main()
