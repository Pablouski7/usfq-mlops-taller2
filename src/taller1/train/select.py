"""Comparación por API (mlflow.search_runs) y selección pareada por folds (ver config.py).
No usa la partición reservada. Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.train.select
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402

from taller1.config import EVIDENCE, EXPERIMENT, FIGURES, TIE_STD_K, TOP_K  # noqa: E402
from taller1.tracking import require_tracking_uri, tags  # noqa: E402
from taller1.utils import md_table  # noqa: E402

COLS = {
    "tags.mlflow.runName": "run",
    "tags.stage": "stage",
    "tags.model_family": "family",
    "run_id": "run_id",
    "metrics.val_average_precision": "val_ap",
    "metrics.val_roc_auc": "val_auc",
    "metrics.val_brier": "val_brier",
    f"metrics.val_precision_at_{TOP_K}": f"val_p_at_{TOP_K}",
    "metrics.cv_ap_mean": "cv_ap_mean",
    "metrics.cv_ap_std": "cv_ap_std",
    "metrics.cv_ap_fold1": "cv_ap_fold1",
    "metrics.cv_ap_fold2": "cv_ap_fold2",
    "metrics.cv_ap_fold3": "cv_ap_fold3",
    "metrics.cv_ap_fold4": "cv_ap_fold4",
    "metrics.cv_roc_auc_mean": "cv_auc_mean",
    "metrics.cv_logloss_mean": "cv_logloss_mean",
    "metrics.cv_brier_mean": "cv_brier_mean",
    "metrics.oof_oe": "oof_oe",
    "metrics.oof_slope": "oof_slope",
    "metrics.oof_ece": "oof_ece",
    "metrics.fit_time_s": "fit_time_s",
    "metrics.predict_time_s": "predict_time_s",
    "metrics.model_size_mb": "model_size_mb",
    "params.features": "features",
    "params.clf_params_json": "params",
}
STAGES = ("baseline", "sweep", "finalist")
FOLD_COLS = ("cv_ap_fold1", "cv_ap_fold2", "cv_ap_fold3", "cv_ap_fold4")
CRITERIO = (
    "1) válido si CV-AP medio > CV-AP de ambas líneas base; 2) mejor run por familia (sweep+finalist) por CV-AP; "
    f"3) gana la familia con mayor CV-AP salvo empate (dif < {TIE_STD_K} x std diferencia pareada por fold), "
    "en cuyo caso gana el de menor model_size_mb y luego menor fit_time_s"
)
FAMILY_COLORS = {"rf": "#4c78a8", "hgb": "#f58518", "logreg": "#54a24b", "blend": "#e45756"}


def comparison_table():
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    runs = mlflow.search_runs([exp.experiment_id], max_results=5000)
    df = runs.reindex(columns=list(COLS)).rename(columns=COLS)
    df = df[df["stage"].isin(STAGES)]
    return df.sort_values(["stage", "cv_ap_mean"], ascending=[True, False]).reset_index(drop=True)


def choose(df, k=TIE_STD_K, fold_cols=FOLD_COLS):
    base = float(df.loc[df["stage"] == "baseline", "cv_ap_mean"].max())
    models = df[df["stage"].isin(["sweep", "finalist"])]
    best = models.sort_values("cv_ap_mean", ascending=False).groupby("family", sort=False).head(1)
    valid = best[best["cv_ap_mean"] > base].sort_values("cv_ap_mean", ascending=False)
    if valid.empty:
        raise SystemExit("Ningún modelo supera a las líneas base en CV-AP: no hay candidato")

    top, empate, umbral = valid.iloc[0], False, None
    criterio_empate = "sin_segundo_candidato"
    delta_ap_mean = None
    delta_ap_std_pareada = None

    if len(valid) > 1:
        second = valid.iloc[1]
        delta_ap_mean = float(top["cv_ap_mean"]) - float(second["cv_ap_mean"])
        has_folds = all(c in valid.columns for c in fold_cols) and bool(
            valid.iloc[:2][list(fold_cols)].notna().all().all()
        )
        if has_folds:
            f_top = top[list(fold_cols)].to_numpy(dtype=float)
            f_sec = second[list(fold_cols)].to_numpy(dtype=float)
            diff = f_top - f_sec
            delta_ap_std_pareada = float(np.std(diff, ddof=1))
            umbral = float(k * delta_ap_std_pareada)
            criterio_empate = "diferencia_pareada_folds"
        else:
            umbral = float(k * max(float(top["cv_ap_std"]), float(second["cv_ap_std"])))
            criterio_empate = "max_std_fallback"

        if delta_ap_mean < umbral:
            empate = True
            top = valid.iloc[:2].sort_values(["model_size_mb", "fit_time_s"]).iloc[0]

    dec = {
        "criterio": CRITERIO,
        "criterio_empate": criterio_empate,
        "mejor_linea_base_cv_ap": base,
        "empate": empate,
        "delta_ap_mean": delta_ap_mean,
        "delta_ap_std_pareada": delta_ap_std_pareada,
        "umbral_empate": umbral,
        "mejor_por_familia": best[["run", "family", "cv_ap_mean", "cv_ap_std", "model_size_mb", "fit_time_s"]]
        .to_dict(orient="records"),
    }
    return top, dec


def main():
    require_tracking_uri()
    df = comparison_table()
    top, dec = choose(df)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVIDENCE / "comparison.csv", index=False)
    drop_cols = [c for c in ("params", "features") if c in df.columns]
    (EVIDENCE / "comparison.md").write_text(md_table(df.drop(columns=drop_cols).round(4)), encoding="utf-8")

    feats_raw = top.get("features") if "features" in top.index else None
    feats = [c for c in str(feats_raw).split(",") if c] if isinstance(feats_raw, str) and feats_raw else None
    sel = {
        "run": top["run"],
        "run_id": top["run_id"],
        "family": top["family"],
        "params": json.loads(top["params"]),
        "features": feats,
        "cv_ap_mean": float(top["cv_ap_mean"]),
        "cv_ap_std": float(top["cv_ap_std"]),
        "val_ap": float(top["val_ap"]),
        **dec,
    }
    (EVIDENCE / "selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")

    d = df.sort_values("cv_ap_mean")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(d) + 1.5))
    colors = ["#999999" if s == "baseline" else FAMILY_COLORS.get(f, "#4c78a8") for s, f in zip(d["stage"], d["family"])]
    ax.barh(d["run"], d["cv_ap_mean"], xerr=d["cv_ap_std"], color=colors, capsize=3)
    ax.set_xlabel("AP medio en CV temporal (± std entre folds)")
    ax.set_title("Comparación por API (mlflow.search_runs)")
    fig.tight_layout()
    fig.savefig(FIGURES / "cv_comparison.png", dpi=130)
    with mlflow.start_run(run_name="seleccion"):
        mlflow.set_tags(tags("selection", {"selected_run_id": top["run_id"], "selected_family": top["family"]}))
        mlflow.log_dict(sel, "selection.json")
        mlflow.log_artifact(str(EVIDENCE / "comparison.csv"))
        mlflow.log_figure(fig, "cv_comparison.png")
    plt.close(fig)
    print(md_table(df.drop(columns=drop_cols).round(4)))
    print(json.dumps({k: sel[k] for k in ("run", "family", "cv_ap_mean", "cv_ap_std", "empate", "criterio_empate")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
