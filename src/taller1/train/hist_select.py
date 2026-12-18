"""Selección histórica (2010-2021): líneas base, sweep, Optuna simétrico (<=30 min CPU) y regla pareada.

NUNCA accede a la partición de prueba ciega (2022-2023) ni al conjunto externo (2025-2026).
Uso:
    MLFLOW_TRACKING_URI=http://127.0.0.1:5055 PYTHONPATH=src python -m taller1.train.hist_select [--trials 15]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import sklearn  # noqa: E402
import skops.io as sio  # noqa: E402

from taller1.config import (  # noqa: E402
    AUTHOR,
    CALIB_FRAC,
    COURSE,
    EVIDENCE,
    EXPERIMENT_HIST,
    FAMILIES,
    FIGURES,
    SEED,
    TOP_K,
)
from taller1.data.gold_hist import (  # noqa: E402
    FEATURES_HIST_BLEND,
    FEATURES_HIST_F123,
    FEATURES_HIST_LR_STABLE,
    FEATURES_HIST_MAIN,
    TARGET_HIST,
    load_gold_hist,
)
from taller1.models.baselines import Climatology, persistence_score  # noqa: E402
from taller1.models.calibration import apply_platt, fit_temporal_platt  # noqa: E402
from taller1.models.cv import annual_expanding_cv_splits, baseline_cv, panel_cv  # noqa: E402
from taller1.models.metrics import ap_by_region, metrics, precision_at_k_weekly  # noqa: E402
from taller1.models.pipelines import COMPLEXITY, build_pipeline, to_float  # noqa: E402
from taller1.serve.contract import probability_model_options  # noqa: E402
from taller1.tracking import hist_data_hashes, log_datasets, log_eval_artifacts, require_tracking_uri  # noqa: E402
from taller1.train.optimize import suggest  # noqa: E402
from taller1.train.select import FAMILY_COLORS, choose  # noqa: E402
from taller1.train.sweep import HGB_REG_PARAMS, HGB_TRIAL025_PARAMS  # noqa: E402
from taller1.utils import md_table, seed_everything  # noqa: E402

HIST_VAL_YEARS = (2016, 2017, 2018, 2019, 2020, 2021)
HIST_FOLD_COLS = tuple(f"cv_ap_fold{i + 1}" for i in range(len(HIST_VAL_YEARS)))
HIST_SPLIT_DESC = "train 2010-2019 | val 2020-2021 | test ciego 2022-2023 (solo hist_final.py)"

HIST_DEFAULT_FEATURES = {
    "rf": FEATURES_HIST_MAIN,
    "hgb": FEATURES_HIST_F123,
    "logreg": FEATURES_HIST_LR_STABLE,
    "blend": FEATURES_HIST_BLEND,
}

HIST_SPECS = [
    ("rf-n200-d8-leaf10", "rf", {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 10}, FEATURES_HIST_MAIN),
    ("hgb-base-trial025", "hgb", HGB_TRIAL025_PARAMS, FEATURES_HIST_MAIN),
    ("hgb-f123-reg", "hgb", HGB_REG_PARAMS, FEATURES_HIST_F123),
    ("logreg-pool-C0.05", "logreg", {"C": 0.05}, FEATURES_HIST_LR_STABLE),
    ("logreg-pool-C0.2", "logreg", {"C": 0.2}, FEATURES_HIST_LR_STABLE),
    (
        "blend65-hgb-f123-lr",
        "blend",
        {"w": 0.65, "logreg_C": 0.05, **{f"hgb_{k}": v for k, v in HGB_REG_PARAMS.items()}},
        FEATURES_HIST_BLEND,
    ),
    (
        "blend50-hgb-f123-lr",
        "blend",
        {"w": 0.50, "logreg_C": 0.05, **{f"hgb_{k}": v for k, v in HGB_REG_PARAMS.items()}},
        FEATURES_HIST_BLEND,
    ),
]


def _hist_tags(stage: str, extra: dict | None = None) -> dict:
    t = {
        "stage": stage,
        "author": AUTHOR,
        "course": COURSE,
        "problem": "afectacion vial canton-semana t+1 (historico SGR)",
        "dataset": "panel canton-semana SGR 2010-2023 + ERA5 2009-2023",
        "data": "sgr_hist_2010_2023",
        "label": TARGET_HIST,
        "split": HIST_SPLIT_DESC,
    }
    t.update(extra or {})
    return t


def _selection_data_hist():
    panel = load_gold_hist()
    tr = panel[panel["particion"] == "train"].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    va = panel[panel["particion"] == "val"].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    splits = annual_expanding_cv_splits(trva, val_years=HIST_VAL_YEARS)
    return tr, va, trva, splits


def _common_params_hist(tr, va) -> dict:
    return {
        "seed": SEED,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "mlflow": mlflow.__version__,
        "n_train": len(tr),
        "n_val": len(va),
        "pos_train": int(tr[TARGET_HIST].sum()),
        "pos_val": int(va[TARGET_HIST].sum()),
        "n_cantones": int(tr["canton_id"].nunique()),
        "cv_splits": len(HIST_VAL_YEARS),
        **{f"sha256_{k}": v for k, v in hist_data_hashes().items()},
    }


def _log_hist_baselines(tr, va, trva, splits) -> None:
    bcv = baseline_cv(trva, splits, target=TARGET_HIST, clim_freq_col="iso_week")
    y_va = va[TARGET_HIST].to_numpy().astype(int)
    clim = Climatology(target=TARGET_HIST, freq_col="iso_week").fit(tr)
    for name, p in (("persistencia", persistence_score(va)), ("climatologia", clim.score(va))):
        with mlflow.start_run(run_name=f"baseline-{name}"):
            mlflow.set_tags(_hist_tags("baseline", {"model_family": name}))
            mlflow.log_params({**_common_params_hist(tr, va), "model_family": name, "complexity_rank": 0})
            m = metrics(y_va, p, "val_")
            m[f"val_precision_at_{TOP_K}"] = precision_at_k_weekly(va, p, TOP_K, target=TARGET_HIST)
            m.update({f"val_ap_region_{r}": v for r, v in ap_by_region(va, p, target=TARGET_HIST).items()})
            m.update({
                "cv_ap_mean": bcv[name]["ap_mean"],
                "cv_ap_std": bcv[name]["ap_std"],
                "fit_time_s": 0.0,
                "model_size_mb": 0.0,
                **{f"cv_ap_fold{i + 1}": v for i, v in enumerate(bcv[name]["ap_folds"])},
            })
            mlflow.log_metrics({k: float(v) for k, v in m.items() if np.isfinite(v)})
            log_eval_artifacts(va, y_va, p, "val", target=TARGET_HIST)
            print(f"baseline-{name:14s} val_AP={m['val_average_precision']:.4f} cv_AP={m['cv_ap_mean']:.4f}", flush=True)


def _log_hist_model_run(name, family, params, stage, tr, va, trva, splits, extra_tags=None, features=None):
    feats = list(features or HIST_DEFAULT_FEATURES[family])

    def make():
        return build_pipeline(family, feats, **params)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(_hist_tags(stage, {"model_family": family, **(extra_tags or {})}))
        Xtr = to_float(tr, feats, dtype="float32")
        Xva = to_float(va, feats, dtype="float32")
        y_tr = tr[TARGET_HIST].to_numpy().astype(int)
        y_va = va[TARGET_HIST].to_numpy().astype(int)

        platt_a, platt_b = fit_temporal_platt(make, Xtr, y_tr, calib_frac=CALIB_FRAC)

        mlflow.log_params({
            **_common_params_hist(tr, va),
            "model_family": family,
            "complexity_rank": COMPLEXITY[family],
            "features": ",".join(feats),
            "n_features": len(feats),
            "calib_frac": CALIB_FRAC,
            "platt_a": round(platt_a, 8),
            "platt_b": round(platt_b, 8),
            "clf_params_json": json.dumps(params, sort_keys=True),
            **{f"clf__{k}": str(v) for k, v in params.items()},
        })
        log_datasets({"train": tr, "validation": va}, features=feats, target=TARGET_HIST)

        pipe = make()
        t = time.perf_counter()
        pipe.fit(Xtr, y_tr)
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        p_raw = pipe.predict_proba(Xva)[:, 1]
        pred_s = time.perf_counter() - t
        p = apply_platt(p_raw, platt_a, platt_b)

        m = metrics(y_va, p, "val_")
        m[f"val_precision_at_{TOP_K}"] = precision_at_k_weekly(va, p, TOP_K, target=TARGET_HIST)
        m.update({f"val_ap_region_{r}": v for r, v in ap_by_region(va, p, target=TARGET_HIST).items()})

        cv = panel_cv(
            make,
            trva,
            feats,
            splits,
            calib_frac=CALIB_FRAC,
            target=TARGET_HIST,
            float_dtype="float32",
        )
        m.update({
            "cv_ap_mean": cv["ap_mean"],
            "cv_ap_std": cv["ap_std"],
            "cv_roc_auc_mean": cv["auc_mean"],
            "cv_brier_mean": cv["brier_mean"],
            "cv_logloss_mean": cv["logloss_mean"],
            "cv_p10_mean": cv["p10_mean"],
            "oof_oe": cv["oof_oe"],
            "oof_slope": cv["oof_slope"],
            "oof_ece": cv["oof_ece"],
            "cv_time_s": cv["time_s"],
            "fit_time_s": fit_s,
            "predict_time_s": pred_s,
            **{f"cv_ap_fold{i + 1}": v for i, v in enumerate(cv["ap_folds"])},
        })
        m["model_size_mb"] = len(sio.dumps(pipe)) / 1e6
        mlflow.log_metrics({k: float(v) for k, v in m.items() if np.isfinite(v)})
        opts = probability_model_options(pipe, Xva.head(20))
        mlflow.log_param("skops_trusted_types", ",".join(opts["skops_trusted_types"]))
        log_eval_artifacts(va, y_va, p, "val", target=TARGET_HIST)
        mlflow.log_dict(
            {
                "val_years": list(HIST_VAL_YEARS),
                "ap_folds": [float(v) for v in cv["ap_folds"]],
                "platt_a": platt_a,
                "platt_b": platt_b,
                "calib_frac": CALIB_FRAC,
                "oof_oe": cv["oof_oe"],
                "oof_slope": cv["oof_slope"],
                "oof_ece": cv["oof_ece"],
            },
            "eval/cv_folds.json",
        )
        info = mlflow.sklearn.log_model(pipe, name="model", **opts)
        mlflow.set_tag("model_uri", info.model_uri)
        print(
            f"{name:34s} val_AP={m['val_average_precision']:.4f} cv_AP={cv['ap_mean']:.4f}"
            f"+-{cv['ap_std']:.4f} O/E={cv['oof_oe']:.3f} fit={fit_s:.2f}s size={m['model_size_mb']:.1f}MB",
            flush=True,
        )
        return run.info.run_id, m


def _run_optuna_family(fam: str, n_trials: int, timeout_s: int, tr, va, trva, splits) -> None:
    feats = HIST_DEFAULT_FEATURES[fam]

    def objective(trial):
        params = suggest(trial, fam)
        res = panel_cv(
            lambda: build_pipeline(fam, feats, **params),
            trva,
            feats,
            splits,
            target=TARGET_HIST,
            float_dtype="float32",
        )
        trial.set_user_attr("params", params)
        trial.set_user_attr("cv", {k: (list(map(float, v)) if k == "ap_folds" else float(v)) for k, v in res.items()})
        return res["ap_mean"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"hist-{fam}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)
    elapsed = time.perf_counter() - t0
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    with mlflow.start_run(run_name=f"optuna-{fam}") as parent:
        mlflow.set_tags(_hist_tags("optuna-study", {"model_family": fam, "sampler": "TPESampler(seed=42)"}))
        mlflow.log_params({
            "n_trials": len(done),
            "seed": SEED,
            "best_trial": best.number,
            "model_family": fam,
            "n_features": len(feats),
            "timeout_s": timeout_s,
        })
        mlflow.log_metrics({
            "best_cv_ap_mean": best.value,
            "best_cv_ap_std": best.user_attrs["cv"]["ap_std"],
            "elapsed_s": elapsed,
        })
        for t in done:
            cv = t.user_attrs["cv"]
            with mlflow.start_run(run_name=f"trial-{t.number:03d}-{fam}", nested=True):
                mlflow.set_tags(_hist_tags("optuna-trial", {"model_family": fam, "trial_number": str(t.number)}))
                mlflow.log_params({f"clf__{k}": str(v) for k, v in t.user_attrs["params"].items()})
                mlflow.log_metrics({
                    "cv_ap_mean": cv["ap_mean"],
                    "cv_ap_std": cv["ap_std"],
                    "cv_roc_auc_mean": cv["auc_mean"],
                    "cv_brier_mean": cv["brier_mean"],
                    "cv_logloss_mean": cv["logloss_mean"],
                    "cv_time_s": cv["time_s"],
                })
        parent_id = parent.info.run_id
    print(f"optuna-{fam}: {len(done)} trials en {elapsed:.0f}s; mejor #{best.number} CV-AP={best.value:.4f}", flush=True)
    _log_hist_model_run(
        f"finalista-{fam}-trial{best.number:03d}",
        fam,
        best.user_attrs["params"],
        "finalist",
        tr,
        va,
        trva,
        splits,
        extra_tags={"optuna_parent_run_id": parent_id, "optuna_trial": str(best.number)},
        features=feats,
    )


def _select_best() -> dict:
    cols = {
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
        **{f"metrics.{c}": c for c in HIST_FOLD_COLS},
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
    exp = mlflow.get_experiment_by_name(EXPERIMENT_HIST)
    runs = mlflow.search_runs([exp.experiment_id], max_results=5000)
    df = runs.reindex(columns=list(cols)).rename(columns=cols)
    df = df[df["stage"].isin(("baseline", "sweep", "finalist"))]
    df = df.sort_values(["stage", "cv_ap_mean"], ascending=[True, False]).reset_index(drop=True)

    top, dec = choose(df, fold_cols=HIST_FOLD_COLS)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVIDENCE / "hist_comparison.csv", index=False)
    drop_cols = [c for c in ("params", "features") if c in df.columns]
    (EVIDENCE / "hist_comparison.md").write_text(md_table(df.drop(columns=drop_cols).round(4)), encoding="utf-8")

    feats_raw = top.get("features") if "features" in top.index else None
    feats = [c for c in str(feats_raw).split(",") if c] if isinstance(feats_raw, str) and feats_raw else None
    sel = {
        "experiment": EXPERIMENT_HIST,
        "val_years": list(HIST_VAL_YEARS),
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
    (EVIDENCE / "hist_selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    d = df.sort_values("cv_ap_mean")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(d) + 1.5))
    colors = ["#999999" if s == "baseline" else FAMILY_COLORS.get(f, "#4c78a8") for s, f in zip(d["stage"], d["family"])]
    ax.barh(d["run"], d["cv_ap_mean"], xerr=d["cv_ap_std"], color=colors, capsize=3)
    ax.set_xlabel("AP medio en CV temporal anual 2016-2021 (± std entre 6 folds)")
    ax.set_title("Comparación histórica SGR 2010-2021 (mlflow.search_runs)")
    fig.tight_layout()
    fig.savefig(FIGURES / "hist_cv_comparison.png", dpi=130)
    with mlflow.start_run(run_name="seleccion-historica"):
        mlflow.set_tags(_hist_tags("selection", {"selected_run_id": top["run_id"], "selected_family": top["family"]}))
        mlflow.log_dict(sel, "hist_selection.json")
        mlflow.log_artifact(str(EVIDENCE / "hist_comparison.csv"))
        mlflow.log_figure(fig, "hist_cv_comparison.png")
    plt.close(fig)
    print(md_table(df.drop(columns=drop_cols).round(4)))
    print(json.dumps({k: sel[k] for k in ("run", "family", "cv_ap_mean", "cv_ap_std", "empate", "criterio_empate")}, ensure_ascii=False))
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=15, help="trials de Optuna por familia (simétrico)")
    ap.add_argument("--timeout-per-family", type=int, default=420, help="tope en segundos por familia (4x420=28 min)")
    ap.add_argument("--select-only", action="store_true", help="solo ejecuta comparación/selección sobre runs existentes")
    args = ap.parse_args()

    seed_everything(SEED)
    require_tracking_uri(EXPERIMENT_HIST)
    if args.select_only:
        _select_best()
        return

    tr, va, trva, splits = _selection_data_hist()
    _log_hist_baselines(tr, va, trva, splits)
    for name, fam, params, feats in HIST_SPECS:
        _log_hist_model_run(name, fam, params, "sweep", tr, va, trva, splits, features=feats)
    for fam in FAMILIES:
        _run_optuna_family(fam, args.trials, args.timeout_per_family, tr, va, trva, splits)
    _select_best()


if __name__ == "__main__":
    main()
