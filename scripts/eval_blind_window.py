#!/usr/bin/env python3
"""Construye y evalúa UNA sola vez la ventana ciega (>= 2026-08-31) usando el modelo congelado.
Se niega a ejecutarse si existe `mlflow/evidence/blind_test.lock` o si falta `data/bronze_blind/sgr/p0.json`.

Uso:
    python scripts/eval_blind_window.py
"""
import glob
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from taller1.config import (  # noqa: E402
    EVIDENCE,
    GEO_FULL,
    SILVER_CANTONES,
    SILVER_MIT,
    SILVER_RAIN,
    SILVER_SGR,
    TOP_K,
)
from taller1.data.features import add_causal_features  # noqa: E402
from taller1.data.geo import ALIASES, Cantones, norm_name  # noqa: E402
from taller1.data.gold import (  # noqa: E402
    LAGS,
    PRIOR_A,
    PRIOR_P,
    TARGET,
    partition_of,
    week_start,
    weekly_counts,
)
from taller1.data.silver import KEEP, load_sgr  # noqa: E402
from taller1.models.baselines import Climatology, persistence_score  # noqa: E402
from taller1.models.calibration import apply_platt  # noqa: E402
from taller1.models.metrics import (  # noqa: E402
    ap_by_region,
    boot_ci,
    calibration_slope_intercept,
    ece_quantile,
    metrics,
    oe_ratio,
    precision_at_k_weekly,
)
from taller1.models.pipelines import to_float  # noqa: E402
from scripts.season_breakdown import _group_metrics  # noqa: E402

BLIND_BRONZE = _ROOT / "data" / "bronze_blind"
BLIND_GOLD_DIR = _ROOT / "data" / "gold_blind"
LOCK_PATH = EVIDENCE / "blind_test.lock"
OUT_PATH = EVIDENCE / "blind_test.json"
TZ_ECU = timezone(timedelta(hours=-5))


def _locate_sgr(sgr: pd.DataFrame, cant: Cantones) -> pd.DataFrame:
    import collections
    gname = [norm_name(n) for n in cant.names]
    by_name = collections.defaultdict(list)
    for i, n in enumerate(gname):
        by_name[n].append(i)
    pip = cant.locate(sgr["longitud"].to_numpy(float), sgr["latitud"].to_numpy(float))
    final = []
    for nm, p in zip(sgr["canton"], pip):
        key = ALIASES.get(norm_name(nm), norm_name(nm))
        cands = by_name.get(key, [])
        if len(cands) == 1:
            final.append(cands[0])
        elif len(cands) > 1:
            final.append(p if p in cands else -1)
        elif p >= 0:
            final.append(p)
        else:
            final.append(-1)
    sgr["canton_id"] = [cant.ids[i] if i >= 0 else "" for i in final]
    return sgr


def _build_blind_rain(cant_ids: list[str]) -> pd.DataFrame:
    daily = []
    for f in sorted(glob.glob(str(BLIND_BRONZE / "open_meteo" / "lote_*.json"))):
        res = json.loads(Path(f).read_text(encoding="utf-8"))
        res = res if isinstance(res, list) else [res]
        # Mapear por orden de cantones en SILVER_CANTONES
        b = int(Path(f).stem.split("_")[1])
        sub_ids = cant_ids[b : b + len(res)]
        for cid, r in zip(sub_ids, res):
            d = pd.DataFrame({"fecha": r["daily"]["time"], "mm": r["daily"]["precipitation_sum"]})
            d["canton_id"] = cid
            daily.append(d)
    d = pd.concat(daily, ignore_index=True)
    d["fecha"] = pd.to_datetime(d["fecha"])
    d["semana"] = (d["fecha"] - pd.to_timedelta(d["fecha"].dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    w = d.groupby(["canton_id", "semana"]).agg(
        lluvia_suma=("mm", "sum"), lluvia_max_dia=("mm", "max"), n_dias=("mm", "count")
    ).reset_index()
    return w[w["n_dias"] == 7].drop(columns="n_dias").round(2)


def main():
    if LOCK_PATH.exists():
        raise SystemExit(f"Ya existe bloqueo de test ciego ({LOCK_PATH}); evaluación prohibida por segunda vez.")
    if not (BLIND_BRONZE / "sgr" / "p0.json").exists():
        raise SystemExit("Falta data/bronze_blind/sgr/p0.json; ejecute scripts/fetch_blind_window.py primero.")

    cant_geo = Cantones(GEO_FULL)
    cant_tab = pd.read_csv(SILVER_CANTONES, keep_default_na=False)
    sgr_hist = pd.read_csv(SILVER_SGR, keep_default_na=False, na_values=[""], dtype={"canton_id": str})
    sgr_hist["canton_id"] = sgr_hist["canton_id"].fillna("")
    mit_hist = pd.read_csv(SILVER_MIT, dtype={"canton_id": str}, keep_default_na=False)
    mit_hist["canton_id"] = mit_hist["canton_id"].fillna("")
    rain_hist = pd.read_csv(SILVER_RAIN, parse_dates=["semana"])

    # Cargar y geocodificar ventana ciega
    sgr_b = load_sgr(BLIND_BRONZE / "sgr")
    sgr_b = sgr_b[sgr_b["fecha"] >= "2026-08-31"].copy()
    sgr_b = _locate_sgr(sgr_b, cant_geo)

    mit_b = pd.read_csv(BLIND_BRONZE / "mit" / "mit_blind_sanitized.csv", dtype={"objectid": int})
    mit_b = mit_b[mit_b["fecha_evento"] >= "2026-08-31"].copy()
    idx_m = cant_geo.locate(mit_b["lon"].to_numpy(float), mit_b["lat"].to_numpy(float))
    mit_b["canton_id"] = [cant_geo.ids[i] if i >= 0 else "" for i in idx_m]
    mit_b = mit_b[["objectid", "fecha_evento", "restringida", "canton_id"]]

    rain_b = _build_blind_rain(cant_tab["canton_id"].tolist())
    rain_b["semana"] = pd.to_datetime(rain_b["semana"])

    # Corte excluyendo las últimas 3 semanas antes de hoy por retraso de registro
    today_ect = datetime.now(TZ_ECU).date()
    max_obs_date = pd.Timestamp(today_ect) - pd.Timedelta(weeks=3)
    last_blind_week = (max_obs_date - pd.to_timedelta(max_obs_date.dayofweek, unit="D")).normalize()
    # Limitar también a la última semana completa de lluvia disponible
    last_rain_week = rain_b["semana"].max()
    last_week = min(last_blind_week, last_rain_week)

    # Concatenar historia + ventana ciega (sin duplicar objectid ni semanas)
    sgr_all = pd.concat([sgr_hist, sgr_b[sgr_hist.columns]], ignore_index=True).drop_duplicates(["objectid"])
    mit_all = pd.concat([mit_hist, mit_b], ignore_index=True).drop_duplicates(["objectid"])
    rain_all = pd.concat([rain_hist, rain_b], ignore_index=True).drop_duplicates(["canton_id", "semana"], keep="last")

    # Cobertura mensual vs mismo mes 2025
    sgr_all["ym"] = sgr_all["fecha"].str.slice(0, 7)
    mit_all["ym"] = mit_all["fecha_evento"].str.slice(0, 7)
    blind_months = sorted({m for m in sgr_b["fecha"].str.slice(0, 7).unique() if m >= "2026-09"})
    coverage = []
    for ym in blind_months:
        ym_2025 = "2025-" + ym.split("-")[1]
        s_26 = int((sgr_all["ym"] == ym).sum())
        s_25 = int((sgr_all["ym"] == ym_2025).sum())
        m_26 = int((mit_all["ym"] == ym).sum())
        m_25 = int((mit_all["ym"] == ym_2025).sum())
        coverage.append({
            "mes": ym,
            "sgr_2026": s_26,
            "sgr_2025": s_25,
            "sgr_ratio": round(s_26 / max(s_25, 1), 3),
            "sgr_posible_subregistro": bool(s_25 > 0 and (s_26 / s_25) < 0.30),
            "mit_2026": m_26,
            "mit_2025": m_25,
            "mit_ratio": round(m_26 / max(m_25, 1), 3),
            "mit_posible_subregistro": bool(m_25 > 0 and (m_26 / m_25) < 0.30),
        })

    # Reconstruir panel completo causal con código congelado (universo fijo de train)
    from taller1.data.gold import FIRST_WEEK
    wc = weekly_counts(sgr_all, mit_all)
    weeks = pd.date_range(FIRST_WEEK, last_week, freq="7D")
    tr_weeks = [w for w in weeks if partition_of(w) == "train"]
    in_tr = wc[wc["semana"].isin(tr_weeks)].groupby("canton_id")[["n_sgr", "n_mit"]].sum().sum(axis=1)
    universe = sorted(in_tr[in_tr >= 1].index)
    cant = cant_tab.set_index("canton_id").loc[universe]
    grid = pd.MultiIndex.from_product([universe, weeks], names=["canton_id", "semana"]).to_frame(index=False)
    df = grid.merge(wc, on=["canton_id", "semana"], how="left")
    for c in ("n_sgr", "n_vial", "n_restr_sgr", "n_mit", "n_restr_mit"):
        df[c] = df[c].fillna(0)
    df["n_nov"] = df["n_sgr"] - df["n_vial"]
    df[TARGET] = ((df["n_vial"] > 0) | (df["n_mit"] > 0)).astype(float)
    df["n_restr"] = df["n_restr_mit"] + df["n_restr_sgr"]
    df["vial_cnt"] = df["n_vial"]
    df["mit_cnt"] = df["n_mit"]
    df = df.merge(rain_all, on=["canton_id", "semana"], how="left").sort_values(["canton_id", "semana"]).reset_index(drop=True)
    g = df.groupby("canton_id", sort=False)
    for k in LAGS:
        df[f"y_lag{k}"] = g[TARGET].shift(k)
    df["y_sum4"] = g[TARGET].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    df["y_sum12"] = g[TARGET].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
    df["vial_sum4"] = g["vial_cnt"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    df["vial_sum12"] = g["vial_cnt"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
    df["mit_lag1"] = g["mit_cnt"].shift(1)
    df["mit_sum4"] = g["mit_cnt"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    df["mit_sum12"] = g["mit_cnt"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
    df["nov_lag1"] = g["n_nov"].shift(1)
    df["nov_sum4"] = g["n_nov"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    df["nov_sum12"] = g["n_nov"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
    cs = g[TARGET].transform(lambda s: s.shift(1).fillna(0).cumsum())
    n_prev = g.cumcount()
    df["tasa_hist"] = (cs + PRIOR_A * PRIOR_P) / (n_prev + PRIOR_A)
    df["hist_sem"] = np.minimum(n_prev, 12)
    df["rain_lag1"] = g["lluvia_suma"].shift(1)
    df["rainmax_lag1"] = g["lluvia_max_dia"].shift(1)
    df["rain_acc2"] = g["lluvia_suma"].transform(lambda s: s.shift(1).rolling(2, min_periods=1).sum())
    df["rain_acc4"] = g["lluvia_suma"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    thu = df["semana"] + pd.Timedelta(days=3)
    df["mes"] = thu.dt.month
    df["mes_sin"], df["mes_cos"] = np.sin(2 * np.pi * df["mes"] / 12), np.cos(2 * np.pi * df["mes"] / 12)
    iso = thu.dt.isocalendar().week.astype(float)
    df["sem_sin"], df["sem_cos"] = np.sin(2 * np.pi * iso / 52), np.cos(2 * np.pi * iso / 52)
    df["lluviosa"] = df["mes"].isin((1, 2, 3, 4, 5)).astype(float)
    df = df.merge(cant[["canton", "provincia", "region", "lon_c", "lat_c"]].reset_index(), on="canton_id", how="left")
    df = add_causal_features(df, sgr=sgr_all, rain=rain_all, week_start_fn=week_start, target=TARGET, last_week=last_week)

    BLIND_GOLD_DIR.mkdir(parents=True, exist_ok=True)
    blind_df = df[df["semana"] >= pd.Timestamp("2026-08-31")].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    blind_df.to_csv(BLIND_GOLD_DIR / "panel_blind.csv", index=False, date_format="%Y-%m-%d")

    manifest = json.loads((_ROOT / "release" / "manifest.json").read_text(encoding="utf-8"))
    feats = list(manifest["input_columns"])
    model = joblib.load(_ROOT / "release" / "model.joblib")
    p_raw = model.predict_proba(to_float(blind_df, feats))[:, 1]
    p_cal = apply_platt(p_raw, float(manifest["platt_a"]), float(manifest["platt_b"]))

    hist_fit = df[df["semana"] <= pd.Timestamp("2026-04-27")].copy()
    p_per = persistence_score(blind_df)
    p_clim = Climatology().fit(hist_fit).score(blind_df)
    y_bl = blind_df[TARGET].to_numpy().astype(int)

    def _sec(p):
        return {
            **metrics(y_bl, p, "blind_"),
            f"blind_precision_at_{TOP_K}": precision_at_k_weekly(blind_df, p, TOP_K),
            "ap_ic95": boot_ci(blind_df, p),
        }

    blind_df["estacion"] = np.where(blind_df["lluviosa"] == 1.0, "lluviosa", "seca")
    res = {
        "modelo": f"{manifest['registered_model']} v{manifest['model_version']}",
        "corte_semana": str(last_week.date()),
        "fecha_descarga_ect": today_ect.isoformat(),
        "semanas_blind": int(blind_df["semana"].nunique()),
        "filas_blind": int(len(blind_df)),
        "positivos_blind": int(y_bl.sum()),
        "cobertura_mensual": coverage,
        "v1": {
            **_sec(p_cal),
            "ap_por_region": ap_by_region(blind_df, p_cal),
            "por_estacion": _group_metrics(blind_df, p_cal, "estacion"),
            "por_region": _group_metrics(blind_df, p_cal, "region"),
        },
        "persistencia": _sec(p_per),
        "climatologia": _sec(p_clim),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    LOCK_PATH.write_text(
        json.dumps({"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "corte": str(last_week.date())}),
        encoding="utf-8",
    )
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
