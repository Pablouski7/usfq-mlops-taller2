"""Paneles históricos (2010-2023) y externos (2025-2026 SGR-only) sin fuga ni cruce por 2024.

Todas las features usan exclusivamente información hasta t-1 (`shift(1)`) dentro de su propia fuente:
el panel 2010-2023 y el panel externo 2025-2026 se construyen por separado sin cruzar el hueco de 2024.
Se excluyen todas las features dependientes del MIT (`mit_lag1`, `mit_sum4`, `mit_sum12`); `restr_sum4`
se calcula únicamente con cierres/restricciones reportados por la SGR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from taller1.config import (
    GOLD_PANEL_EXT,
    GOLD_PANEL_HIST,
    SILVER_CANTONES_HIST,
    SILVER_RAIN,
    SILVER_RAIN_HIST,
    SILVER_SGR,
    SILVER_SGR_HIST,
)
from taller1.data.features import add_causal_features
from taller1.data.gold import (
    CAT,
    F1_COMPACT,
    F2_COMPACT,
    F3_COMPACT,
    LAGS,
    NUM_RAIN,
    NUM_SEASON,
    NUM_STATIC,
    PRIOR_A,
    PRIOR_P,
    week_start,
)

TARGET_HIST = "y_vial_sgr"

HIST_FIRST_WEEK = pd.Timestamp("2010-01-04")
HIST_LAST_WEEK = pd.Timestamp("2023-12-25")
HIST_TRAIN_END = pd.Timestamp("2019-12-31")
HIST_VAL_END = pd.Timestamp("2021-12-31")
HIST_TEST_END = pd.Timestamp("2023-12-31")

EXT_FIRST_WEEK = pd.Timestamp("2024-12-30")
EXT_LAST_WEEK = pd.Timestamp("2026-08-24")

MIT_ONLY_FEATURES = {"mit_lag1", "mit_sum4", "mit_sum12"}
NUM_LAG_HIST = [f"y_lag{k}" for k in LAGS] + [
    "y_sum4", "y_sum12", "vial_sum4", "vial_sum12",
    "nov_lag1", "nov_sum4", "nov_sum12", "tasa_hist", "hist_sem",
]
FEATURES_HIST_MAIN = NUM_LAG_HIST + NUM_SEASON + NUM_RAIN + NUM_STATIC + CAT
FEATURES_HIST_F123 = FEATURES_HIST_MAIN + F1_COMPACT + F2_COMPACT + F3_COMPACT
FEATURES_HIST_LR_STABLE = [
    "y_lag1", "y_lag2", "y_ewm4", "y_ewm12", "y_rate4", "y_rate12",
    "vial_ewm4", "morf_nov_sum4", "restr_sum4",
    "log_weeks_since_y", "logit_tasa_hier", "tasa_hist_hier", "prov_rate_hist",
    "prov_y_lag1_loo", "prov_y_rate4_loo", "reg_y_rate4", "nat_y_rate4",
    "knn5_y_lag1", "knn5_y_rate4", "knn5_tasa_hier",
    "rain_log1p_lag1", "rain_log1p_acc4", "rain_anom_ratio", "rain_acc4_ratio",
    "lluviosa", "region", "provincia",
]
FEATURES_HIST_BLEND = list(dict.fromkeys(FEATURES_HIST_F123 + FEATURES_HIST_LR_STABLE))


def partition_of_hist(week: pd.Timestamp) -> str:
    thu = pd.Timestamp(week) + pd.Timedelta(days=3)
    if thu <= HIST_TRAIN_END:
        return "train"
    if thu <= HIST_VAL_END:
        return "val"
    return "test" if thu <= HIST_TEST_END else "futuro"


def normalize_sgr_hist(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza SGR histórico (2010-2023) al esquema común SGR-only."""
    out = pd.DataFrame({
        "canton_id": df["canton_id"].fillna("").astype(str),
        "fecha": df["fecha"].astype(str),
        "evento": df["evento"].fillna("").astype(str),
        "vial": df["y_vial_sgr"].astype(bool),
        "restr_sgr": df["cierre_vial"].astype(bool),
    })
    return out


def normalize_sgr_2025(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza SGR actual (2025-2026) a la etiqueta equivalente SGR-only (sin MIT)."""
    cat_vial = df["categoriadelavia"].notna()
    m_pos = pd.to_numeric(df["metroslinealesdeviasafectadas"], errors="coerce").fillna(0) > 0
    via_alt = df["viaalterna"].notna()
    vial = cat_vial | m_pos | via_alt
    est = df["estadoactualdelaviaodelinf"].fillna("").astype(str).str.strip().str.lower()
    restr = vial & est.isin(["cerrada", "parcialmente habilitada"])
    return pd.DataFrame({
        "canton_id": df["canton_id"].fillna("").astype(str),
        "fecha": df["fecha"].astype(str),
        "evento": df["evento"].fillna("").astype(str),
        "vial": vial,
        "restr_sgr": restr,
    })


def build_sgr_panel(
    sgr_norm: pd.DataFrame,
    rain: pd.DataFrame,
    cantones: pd.DataFrame,
    first_week: pd.Timestamp,
    last_week: pd.Timestamp,
    next_week: bool = False,
    partition_fn=None,
) -> pd.DataFrame:
    """Construye panel cantón × semana SGR-only completamente causal (sin MIT ni cruce externo)."""
    s = sgr_norm[sgr_norm["canton_id"] != ""].copy()
    s["semana"] = week_start(s["fecha"])
    s["vial_int"] = s["vial"].astype(int)
    s["restr_int"] = s["restr_sgr"].astype(int)
    wc = s.groupby(["canton_id", "semana"]).agg(
        n_sgr=("vial_int", "size"),
        n_vial=("vial_int", "sum"),
        n_restr_sgr=("restr_int", "sum"),
    ).reset_index()

    weeks = pd.date_range(first_week, last_week + (pd.Timedelta(weeks=1) if next_week else pd.Timedelta(0)), freq="7D")
    universe = sorted(cantones["canton_id"].astype(str).unique())
    cant = cantones.set_index("canton_id").loc[universe]
    grid = pd.MultiIndex.from_product([universe, weeks], names=["canton_id", "semana"]).to_frame(index=False)
    df = grid.merge(wc, on=["canton_id", "semana"], how="left")

    obs = df["semana"] <= last_week
    for c in ("n_sgr", "n_vial", "n_restr_sgr"):
        df[c] = df[c].fillna(0.0)
        df.loc[~obs, c] = np.nan

    df["n_nov"] = df["n_sgr"] - df["n_vial"]
    df[TARGET_HIST] = (df["n_vial"] > 0).astype(float).where(obs)
    df["n_restr"] = df["n_restr_sgr"]
    df["vial_cnt"] = df["n_vial"]

    # Filtrar lluvia estrictamente al rango relevante del panel (evita cruzar 2024 o fugas futuras)
    rain_min = first_week - pd.Timedelta(weeks=4)
    rain_max = weeks.max()
    rain_win = rain[(rain["semana"] >= rain_min) & (rain["semana"] <= rain_max)].copy()
    df = df.merge(rain_win, on=["canton_id", "semana"], how="left")
    df = df.sort_values(["canton_id", "semana"]).reset_index(drop=True)
    g = df.groupby("canton_id", sort=False)

    for k in LAGS:
        df[f"y_lag{k}"] = g[TARGET_HIST].shift(k)
    df["y_sum4"] = g[TARGET_HIST].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    df["y_sum12"] = g[TARGET_HIST].transform(lambda x: x.shift(1).rolling(12, min_periods=1).sum())
    df["vial_sum4"] = g["vial_cnt"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    df["vial_sum12"] = g["vial_cnt"].transform(lambda x: x.shift(1).rolling(12, min_periods=1).sum())
    df["nov_lag1"] = g["n_nov"].shift(1)
    df["nov_sum4"] = g["n_nov"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    df["nov_sum12"] = g["n_nov"].transform(lambda x: x.shift(1).rolling(12, min_periods=1).sum())

    cs = g[TARGET_HIST].transform(lambda x: x.shift(1).fillna(0).cumsum())
    n_prev = g.cumcount()
    df["tasa_hist"] = (cs + PRIOR_A * PRIOR_P) / (n_prev + PRIOR_A)
    df["hist_sem"] = np.minimum(n_prev, 12)

    df["rain_lag1"] = g["lluvia_suma"].shift(1)
    df["rainmax_lag1"] = g["lluvia_max_dia"].shift(1)
    df["rain_acc2"] = g["lluvia_suma"].transform(lambda x: x.shift(1).rolling(2, min_periods=1).sum())
    df["rain_acc4"] = g["lluvia_suma"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())

    thu = df["semana"] + pd.Timedelta(days=3)
    df["mes"] = thu.dt.month
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)
    iso = thu.dt.isocalendar().week.astype(float)
    df["sem_sin"] = np.sin(2 * np.pi * iso / 52)
    df["sem_cos"] = np.cos(2 * np.pi * iso / 52)
    df["lluviosa"] = df["mes"].isin((1, 2, 3, 4, 5)).astype(float)

    df = df.merge(cant[["canton", "provincia", "region", "lon_c", "lat_c"]].reset_index(), on="canton_id", how="left")
    if partition_fn is not None:
        df["particion"] = df["semana"].map(partition_fn)
    else:
        df["particion"] = np.where(obs, "external_test", "futuro")

    df = add_causal_features(
        df,
        sgr=s,
        rain=rain_win,
        week_start_fn=week_start,
        target=TARGET_HIST,
        last_week=last_week,
    )
    return df.drop(columns=["vial_cnt"])


def build_gold_hist() -> pd.DataFrame:
    sgr = normalize_sgr_hist(pd.read_csv(SILVER_SGR_HIST, keep_default_na=False, na_values=[""], dtype={"canton_id": str}))
    rain = pd.read_csv(SILVER_RAIN_HIST, parse_dates=["semana"], dtype={"canton_id": str})
    cant = pd.read_csv(SILVER_CANTONES_HIST, keep_default_na=False, dtype={"canton_id": str})
    return build_sgr_panel(
        sgr,
        rain,
        cant,
        first_week=HIST_FIRST_WEEK,
        last_week=HIST_LAST_WEEK,
        next_week=False,
        partition_fn=partition_of_hist,
    )


def build_gold_ext() -> pd.DataFrame:
    sgr = normalize_sgr_2025(pd.read_csv(SILVER_SGR, keep_default_na=False, na_values=[""], dtype={"canton_id": str}))
    rain = pd.read_csv(SILVER_RAIN, parse_dates=["semana"], dtype={"canton_id": str})
    cant = pd.read_csv(SILVER_CANTONES_HIST, keep_default_na=False, dtype={"canton_id": str})
    return build_sgr_panel(
        sgr,
        rain,
        cant,
        first_week=EXT_FIRST_WEEK,
        last_week=EXT_LAST_WEEK,
        next_week=True,
        partition_fn=None,
    )


def load_gold_hist(path=GOLD_PANEL_HIST) -> pd.DataFrame:
    return pd.read_csv(
        path,
        parse_dates=["semana"],
        float_precision="round_trip",
        dtype={"canton_id": str, "canton": str, "provincia": str, "region": str, "particion": str},
    )


def load_gold_ext(path=GOLD_PANEL_EXT) -> pd.DataFrame:
    return load_gold_hist(path)


def main():
    from taller1.utils import sha256_file

    GOLD_PANEL_HIST.parent.mkdir(parents=True, exist_ok=True)
    hist = build_gold_hist()
    hist.to_csv(GOLD_PANEL_HIST, index=False, date_format="%Y-%m-%d")
    print(f"gold_hist: {hist.shape[0]} filas x {hist.shape[1]} cols, {hist['canton_id'].nunique()} cantones")
    print("particiones hist:", hist.groupby("particion")["semana"].nunique().to_dict())
    print(f"sha256_hist={sha256_file(GOLD_PANEL_HIST)}")

    ext = build_gold_ext()
    ext.to_csv(GOLD_PANEL_EXT, index=False, date_format="%Y-%m-%d")
    print(f"gold_ext: {ext.shape[0]} filas x {ext.shape[1]} cols, {ext['canton_id'].nunique()} cantones")
    print("particiones ext:", ext.groupby("particion")["semana"].nunique().to_dict())
    print(f"sha256_ext={sha256_file(GOLD_PANEL_EXT)}")


if __name__ == "__main__":
    main()
