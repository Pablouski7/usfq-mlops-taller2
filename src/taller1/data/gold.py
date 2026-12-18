"""Panel canton-semana (SGR + MIT) para predecir afectacion vial, SIN fuga.

Encuadre: para predecir la semana t solo se usa informacion observada hasta t-1. Todo feature
temporal se construye con `shift(1)` sobre series semanales por canton; `build_panel` es una funcion
pura (entrada: DataFrames) para poder probar la ausencia de fuga con perturbaciones sinteticas.
Uso: python -m taller1.data.gold  -> data/gold/panel_canton_semana_20261205.csv
"""
import numpy as np
import pandas as pd

from taller1.config import GOLD_PANEL, SILVER_CANTONES, SILVER_MIT, SILVER_RAIN, SILVER_SGR
from taller1.data.features import add_causal_features
from taller1.data.geo import region_of

# --- particion por mes del jueves de la semana ISO (asigna cada semana a un unico mes)
TRAIN_END, VAL_END = pd.Timestamp("2025-12-31"), pd.Timestamp("2026-04-30")
TEST_END = pd.Timestamp("2026-08-31")
FIRST_WEEK = pd.Timestamp("2024-12-30")          # lunes de 2025-W01
PRIOR_P, PRIOR_A = 0.15, 4.0                      # prior fijo (sin datos) de la tasa historica suavizada
LAGS = (1, 2, 3, 4)

NUM_LAG = [f"y_lag{k}" for k in LAGS] + ["y_sum4", "y_sum12", "vial_sum4", "vial_sum12", "mit_lag1", "mit_sum4",
           "mit_sum12", "nov_lag1", "nov_sum4", "nov_sum12", "tasa_hist", "hist_sem"]
NUM_SEASON = ["mes_sin", "mes_cos", "sem_sin", "sem_cos", "lluviosa"]
NUM_RAIN = ["rain_lag1", "rainmax_lag1", "rain_acc2", "rain_acc4"]
NUM_STATIC = ["lon_c", "lat_c"]
CAT = ["region", "provincia"]
NOWCAST_RAIN = ["rain_t", "rainmax_t"]           # SOLO variante nowcast (no es pronostico)
FEATURES_MAIN = NUM_LAG + NUM_SEASON + NUM_RAIN + NUM_STATIC + CAT
FEATURES_NORAIN = NUM_LAG + NUM_SEASON + NUM_STATIC + CAT
FEATURES_NOWCAST = FEATURES_MAIN + NOWCAST_RAIN
F1_COMPACT = [
    "tasa_hist_hier", "prov_rate_hist", "morf_nov_sum4", "inc_sum4",
    "restr_sum4", "y_ewm4", "log_weeks_since_y",
]
F2_COMPACT = [
    "prov_y_lag1_loo", "prov_y_rate4_loo", "prov_rain_lag1_loo",
    "reg_y_rate4", "nat_y_rate4",
    "knn5_y_lag1", "knn5_y_rate4", "knn5_tasa_hier", "knn5_rain_lag1",
]
F3_COMPACT = [
    "rain_lag1_fix", "rainmax_lag1_fix", "rain_acc2_fix", "rain_acc4_fix",
    "rain_anom_ratio", "rain_acc4_ratio", "rain_log1p_lag1", "rain_log1p_acc4",
    "amazonia_f_sin1", "amazonia_f_cos1", "sierra_f_sin1", "sierra_f_cos1",
    "costa_f_sin1", "costa_f_cos1",
]
FEATURES_F123 = FEATURES_MAIN + F1_COMPACT + F2_COMPACT + F3_COMPACT
FEATURES_LR_STABLE = [
    "y_lag1", "y_lag2", "y_ewm4", "y_ewm12", "y_rate4", "y_rate12",
    "vial_ewm4", "mit_lag1", "morf_nov_sum4", "restr_sum4",
    "log_weeks_since_y", "logit_tasa_hier", "tasa_hist_hier", "prov_rate_hist",
    "prov_y_lag1_loo", "prov_y_rate4_loo", "reg_y_rate4", "nat_y_rate4",
    "knn5_y_lag1", "knn5_y_rate4", "knn5_tasa_hier",
    "rain_log1p_lag1", "rain_log1p_acc4", "rain_anom_ratio", "rain_acc4_ratio",
    "lluviosa", "region", "provincia",
]
FEATURES_BLEND = list(dict.fromkeys(FEATURES_F123 + FEATURES_LR_STABLE))
TARGET = "y_afectacion"


def week_start(dates):
    d = pd.to_datetime(dates)
    return (d - pd.to_timedelta(d.dt.dayofweek, unit="D")).dt.normalize()


def partition_of(week):
    thu = pd.Timestamp(week) + pd.Timedelta(days=3)
    if thu <= TRAIN_END:
        return "train"
    if thu <= VAL_END:
        return "val"
    return "test" if thu <= TEST_END else "futuro"


def weekly_counts(sgr, mit):
    """Cuentas semanales por canton. sgr: canton_id, fecha, categoriadelavia, estadoactualdelaviaodelinf."""
    s = sgr[sgr["canton_id"] != ""].copy()
    s["semana"] = week_start(s["fecha"])
    s["vial"] = s["categoriadelavia"].notna().astype(int)
    s["restr_sgr"] = s["estadoactualdelaviaodelinf"].isin(["Cerrada", "Parcialmente habilitada"]).astype(int)
    g = s.groupby(["canton_id", "semana"]).agg(n_sgr=("vial", "size"), n_vial=("vial", "sum"),
                                               n_restr_sgr=("restr_sgr", "sum")).reset_index()
    m = mit[mit["canton_id"] != ""].copy()
    m["semana"] = week_start(m["fecha_evento"])
    gm = m.groupby(["canton_id", "semana"]).agg(n_mit=("restringida", "size"),
                                                n_restr_mit=("restringida", "sum")).reset_index()
    return g.merge(gm, on=["canton_id", "semana"], how="outer").fillna(0)


def build_panel(sgr, mit, rain, cantones, last_week=pd.Timestamp("2026-08-24"), next_week=True,
                min_train_events=1):
    """Devuelve el panel canton x semana con objetivo y features (todas desplazadas >= 1 semana)."""
    wc = weekly_counts(sgr, mit)
    weeks = pd.date_range(FIRST_WEEK, last_week + (pd.Timedelta(weeks=1) if next_week else pd.Timedelta(0)), freq="7D")
    # universo: cantones con >=1 evento SGR/MIT en semanas de train (definido con train, no con val/test)
    tr_weeks = [w for w in weeks if partition_of(w) == "train"]
    in_tr = wc[wc["semana"].isin(tr_weeks)].groupby("canton_id")[["n_sgr", "n_mit"]].sum().sum(axis=1)
    universe = sorted(in_tr[in_tr >= min_train_events].index)
    cant = cantones.set_index("canton_id").loc[universe]
    grid = pd.MultiIndex.from_product([universe, weeks], names=["canton_id", "semana"]).to_frame(index=False)
    df = grid.merge(wc, on=["canton_id", "semana"], how="left")
    obs = df["semana"] <= last_week                        # semanas con objetivo observado
    for c in ("n_sgr", "n_vial", "n_restr_sgr", "n_mit", "n_restr_mit"):
        df[c] = df[c].fillna(0)
        df.loc[~obs, c] = np.nan
    df["n_nov"] = df["n_sgr"] - df["n_vial"]               # eventos SGR sin afectacion vial
    df[TARGET] = ((df["n_vial"] > 0) | (df["n_mit"] > 0)).astype(float).where(obs)
    df["y_restringida"] = ((df["n_restr_mit"] > 0) | (df["n_restr_sgr"] > 0)).astype(float).where(obs)
    df["n_restr"] = df["n_restr_mit"] + df["n_restr_sgr"]
    df["vial_cnt"] = df["n_vial"]
    df["mit_cnt"] = df["n_mit"]
    df = df.merge(rain, on=["canton_id", "semana"], how="left")
    df = df.sort_values(["canton_id", "semana"]).reset_index(drop=True)
    g = df.groupby("canton_id", sort=False)

    def past(col, k):                                       # valor de hace k semanas (k>=1)
        return g[col].shift(k)

    def roll_past(col, w, how="sum"):                       # ventana t-1..t-w (nunca incluye t)
        return g[col].transform(lambda s: getattr(s.shift(1).rolling(w, min_periods=1), how)())

    for k in LAGS:
        df[f"y_lag{k}"] = past(TARGET, k)
    df["y_sum4"], df["y_sum12"] = roll_past(TARGET, 4), roll_past(TARGET, 12)
    df["vial_sum4"], df["vial_sum12"] = roll_past("vial_cnt", 4), roll_past("vial_cnt", 12)
    df["mit_lag1"] = past("mit_cnt", 1)
    df["mit_sum4"], df["mit_sum12"] = roll_past("mit_cnt", 4), roll_past("mit_cnt", 12)
    df["nov_lag1"] = past("n_nov", 1)
    df["nov_sum4"], df["nov_sum12"] = roll_past("n_nov", 4), roll_past("n_nov", 12)
    # tasa historica suavizada con solo el pasado (acumulado hasta t-1, prior fijo)
    cs = g[TARGET].transform(lambda s: s.shift(1).fillna(0).cumsum())
    n_prev = df.groupby("canton_id", sort=False).cumcount()
    df["tasa_hist"] = (cs + PRIOR_A * PRIOR_P) / (n_prev + PRIOR_A)
    df["hist_sem"] = np.minimum(n_prev, 12)
    # lluvia (hasta t-1) y version nowcast (semana t)
    df["rain_lag1"], df["rainmax_lag1"] = past("lluvia_suma", 1), past("lluvia_max_dia", 1)
    df["rain_acc2"], df["rain_acc4"] = roll_past("lluvia_suma", 2), roll_past("lluvia_suma", 4)
    df["rain_t"], df["rainmax_t"] = df["lluvia_suma"], df["lluvia_max_dia"]
    # calendario (por el jueves de la semana ISO: no depende del futuro)
    thu = df["semana"] + pd.Timedelta(days=3)
    df["mes"] = thu.dt.month
    df["mes_sin"], df["mes_cos"] = np.sin(2 * np.pi * df["mes"] / 12), np.cos(2 * np.pi * df["mes"] / 12)
    iso = thu.dt.isocalendar().week.astype(float)
    df["sem_sin"], df["sem_cos"] = np.sin(2 * np.pi * iso / 52), np.cos(2 * np.pi * iso / 52)
    df["lluviosa"] = df["mes"].isin((1, 2, 3, 4, 5)).astype(float)
    df = df.merge(cant[["canton", "provincia", "region", "lon_c", "lat_c"]].reset_index(), on="canton_id", how="left")
    df["particion"] = df["semana"].map(partition_of)
    df = add_causal_features(df, sgr=sgr, rain=rain, week_start_fn=week_start, target=TARGET, last_week=last_week)
    return df.drop(columns=["vial_cnt", "mit_cnt"])


def load_silver():
    sgr = pd.read_csv(SILVER_SGR, keep_default_na=False, na_values=[""], dtype={"canton_id": str})
    sgr["canton_id"] = sgr["canton_id"].fillna("")
    mit = pd.read_csv(SILVER_MIT, dtype={"canton_id": str}, keep_default_na=False)
    mit["canton_id"] = mit["canton_id"].fillna("")
    rain = pd.read_csv(SILVER_RAIN, parse_dates=["semana"])
    cant = pd.read_csv(SILVER_CANTONES, keep_default_na=False)
    return sgr, mit, rain, cant


def build_gold() -> pd.DataFrame:
    return build_panel(*load_silver())


def write_gold(df, path=GOLD_PANEL):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%d")


def load_gold(path=GOLD_PANEL) -> pd.DataFrame:
    # float_precision="round_trip": lectura bit a bit idéntica al panel en memoria (el parser por defecto de pandas
    # puede diferir en el último dígito y alterar los umbrales de HistGradientBoosting).
    return pd.read_csv(path, parse_dates=["semana"], float_precision="round_trip",
                       dtype={"canton_id": str, "canton": str, "provincia": str, "region": str, "particion": str})


def split(df):
    return {p: df[df["particion"] == p] for p in ("train", "val", "test")}


def main():
    from taller1.utils import sha256_file
    df = build_gold()
    write_gold(df)
    print(f"gold: {df.shape[0]} filas x {df.shape[1]} columnas, {df['canton_id'].nunique()} cantones")
    print(df.groupby("particion")["semana"].nunique().to_dict())
    print(f"sha256={sha256_file(GOLD_PANEL)}")


if __name__ == "__main__":
    main()
