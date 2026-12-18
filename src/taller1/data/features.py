"""Helpers puros de ingeniería de features causales (F1+F2+F3) para el panel cantón-semana."""
import numpy as np
import pandas as pd


def haversine_knn(cant_df: pd.DataFrame, k: int = 5) -> tuple[list[str], np.ndarray]:
    """Matriz W [C, C] normalizada por fila con los k vecinos más cercanos (sin incluir el propio cantón)."""
    lat = np.radians(cant_df["lat_c"].to_numpy(float))
    lon = np.radians(cant_df["lon_c"].to_numpy(float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    np.fill_diagonal(dist, np.inf)
    W = np.zeros_like(dist)
    for i in range(len(dist)):
        nn = np.argsort(dist[i])[:k]
        valid = np.isfinite(dist[i, nn])
        if valid.any():
            nn_v = nn[valid]
            w = 1.0 / np.maximum(dist[i, nn_v], 5.0)
            W[i, nn_v] = w / w.sum()
    return cant_df["canton_id"].tolist(), W


def add_causal_features(
    df: pd.DataFrame,
    sgr: pd.DataFrame,
    rain: pd.DataFrame,
    week_start_fn,
    target: str = "y_afectacion",
    last_week: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Enriquece el panel completo (train, val, test y futuro) con features estrictamente causales (<= t-1)."""
    df = df.sort_values(["canton_id", "semana"]).reset_index(drop=True)
    obs = (df["semana"] <= last_week) if last_week is not None else df[target].notna()

    # 1) SGR separado por tipo físico: morfoclimático no vial vs incendios
    s = sgr[sgr["canton_id"] != ""].copy()
    s["semana"] = week_start_fn(s["fecha"])
    s["vial"] = s["vial"].astype(bool) if "vial" in s.columns else s["categoriadelavia"].notna()
    evento = s["evento"].astype(str) if "evento" in s.columns else pd.Series("", index=s.index)
    s["es_incendio"] = evento.str.contains("Incendio", case=False, na=False)
    s["es_morfoclim"] = evento.str.upper().str.contains(
        "DESLIZ|INUND|SOCAV|ALUV|HUNDIM|COLAP|EROSION|EROSIÓ|REPTAC", na=False
    )
    s["morf_nov"] = (s["es_morfoclim"] & ~s["vial"]).astype(int)
    s["inc_cnt"] = s["es_incendio"].astype(int)
    g_sgr = s.groupby(["canton_id", "semana"]).agg(
        n_morf_nov=("morf_nov", "sum"),
        n_inc=("inc_cnt", "sum"),
    ).reset_index()
    df = df.merge(g_sgr, on=["canton_id", "semana"], how="left")
    df["n_morf_nov"] = df["n_morf_nov"].fillna(0.0).where(obs, np.nan)
    df["n_inc"] = df["n_inc"].fillna(0.0).where(obs, np.nan)

    # 2) Lluvia completa incluyendo diciembre 2024 y grilla hasta la semana futuro
    all_weeks = np.sort(np.unique(np.concatenate([rain["semana"].to_numpy(), df["semana"].to_numpy()])))
    rain_cantons = sorted(set(rain["canton_id"].astype(str)) | set(df["canton_id"].astype(str)))
    r_grid = pd.MultiIndex.from_product([rain_cantons, all_weeks], names=["canton_id", "semana"]).to_frame(index=False)
    r = r_grid.merge(rain, on=["canton_id", "semana"], how="left").sort_values(["canton_id", "semana"])
    gr = r.groupby("canton_id", sort=False)
    r["rain_lag1_fix"] = gr["lluvia_suma"].shift(1)
    r["rainmax_lag1_fix"] = gr["lluvia_max_dia"].shift(1)
    r["rain_acc2_fix"] = gr["lluvia_suma"].transform(lambda x: x.shift(1).rolling(2, min_periods=1).sum())
    r["rain_acc4_fix"] = gr["lluvia_suma"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    r["rain_exp_mean"] = gr["lluvia_suma"].transform(lambda x: x.shift(1).expanding(min_periods=1).mean())
    r["rain_anom_ratio"] = r["rain_lag1_fix"] / (r["rain_exp_mean"] + 5.0)
    r["rain_acc4_ratio"] = (r["rain_acc4_fix"] / 4.0) / (r["rain_exp_mean"] + 5.0)
    r["rain_log1p_lag1"] = np.log1p(r["rain_lag1_fix"].clip(lower=0))
    r["rain_log1p_acc4"] = np.log1p(r["rain_acc4_fix"].clip(lower=0))
    rain_cols = [
        "rain_lag1_fix", "rainmax_lag1_fix", "rain_acc2_fix", "rain_acc4_fix",
        "rain_anom_ratio", "rain_acc4_ratio", "rain_log1p_lag1", "rain_log1p_acc4",
    ]
    df = df.merge(r[["canton_id", "semana"] + rain_cols], on=["canton_id", "semana"], how="left")

    # 3) Historia limpia, recencia y tasas normalizadas
    df = df.sort_values(["canton_id", "semana"]).reset_index(drop=True)
    g = df.groupby("canton_id", sort=False)

    def roll_past(col: str, w: int) -> pd.Series:
        return g[col].transform(lambda x: x.shift(1).rolling(w, min_periods=1).sum())

    df["morf_nov_lag1"] = g["n_morf_nov"].shift(1)
    df["morf_nov_sum4"] = roll_past("n_morf_nov", 4)
    df["morf_nov_sum12"] = roll_past("n_morf_nov", 12)
    df["inc_sum4"] = roll_past("n_inc", 4)
    df["restr_sum4"] = roll_past("n_restr", 4)
    df["restr_sum12"] = roll_past("n_restr", 12)

    df["y_ewm4"] = g[target].transform(lambda x: x.shift(1).ewm(span=4, min_periods=1).mean())
    df["y_ewm12"] = g[target].transform(lambda x: x.shift(1).ewm(span=12, min_periods=1).mean())
    df["vial_ewm4"] = g["n_vial"].transform(lambda x: np.log1p(x.shift(1)).ewm(span=4, min_periods=1).mean())
    n_prev = g.cumcount().astype(float)
    df["y_rate4"] = df["y_sum4"] / np.maximum(np.minimum(n_prev, 4.0), 1.0)
    df["y_rate12"] = df["y_sum12"] / np.maximum(np.minimum(n_prev, 12.0), 1.0)

    def weeks_since_pos(s: pd.Series) -> pd.Series:
        vals = s.to_numpy(float)
        out = np.full(len(vals), 52.0)
        last = -999
        for i in range(len(vals)):
            if last >= 0:
                out[i] = min(float(i - last), 52.0)
            if vals[i] == 1.0:
                last = i
        return pd.Series(out, index=s.index)

    df["weeks_since_y"] = g[target].transform(weeks_since_pos)
    df["log_weeks_since_y"] = np.log1p(df["weeks_since_y"])

    # 4) Pooling jerárquico causal por semana (<= t-1) y LOO provincial con conteo fijo de cantones (D-110)
    wk_glob = df.groupby("semana")[target].agg(y_sum="sum", n_cnt="count").sort_index()
    wk_glob["glob_cs_y"] = wk_glob["y_sum"].shift(1).fillna(0).cumsum()
    wk_glob["glob_cs_n"] = wk_glob["n_cnt"].shift(1).fillna(0).cumsum()
    wk_glob["glob_rate_hist"] = (wk_glob["glob_cs_y"] + 1.0) / (wk_glob["glob_cs_n"] + 12.0)
    glob_rate_raw = wk_glob["y_sum"] / wk_glob["n_cnt"].replace(0, np.nan)
    wk_glob["nat_y_lag1"] = glob_rate_raw.shift(1)
    wk_glob["nat_y_rate4"] = glob_rate_raw.shift(1).rolling(4, min_periods=1).mean()
    df = df.merge(wk_glob[["glob_rate_hist", "nat_y_lag1", "nat_y_rate4"]].reset_index(), on="semana", how="left")

    wk_reg = (
        df.groupby(["region", "semana"])[target]
        .agg(y_sum="sum", n_cnt="count")
        .reset_index()
        .sort_values(["region", "semana"])
    )
    gr_r = wk_reg.groupby("region", sort=False)
    wk_reg["reg_cs_y"] = gr_r["y_sum"].transform(lambda x: x.shift(1).fillna(0).cumsum())
    wk_reg["reg_cs_n"] = gr_r["n_cnt"].transform(lambda x: x.shift(1).fillna(0).cumsum())
    wk_reg["reg_rate_raw"] = wk_reg["y_sum"] / wk_reg["n_cnt"].replace(0, np.nan)
    wk_reg["reg_y_lag1"] = gr_r["reg_rate_raw"].shift(1)
    wk_reg["reg_y_rate4"] = gr_r["reg_rate_raw"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    df = df.merge(
        wk_reg[["region", "semana", "reg_cs_y", "reg_cs_n", "reg_y_lag1", "reg_y_rate4"]],
        on=["region", "semana"],
        how="left",
    )
    df["reg_rate_hist"] = (df["reg_cs_y"] + 20.0 * df["glob_rate_hist"]) / (df["reg_cs_n"] + 20.0)

    wk_prov = (
        df.groupby(["provincia", "semana"])
        .agg(
            p_y_sum=(target, "sum"),
            p_obs_cnt=(target, "count"),
            p_n_cnt=("canton_id", "size"),
            p_rain=("lluvia_suma", "sum"),
        )
        .reset_index()
        .sort_values(["provincia", "semana"])
    )
    gr_p = wk_prov.groupby("provincia", sort=False)
    wk_prov["prov_cs_y"] = gr_p["p_y_sum"].transform(lambda x: x.shift(1).fillna(0).cumsum())
    wk_prov["prov_cs_n"] = gr_p["p_obs_cnt"].transform(lambda x: x.shift(1).fillna(0).cumsum())
    wk_prov["p_y_sum_lag1"] = gr_p["p_y_sum"].shift(1)
    wk_prov["p_y_sum4"] = gr_p["p_y_sum"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    wk_prov["p_n_cnt4"] = gr_p["p_obs_cnt"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())
    wk_prov["p_rain_lag1"] = gr_p["p_rain"].shift(1)
    df = df.merge(
        wk_prov[[
            "provincia", "semana", "p_n_cnt", "prov_cs_y", "prov_cs_n",
            "p_y_sum_lag1", "p_y_sum4", "p_n_cnt4", "p_rain_lag1",
        ]],
        on=["provincia", "semana"],
        how="left",
    )
    cs_c_y = g[target].transform(lambda x: x.shift(1).fillna(0).cumsum())
    df["prov_y_lag1_loo"] = np.where(
        df["p_n_cnt"] > 1,
        (df["p_y_sum_lag1"] - df["y_lag1"].fillna(0)) / np.maximum(df["p_n_cnt"] - 1, 1),
        df["reg_y_lag1"],
    )
    df["prov_y_rate4_loo"] = np.where(
        df["p_n_cnt4"] > np.maximum(np.minimum(n_prev, 4.0), 1.0),
        (df["p_y_sum4"] - df["y_sum4"].fillna(0)) / np.maximum(df["p_n_cnt4"] - np.minimum(n_prev, 4.0), 1.0),
        df["reg_y_rate4"],
    )
    df["prov_rain_lag1_loo"] = np.where(
        df["p_n_cnt"] > 1,
        (df["p_rain_lag1"] - df["rain_lag1"].fillna(0)) / np.maximum(df["p_n_cnt"] - 1, 1),
        df["rain_lag1_fix"],
    )
    prov_loo_y = np.maximum(df["prov_cs_y"] - cs_c_y, 0.0)
    prov_loo_n = np.maximum(df["prov_cs_n"] - n_prev, 0.0)
    df["prov_rate_hist"] = (prov_loo_y + 15.0 * df["reg_rate_hist"]) / (prov_loo_n + 15.0)
    df["tasa_hist_hier"] = (cs_c_y + 6.0 * df["prov_rate_hist"]) / (n_prev + 6.0)
    clipped_th = np.clip(df["tasa_hist_hier"], 1e-4, 1 - 1e-4)
    df["logit_tasa_hier"] = np.log(clipped_th / (1.0 - clipped_th))

    # 5) Vecindad geográfica k-NN (5 cantones más cercanos, leave-one-out, <= t-1)
    cant_u = df[["canton_id", "lon_c", "lat_c"]].drop_duplicates().sort_values("canton_id").reset_index(drop=True)
    cids, W = haversine_knn(cant_u, k=5)
    piv_y1 = df.pivot(index="semana", columns="canton_id", values="y_lag1")[cids].fillna(0.0)
    piv_y4 = df.pivot(index="semana", columns="canton_id", values="y_rate4")[cids].fillna(0.0)
    piv_th = df.pivot(index="semana", columns="canton_id", values="tasa_hist_hier")[cids].fillna(0.0)
    piv_rn = df.pivot(index="semana", columns="canton_id", values="rain_lag1_fix")[cids].fillna(0.0)

    def mat_to_col(piv: pd.DataFrame, name: str) -> pd.DataFrame:
        arr = piv.to_numpy(float) @ W.T
        return (
            pd.DataFrame(arr, index=piv.index, columns=pd.Index(cids, name="canton_id"))
            .stack()
            .rename(name)
            .reset_index()
        )

    for piv, nm in [
        (piv_y1, "knn5_y_lag1"),
        (piv_y4, "knn5_y_rate4"),
        (piv_th, "knn5_tasa_hier"),
        (piv_rn, "knn5_rain_lag1"),
    ]:
        df = df.merge(mat_to_col(piv, nm), on=["semana", "canton_id"], how="left")

    # 6) Estacionalidad 1.er armónico de Fourier e interacciones por región
    thu = df["semana"] + pd.Timedelta(days=3)
    doy = thu.dt.dayofyear.astype(float)
    t_yr = 2.0 * np.pi * (doy - 1.0) / 366.0
    df["f_sin1"], df["f_cos1"] = np.sin(t_yr), np.cos(t_yr)
    for reg in ("amazonia", "sierra", "costa"):
        ind = (df["region"] == reg).astype(float)
        df[f"{reg}_f_sin1"] = ind * df["f_sin1"]
        df[f"{reg}_f_cos1"] = ind * df["f_cos1"]

    drop_aux = [
        "n_morf_nov", "n_inc", "glob_rate_hist", "reg_cs_y", "reg_cs_n", "reg_rate_hist",
        "p_n_cnt", "prov_cs_y", "prov_cs_n", "p_y_sum_lag1", "p_y_sum4", "p_n_cnt4", "p_rain_lag1",
    ]
    df = df.drop(columns=[c for c in drop_aux if c in df.columns])
    return df.sort_values(["canton_id", "semana"]).reset_index(drop=True)
