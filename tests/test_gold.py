"""Pruebas del panel canton-semana: sin fuga, particion sin solape y test fuera de la seleccion."""
import numpy as np
import pandas as pd

from taller1.data.gold import (
    CAT,
    FEATURES_BLEND,
    FEATURES_MAIN,
    FEATURES_NOWCAST,
    TARGET,
    VAL_END,
    build_panel,
    load_gold,
    partition_of,
)


def synth(extra_sgr=None, extra_rain=None, extra_mit=None):
    """Panel sintetico: A y A2 tienen eventos en train (misma provincia/vecindad); B solo en val."""
    sgr = pd.DataFrame({
        "canton_id": ["A", "A", "A2", "A", "A", "B"],
        "fecha": ["2025-02-04", "2025-02-12", "2025-03-11", "2025-06-10", "2026-01-13", "2026-02-10"],
        "categoriadelavia": ["Primer Orden", None, "Segundo Orden", "Tercer Orden", "Primer Orden", "Primer Orden"],
        "estadoactualdelaviaodelinf": ["Habilitada", None, "Habilitada", "Cerrada", "Habilitada", "Habilitada"],
        "evento": ["Deslizamiento", "Incendio Forestal", "Inundación", "Deslizamiento", "Deslizamiento", "Deslizamiento"],
    })
    mit = pd.DataFrame({"canton_id": ["A", "A2"], "fecha_evento": ["2025-08-05", "2026-05-12"], "restringida": [0, 1]})
    if extra_sgr is not None:
        sgr = pd.concat([sgr, pd.DataFrame(extra_sgr)], ignore_index=True)
    if extra_mit is not None:
        mit = pd.concat([mit, pd.DataFrame(extra_mit)], ignore_index=True)
    weeks = pd.date_range("2024-12-02", "2026-08-24", freq="7D")
    rain = pd.DataFrame(
        [(c, w, 10.0 + i % 7, 3.0) for c in ("A", "A2", "B") for i, w in enumerate(weeks)],
        columns=["canton_id", "semana", "lluvia_suma", "lluvia_max_dia"],
    )
    if extra_rain is not None:
        for (c, w), v in extra_rain.items():
            rain.loc[(rain["canton_id"] == c) & (rain["semana"] == pd.Timestamp(w)), "lluvia_suma"] = v
    cant = pd.DataFrame({
        "canton_id": ["A", "A2", "B"],
        "canton": ["A", "A2", "B"],
        "provincia": ["LOJA", "LOJA", "MANABÍ"],
        "region": ["sierra", "sierra", "costa"],
        "lon_c": [-79.0, -79.2, -80.0],
        "lat_c": [-4.0, -4.1, -1.0],
    })
    return build_panel(sgr, mit, rain, cant)


def test_sin_fuga_features_no_cambian_al_perturbar_la_semana_t():
    """Anadir eventos y lluvia EN la semana T no puede cambiar ningun feature (FEATURES_BLEND) de T ni anteriores."""
    T = pd.Timestamp("2026-02-16")
    base = synth()
    pert = synth(
        extra_sgr={
            "canton_id": ["A"],
            "fecha": ["2026-02-18"],
            "categoriadelavia": ["Segundo Orden"],
            "estadoactualdelaviaodelinf": ["Habilitada"],
            "evento": ["Deslizamiento"],
        },
        extra_mit={"canton_id": ["A"], "fecha_evento": ["2026-02-17"], "restringida": [1]},
        extra_rain={("A", T): 500.0},
    )
    a, b = base.set_index(["canton_id", "semana"]), pert.set_index(["canton_id", "semana"])
    upto = a.index.get_level_values("semana") <= T
    pd.testing.assert_frame_equal(a.loc[upto, FEATURES_BLEND], b.loc[upto, FEATURES_BLEND])
    # el objetivo de T SI cambia (el evento esta en T) y los features de T+1 SI cambian (usan T)
    assert b.loc[("A", T), TARGET] == 1.0
    nxt = T + pd.Timedelta(weeks=1)
    assert b.loc[("A", nxt), "y_lag1"] == 1.0 and b.loc[("A", nxt), "rain_lag1"] == 500.0
    assert b.loc[("A", nxt), "rain_lag1_fix"] == 500.0
    # vecindad provincial y k-NN de A2 en T+1 reflejan la perturbacion en A de T, pero nunca en T
    assert b.loc[("A2", nxt), "prov_y_lag1_loo"] > a.loc[("A2", nxt), "prov_y_lag1_loo"]
    assert b.loc[("A2", nxt), "knn5_y_lag1"] > a.loc[("A2", nxt), "knn5_y_lag1"]
    # el nowcast SI usa la lluvia de t (por eso es una variante aparte y nunca el modelo principal)
    assert b.loc[("A", T), "rain_t"] == 500.0 and "rain_t" not in FEATURES_MAIN
    assert set(FEATURES_NOWCAST) - set(FEATURES_MAIN) == {"rain_t", "rainmax_t"}


def test_sin_fuga_en_semana_test_y_futuro_finito():
    """Perturbar una semana en test no cambia FEATURES_BLEND <= T_test, y futuro es 100% finito."""
    T_test = pd.Timestamp("2026-06-15")
    base = synth()
    pert = synth(
        extra_sgr={
            "canton_id": ["A"],
            "fecha": ["2026-06-17"],
            "categoriadelavia": [None],
            "estadoactualdelaviaodelinf": [None],
            "evento": ["Deslizamiento"],
        },
        extra_mit={"canton_id": ["A2"], "fecha_evento": ["2026-06-16"], "restringida": [1]},
        extra_rain={("A", T_test): 750.0},
    )
    a, b = base.set_index(["canton_id", "semana"]), pert.set_index(["canton_id", "semana"])
    upto = a.index.get_level_values("semana") <= T_test
    pd.testing.assert_frame_equal(a.loc[upto, FEATURES_BLEND], b.loc[upto, FEATURES_BLEND])

    fut = base[base["particion"] == "futuro"]
    assert len(fut) == 2
    assert not fut[FEATURES_BLEND].isna().any().any()
    num_cols = [c for c in FEATURES_BLEND if c not in CAT]
    assert np.isfinite(fut[num_cols].to_numpy(float)).all()


def test_features_en_t_solo_dependen_de_t_menos_1_con_desplazamiento():
    """y_lag1(t) == y(t-1); y_sum4(t) == suma de y(t-4..t-1); tasa_hist no incluye y(t)."""
    p = synth().sort_values(["canton_id", "semana"])
    a = p[p["canton_id"] == "A"].reset_index(drop=True)
    y = a[TARGET]
    pd.testing.assert_series_equal(a["y_lag1"].iloc[1:].reset_index(drop=True), y.shift(1).iloc[1:].reset_index(drop=True),
                                   check_names=False)
    assert np.allclose(a["y_sum4"].iloc[5:-1], y.shift(1).rolling(4).sum().iloc[5:-1])
    cs = y.shift(1).fillna(0).cumsum()
    n = np.arange(len(a))
    assert np.allclose(a["tasa_hist"], (cs + 4 * 0.15) / (n + 4))


def test_universo_se_define_solo_con_train():
    """B tiene un evento en val pero ninguno en train: no entra al universo (no mira val/test)."""
    p = synth()
    assert set(p["canton_id"]) == {"A", "A2"}


def test_particion_sin_solape_y_ordenada():
    p = synth()
    sets = {k: set(p.loc[p["particion"] == k, "semana"]) for k in ("train", "val", "test", "futuro")}
    ks = list(sets)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert sets[ks[i]].isdisjoint(sets[ks[j]])
    assert max(sets["train"]) < min(sets["val"]) and max(sets["val"]) < min(sets["test"]) < min(sets["futuro"])
    assert len(sets["futuro"]) == 1
    assert partition_of(pd.Timestamp("2024-12-30")) == "train"       # jueves 2025-01-02
    assert partition_of(pd.Timestamp("2025-12-29")) == "val"         # jueves 2026-01-01
    assert partition_of(pd.Timestamp("2026-04-27")) == "val"
    assert partition_of(pd.Timestamp("2026-05-04")) == "test"
    # la semana siguiente no tiene objetivo
    assert p.loc[p["particion"] == "futuro", TARGET].isna().all()


def real_panel():
    return load_gold()


def test_panel_real_trainval_sin_test_y_objetivo_binario():
    p = real_panel()
    tv = p[p["particion"].isin(["train", "val"])]
    assert (tv["semana"] + pd.Timedelta(days=3) <= VAL_END).all()
    assert set(p[TARGET].dropna().unique()) <= {0.0, 1.0}
    assert p.groupby("particion")["semana"].nunique().to_dict() == {"futuro": 1, "test": 17, "train": 52, "val": 18}
    assert p.duplicated(["canton_id", "semana"]).sum() == 0


def test_panel_real_clase_positiva_en_cada_particion():
    p = real_panel()
    for k in ("train", "val", "test"):
        d = p[p["particion"] == k]
        assert 0 < d[TARGET].mean() < 0.5
    fut = p[p["particion"] == "futuro"]
    assert len(fut) == 220
    assert not fut[FEATURES_BLEND].isna().any().any()
    num_cols = [c for c in FEATURES_BLEND if c not in CAT]
    assert np.isfinite(fut[num_cols].to_numpy(float)).all()
