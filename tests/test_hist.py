"""Pruebas del pipeline histórico 2010-2023 y externo 2025-2026: sin fuga, sin MIT y sin cruce por 2024."""
import numpy as np
import pandas as pd

from taller1.data.gold import CAT
from taller1.data.gold_hist import (
    EXT_FIRST_WEEK,
    EXT_LAST_WEEK,
    FEATURES_HIST_BLEND,
    FEATURES_HIST_F123,
    FEATURES_HIST_LR_STABLE,
    FEATURES_HIST_MAIN,
    MIT_ONLY_FEATURES,
    TARGET_HIST,
    build_sgr_panel,
    normalize_sgr_2025,
    partition_of_hist,
)


def _synth_hist(extra_sgr=None, extra_rain=None):
    sgr = pd.DataFrame({
        "canton_id": ["A", "A", "A2", "A", "A2"],
        "fecha": ["2010-02-02", "2011-05-10", "2016-03-08", "2020-02-11", "2022-04-12"],
        "evento": ["Deslizamiento", "Incendio Forestal", "Inundación", "Deslizamiento", "Socavamiento"],
        "vial": [True, False, True, True, True],
        "restr_sgr": [False, False, True, False, True],
    })
    if extra_sgr is not None:
        sgr = pd.concat([sgr, pd.DataFrame(extra_sgr)], ignore_index=True)
    weeks = pd.date_range("2009-12-07", "2023-12-25", freq="7D")
    rain = pd.DataFrame(
        [(c, w, 12.0 + i % 5, 4.0) for c in ("A", "A2") for i, w in enumerate(weeks)],
        columns=["canton_id", "semana", "lluvia_suma", "lluvia_max_dia"],
    )
    if extra_rain is not None:
        for (c, w), v in extra_rain.items():
            rain.loc[(rain["canton_id"] == c) & (rain["semana"] == pd.Timestamp(w)), "lluvia_suma"] = v
    cant = pd.DataFrame({
        "canton_id": ["A", "A2"],
        "canton": ["A", "A2"],
        "provincia": ["LOJA", "LOJA"],
        "region": ["sierra", "sierra"],
        "lon_c": [-79.0, -79.2],
        "lat_c": [-4.0, -4.1],
    })
    return build_sgr_panel(
        sgr,
        rain,
        cant,
        first_week=pd.Timestamp("2010-01-04"),
        last_week=pd.Timestamp("2023-12-25"),
        next_week=False,
        partition_fn=partition_of_hist,
    )


def test_sin_features_mit_en_historico():
    for fset in (FEATURES_HIST_MAIN, FEATURES_HIST_F123, FEATURES_HIST_LR_STABLE, FEATURES_HIST_BLEND):
        assert not (set(fset) & MIT_ONLY_FEATURES)
        assert not any(c.startswith("mit_") for c in fset)


def test_sin_fuga_historico_perturbacion_en_val_y_test():
    for T in (pd.Timestamp("2020-03-09"), pd.Timestamp("2022-06-13")):
        base = _synth_hist()
        pert = _synth_hist(
            extra_sgr={
                "canton_id": ["A"],
                "fecha": [str((T + pd.Timedelta(days=1)).date())],
                "evento": ["Deslizamiento"],
                "vial": [True],
                "restr_sgr": [True],
            },
            extra_rain={("A", T): 800.0},
        )
        a = base.set_index(["canton_id", "semana"])
        b = pert.set_index(["canton_id", "semana"])
        upto = a.index.get_level_values("semana") <= T
        pd.testing.assert_frame_equal(a.loc[upto, FEATURES_HIST_BLEND], b.loc[upto, FEATURES_HIST_BLEND])
        nxt = T + pd.Timedelta(weeks=1)
        assert b.loc[("A", nxt), "y_lag1"] == 1.0
        assert b.loc[("A", nxt), "rain_lag1"] == 800.0
        assert b.loc[("A2", nxt), "prov_y_lag1_loo"] > a.loc[("A2", nxt), "prov_y_lag1_loo"]
        assert b.loc[("A2", nxt), "knn5_y_lag1"] > a.loc[("A2", nxt), "knn5_y_lag1"]


def test_externo_no_cruza_hueco_2024():
    cant = pd.DataFrame({
        "canton_id": ["A", "A2"],
        "canton": ["A", "A2"],
        "provincia": ["LOJA", "LOJA"],
        "region": ["sierra", "sierra"],
        "lon_c": [-79.0, -79.2],
        "lat_c": [-4.0, -4.1],
    })
    sgr_25 = normalize_sgr_2025(pd.DataFrame({
        "canton_id": ["A", "A2"],
        "fecha": ["2025-03-11", "2026-01-13"],
        "evento": ["Deslizamiento", "Inundación"],
        "categoriadelavia": ["Primer Orden", None],
        "metroslinealesdeviasafectadas": [50, 0],
        "viaalterna": [None, None],
        "estadoactualdelaviaodelinf": ["Cerrada", "Habilitada"],
    }))
    # Incluir lluvia de 2010-2023 junto a 2024-12..2026-08 para verificar que build_sgr_panel filtra 2024 y anteriores
    weeks_all = pd.date_range("2020-01-06", "2026-08-31", freq="7D")
    rain_all = pd.DataFrame(
        [(c, w, 999.0 if w.year < 2024 else 5.0, 2.0) for c in ("A", "A2") for w in weeks_all],
        columns=["canton_id", "semana", "lluvia_suma", "lluvia_max_dia"],
    )
    rain_only_25 = rain_all[rain_all["semana"] >= pd.Timestamp("2024-12-02")].copy()
    p1 = build_sgr_panel(sgr_25, rain_all, cant, EXT_FIRST_WEEK, EXT_LAST_WEEK, next_week=True)
    p2 = build_sgr_panel(sgr_25, rain_only_25, cant, EXT_FIRST_WEEK, EXT_LAST_WEEK, next_week=True)
    pd.testing.assert_frame_equal(p1[FEATURES_HIST_BLEND], p2[FEATURES_HIST_BLEND])
    fut = p2[p2["particion"] == "futuro"]
    assert len(fut) == 2
    num_cols = [c for c in FEATURES_HIST_BLEND if c not in CAT]
    assert np.isfinite(fut[num_cols].to_numpy(float)).all()
    assert p2.loc[p2["particion"] == "external_test", TARGET_HIST].notna().all()


def test_no_hist_test_leak():
    import re
    from taller1.config import ROOT
    train_dir = ROOT / "src" / "taller1" / "train"
    sel_code = re.sub(r'"""[\s\S]*?"""', "", (train_dir / "hist_select.py").read_text(encoding="utf-8"))
    sel_code = "\n".join(line.split("#")[0] for line in sel_code.splitlines())
    assert 'particion"].isin(["train", "val"])' in sel_code
    assert not re.search(r"['\"](test|external_test)['\"]", sel_code)
    fin_code = (train_dir / "hist_final.py").read_text(encoding="utf-8")
    assert "hist_test.lock" in fin_code and "ext_test.lock" in fin_code and "--force" in fin_code
