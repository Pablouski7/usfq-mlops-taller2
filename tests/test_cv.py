import pandas as pd

from taller1.data.gold import build_panel
from taller1.models.cv import panel_cv_splits


def synth(extra_sgr=None, extra_rain=None, extra_mit=None):
    """Panel sintetico: A tiene eventos en train; B no tiene ninguno en train."""
    sgr = pd.DataFrame({
        "canton_id": ["A", "A", "A", "A", "B"],
        "fecha": ["2025-02-04", "2025-02-12", "2025-06-10", "2026-01-13", "2026-02-10"],
        "categoriadelavia": ["Primer Orden", None, "Tercer Orden", "Primer Orden", "Primer Orden"],
        "estadoactualdelaviaodelinf": ["Habilitada", None, "Cerrada", "Habilitada", "Habilitada"]})
    mit = pd.DataFrame({"canton_id": ["A"], "fecha_evento": ["2025-08-05"], "restringida": [0]})
    if extra_sgr is not None:
        sgr = pd.concat([sgr, pd.DataFrame(extra_sgr)], ignore_index=True)
    if extra_mit is not None:
        mit = pd.concat([mit, pd.DataFrame(extra_mit)], ignore_index=True)
    weeks = pd.date_range("2024-12-02", "2026-08-24", freq="7D")
    rain = pd.DataFrame([(c, w, 10.0 + i % 7, 3.0) for c in "AB" for i, w in enumerate(weeks)],
                        columns=["canton_id", "semana", "lluvia_suma", "lluvia_max_dia"])
    if extra_rain is not None:
        for (c, w), v in extra_rain.items():
            rain.loc[(rain["canton_id"] == c) & (rain["semana"] == pd.Timestamp(w)), "lluvia_suma"] = v
    cant = pd.DataFrame({"canton_id": ["A", "B"], "canton": ["A", "B"], "provincia": ["LOJA", "MANABÍ"],
                         "region": ["sierra", "costa"], "lon_c": [-79.0, -80.0], "lat_c": [-4.0, -1.0]})
    return build_panel(sgr, mit, rain, cant)


def test_cv_excluye_canton_que_debuta_despues_del_corte():
    p = synth(extra_sgr={"canton_id": ["B"], "fecha": ["2025-12-02"],
                         "categoriadelavia": [None], "estadoactualdelaviaodelinf": [None]})
    tv = p[p["particion"].isin(["train", "val"])].reset_index(drop=True)
    splits = panel_cv_splits(tv)
    assert set(tv.iloc[splits[0][0]]["canton_id"]) == {"A"}
    assert set(tv.iloc[splits[0][1]]["canton_id"]) == {"A"}
    assert set(tv.iloc[splits[-1][0]]["canton_id"]) == {"A", "B"}
    assert set(tv.iloc[splits[-1][1]]["canton_id"]) == {"A", "B"}
