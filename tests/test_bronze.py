from taller1.config import FORBIDDEN_COLUMNS
from taller1.data.bronze import build_mit_frame, verify_bronze


def test_bronze_versionado_tiene_sha_correcto():
    res = verify_bronze()
    assert len(res) == 56 and all(res.values()), [k for k, v in res.items() if not v]


def test_saneado_mit_no_conserva_columnas_personales_ni_de_fuga():
    raw = {"features": [{"attributes": {
        "OBJECTID": 1, "fecha_en_que_ocurri_el_evento": 1735689600000, "zonal": 7, "provincia": "LOJA",
        "tipo_de_evento": "other", "distancia_afectaci_n_m": 10.0, "nombre_del_tramo_o_sector": "X",
        "circulaci_n": "CERRADA", "nombre_de_la_persona_que_realiz": "Fulano"},
        "geometry": {"x": -79.2, "y": -4.0}}]}
    df = build_mit_frame(raw)
    assert not set(df.columns) & set(FORBIDDEN_COLUMNS)
    assert df.loc[0, "tipo_de_evento"] == "OTRO" and df.loc[0, "restringida"] == 1
    assert df.loc[0, "fecha_evento"] == "2024-12-31"      # 2025-01-01T00:00Z = 2024-12-31 en Guayaquil
