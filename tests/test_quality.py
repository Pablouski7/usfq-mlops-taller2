def test_reporte_de_calidad_cubre_lo_que_pide_la_rubrica():
    from taller1.data.quality import quality_report
    rep = quality_report()
    assert {"fuentes", "silver", "gold", "geocodificacion"} <= set(rep)
    for t in rep["silver"].values():
        assert {"filas", "columnas", "dtypes", "faltantes", "duplicados_exactos", "sha256"} <= set(t)
    g = rep["gold"]
    assert {"train", "val", "test"} <= set(g["particiones"]) and len(g["sha256"]) == 64
    assert g["duplicados_canton_semana"] == 0
    assert all({"licencia", "url"} <= set(s) for s in rep["fuentes"].values())
