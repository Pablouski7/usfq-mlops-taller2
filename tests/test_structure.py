from taller1 import config


def test_paquete_y_raiz():
    assert (config.ROOT / "pyproject.toml").exists()
    assert (config.ROOT / "src" / "taller1" / "config.py").exists()
    assert config.EXPERIMENT == "taller1-entrega-panel"
    assert config.FAMILIES == ("rf", "hgb", "logreg", "blend")
    assert config.CALIB_FRAC == 0.25
