"""La selección (common, sweep, optimize, select) nunca menciona la partición de prueba; solo final.py la usa."""
import re

from taller1.config import ROOT

TRAIN = ROOT / "src" / "taller1" / "train"


def _code(f):
    code = re.sub(r'"""[\s\S]*?"""', "", (TRAIN / f).read_text(encoding="utf-8"))
    return "\n".join(line.split("#")[0] for line in code.splitlines())


def test_seleccion_no_toca_test():
    for f in ("common.py", "sweep.py", "optimize.py", "select.py"):
        assert not re.search(r"['\"]test['\"]", _code(f)), f"{f} menciona la partición de test"
    assert 'particion"].isin(["train", "val"])' in _code("common.py")


def test_final_evalua_test_una_sola_vez():
    final = _code("final.py")
    assert "final-test-once" in final and "--force" in final and '"test"' in final
