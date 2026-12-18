import importlib.util

from taller1.config import ROOT

spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "scripts" / "build_notebooks.py")
bn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bn)

SRC = """# %% [markdown]
# # Título
#
# texto

# %%
x = 1
print(x)
"""


def test_parse_y_ipynb_validos():
    cells = bn.parse(SRC)
    assert cells == [("markdown", "# Título\n\ntexto"), ("code", "x = 1\nprint(x)")]
    nb = bn.to_ipynb(cells)
    assert nb["nbformat"] == 4 and nb["cells"][1]["outputs"] == [] and nb["cells"][1]["execution_count"] is None
    assert nb["cells"][0]["source"] == ["# Título\n", "\n", "texto"]
