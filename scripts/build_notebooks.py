#!/usr/bin/env python3
"""Convierte src/notebooks/NN_*.py (formato percent: '# %%' código, '# %% [markdown]' texto) en .ipynb sin salidas.
Uso: python scripts/build_notebooks.py [archivo.py ...]   (sin argumentos: todos los NN_*.py)
"""
import json
import re
import sys
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "src" / "notebooks"
MARK = re.compile(r"^# %%(?P<md> \[markdown\])?.*$")


def parse(text):
    cells, kind, buf = [], None, []

    def flush():
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln[1:] if ln.startswith("#") else ln for ln in lines]
        if kind and lines:
            cells.append((kind, "\n".join(lines)))

    for line in text.splitlines():
        m = MARK.match(line)
        if m:
            flush()
            kind, buf = ("markdown" if m.group("md") else "code"), []
        elif kind is not None:
            buf.append(line)
    flush()
    return cells


def to_ipynb(cells):
    def src(t):
        ls = t.split("\n")
        return [ln + "\n" for ln in ls[:-1]] + [ls[-1]]

    out = []
    for i, (k, t) in enumerate(cells):
        c = {"cell_type": k, "id": f"c{i:03d}", "metadata": {}, "source": src(t)}
        if k == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main(argv):
    files = [Path(a) for a in argv] or sorted(NB_DIR.glob("[0-9][0-9]_*.py"))
    for f in files:
        out = f.with_suffix(".ipynb")
        nb = to_ipynb(parse(f.read_text(encoding="utf-8")))
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{f.name} -> {out.name} ({len(nb['cells'])} celdas)")


if __name__ == "__main__":
    main(sys.argv[1:])
