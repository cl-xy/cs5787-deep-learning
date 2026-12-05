"""Notebooks configure and run; every class and function lives in team_pipeline/."""
import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
# The separate GCP smoke notebook has two small local helpers (tested in test_notebook.py).
NOTEBOOKS = sorted(ROOT.glob("DiT_Layer_Looping*_colab.ipynb"))


def code_cells(path):
    notebook = json.loads(path.read_text())
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            source = "\n".join(line for line in "".join(cell["source"]).splitlines()
                               if not line.lstrip().startswith(("%", "!")))
            yield index, source


def test_notebooks_exist():
    assert len(NOTEBOOKS) == 3


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_classes_or_functions_defined_in_notebook(path):
    for index, source in code_cells(path):
        defined = [node.name for node in ast.walk(ast.parse(source))
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        assert not defined, f"{path.name} cell {index} defines {defined}; move it to team_pipeline/"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_name_a_notebook_uses_is_defined_or_imported(path):
    import subprocess
    import sys
    code = "\n\n".join(source for _, source in code_cells(path))
    result = subprocess.run([sys.executable, "-m", "pyflakes"], input=code, text=True, capture_output=True)
    assert "undefined name" not in result.stdout, result.stdout
