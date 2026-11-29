"""The window-ablation notebook only configures, calls team_pipeline and displays."""
import ast
import json
from pathlib import Path

NOTEBOOK = Path(__file__).parents[1] / 'DiT_Window_Ablation.ipynb'


def code_cells():
    cells = json.loads(NOTEBOOK.read_text())['cells']
    return [''.join(c['source']) for c in cells if c['cell_type'] == 'code']


def test_notebook_has_no_definitions_and_compiles():
    for source in code_cells():
        tree = ast.parse(source)
        assert not [n for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))]


def test_notebook_imports_pipeline_only_and_calls_study():
    allowed = {'pathlib', 'sys', 'datetime', 'types', 'IPython.display', 'team_pipeline.data',
               'team_pipeline.runtime', 'team_pipeline.runs', 'team_pipeline.ablation',
               'team_pipeline.window_ablation'}
    imported = set()
    for source in code_cells():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
    assert imported <= allowed and 'team_pipeline.window_ablation' in imported
    assert 'run_window_study(' in ''.join(code_cells())
