"""Test de fumée : le notebook est valide, son code s'exécute et ses dépendances s'importent."""

import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "vanillaoption.ipynb"


def test_notebook_is_valid_json_with_code_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert any(cell["cell_type"] == "code" for cell in nb["cells"])


def test_notebook_code_runs():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    exec(compile(source, str(NOTEBOOK), "exec"), {})  # noqa: S102 (notebook versionné)


def test_notebook_dependencies_import():
    import numpy
    from scipy.stats import norm

    assert numpy.isclose(norm.cdf(0.0), 0.5)


def test_ruff_version_is_pinned():
    """Sans version fixe, une release de ruff peut faire échouer la CI sans changement de code."""
    requirements = NOTEBOOK.with_name("requirements-dev.txt").read_text(encoding="utf-8")
    assert re.search(r"^ruff==\d+\.\d+\.\d+$", requirements, re.MULTILINE)
