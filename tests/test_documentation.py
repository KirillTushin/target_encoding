"""Run user-facing examples from the checkout or the source distribution."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "filename", ["README.md", "docs/pypi.md", "docs/recipes.md", "docs/algorithms.md"]
)
def test_python_examples(filename):
    source = (ROOT / filename).read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", source, flags=re.S)
    assert examples
    namespace = {}
    for i, example in enumerate(examples):
        exec(compile(example, filename, "exec"), namespace)
        if filename in {"README.md", "docs/pypi.md"} and i == 0:
            np.testing.assert_allclose(
                namespace["train"].ravel(), [0.625, 0.875, 0.625, 0.875, 0.25, 0.75]
            )
            np.testing.assert_allclose(namespace["future"].ravel(), [7 / 15, 13 / 15, 2 / 3])


def test_repository_and_pypi_use_the_same_quick_start():
    def first_sample(file):
        return (ROOT / file).read_text(encoding="utf-8").split("```python")[1].split("```")[0]

    assert first_sample("README.md") == first_sample("docs/pypi.md")


def test_example_notebook():
    path = ROOT / "experiments" / "Example of usage.ipynb"
    namespace = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
    assert np.isfinite(namespace["pred"]).all()
