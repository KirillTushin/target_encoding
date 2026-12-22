"""Run user-facing examples from the checkout or the source distribution."""

import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["README.md", "docs/algorithms.md"])
def test_python_examples(filename):
    source = (ROOT / filename).read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", source, flags=re.S)
    assert examples
    namespace = {}
    for i, example in enumerate(examples):
        exec(compile(example, filename, "exec"), namespace)
        if filename == "README.md" and i == 0:
            np.testing.assert_allclose(
                namespace["train"].ravel(), [0.625, 0.875, 0.625, 0.875, 0.25, 0.75]
            )
            np.testing.assert_allclose(namespace["future"].ravel(), [7 / 15, 13 / 15, 2 / 3])
