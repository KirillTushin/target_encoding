"""Check the numbers shown in the README and run the public notebook."""

import json
import re
from email import message_from_string
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pytest

import target_encoding
from target_encoding import TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def examples():
    namespace = {}
    for block in re.findall(r"```python\n(.*?)```", README, flags=re.S):
        exec(compile(block, "README.md", "exec"), namespace)
    return namespace


def test_city_means(examples):
    np.testing.assert_allclose(examples["future"].ravel(), [5 / 7, 4 / 5, 1 / 2, 2 / 3])
    assert examples["encoder"].target_mean_ == pytest.approx(2 / 3)


def test_training_rows(examples):
    np.testing.assert_allclose(
        examples["train"].ravel(), [0.8, 0.75, 0.8, 0.5, 0.5, 2 / 3, 0.75, 0.6, 2 / 3]
    )
    for split, expected in [((3, 3), 0.375), ((), 5 / 7)]:
        encoder = TargetEncoder(alpha=3, split=split)
        values = encoder.fit_transform(examples["X"], examples["y"])
        assert values[0, 0] == pytest.approx(expected)


def test_feature_and_prediction_examples(examples):
    assert examples["features"].shape == (9, 3)
    assert examples["probabilities"].shape == (2,)
    assert np.all((examples["probabilities"] >= 0) & (examples["probabilities"] <= 1))
    assert examples["labels"].shape == examples["estimates"].shape == (2,)
    assert np.isfinite(examples["estimates"]).all()


def test_readme_navigation():
    headings = re.findall(r"^#{1,3} (.+)$", README, flags=re.M)
    anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
    for target in re.findall(r"\]\(#([^)]+)\)", README):
        assert target in anchors


@pytest.mark.skipif(
    Path(target_encoding.__file__).resolve().parent == ROOT / "target_encoding",
    reason="Distribution CI checks the installed wheel outside the checkout",
)
def test_pypi_description():
    raw = distribution("target-encoding").read_text("METADATA")
    description = message_from_string(raw).get_payload()
    latex = re.compile(r"^```math\n.+?\n```$", re.M | re.S)
    html = re.compile(r'^<p align="center">(.+?)</p>$', re.M)
    formulas = html.findall(description)
    assert len(formulas) == len(latex.findall(README)) > 0
    assert latex.sub("FORMULA", README).strip() == html.sub("FORMULA", description).strip()
    assert all("\\" not in formula for formula in formulas)
    assert "<sub>" in description and "<sup>" in description
    assert "(3 + 3 · (6/9)) / (4 + 3)" in description


def test_example_notebook():
    path = ROOT / "experiments" / "Example of usage.ipynb"
    namespace = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
    assert np.isfinite(namespace["pred"]).all()
