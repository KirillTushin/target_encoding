"""Check the calculator against PyPI 2.0.0 with Python and Node.js."""

import itertools
import json
import os
import random
import re
import subprocess
import unittest
from pathlib import Path

import numpy as np

from target_encoding import TargetEncoder, __version__

PAGE = Path(__file__).resolve().parents[1] / "docs" / "calculator.html"
PAIRS = [
    ["North", "weekday"],
    ["North", "weekend"],
    ["South", "weekday"],
    ["South", "weekend"],
]
ALPHAS = (0, 1, 10, 20, 50, 100, 200)


def datasets():
    # All placements of a success, a failure or no observation in each cell.
    for counts in itertools.product(((0, 0), (0, 1), (1, 1)), repeat=4):
        if any(total for _, total in counts):
            yield counts
    yield ((10, 100), (90, 100), (90, 100), (10, 100))
    yield ((1, 3), (0, 0), (0, 0), (0, 0))
    yield ((0, 0), (0, 0), (2, 7), (1, 13))
    yield ((0, 0), (1, 1), (0, 199), (9, 47))
    rng = random.Random(20261227)
    for _ in range(32):
        totals = [rng.randrange(1, 100)] + rng.choices([0, 1, 2, 17, 83, 211], k=3)
        rng.shuffle(totals)
        yield tuple((rng.randint(0, n), n) for n in totals)


def calculate_in_node(cases):
    scripts = re.findall(
        r"""<script\s+id=["']math["']\s*>(.*?)</script>""",
        PAGE.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    if len(scripts) != 1:
        raise ValueError(f"Expected one math script in {PAGE}, found {len(scripts)}")
    node = os.environ.get("NODE_BINARY", "node")
    runner = """
        const cases = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
        const results = cases.map(([counts, alpha]) => {
            const values = calculate(counts, alpha);
            return {
                values,
                features: values.map(row => row.map(featureText)),
                percentages: values.map(row => percent(row[2]))
            };
        });
        process.stdout.write(JSON.stringify(results));
    """
    result = subprocess.run(
        [node, "-e", scripts[0] + "\n" + runner],
        input=json.dumps(cases),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=20,
    )
    return json.loads(result.stdout)


class CalculatorTests(unittest.TestCase):
    def test_rounding(self):
        # 1/32 and 3/32 are exact halfway cases. The ties go in opposite directions.
        counts = ((1, 32), (3, 32), (1, 3), (2, 3))
        output = calculate_in_node([(counts, 0)])[0]
        self.assertEqual(
            [row[2] for row in output["features"]],
            ["0.0312", "0.0938", "0.3333", "0.6667"],
        )
        self.assertEqual(output["percentages"], ["3.12%", "9.38%", "33.33%", "66.67%"])

    def test_new_visits(self):
        self.assertEqual(__version__, "2.0.0")
        cases = list(itertools.product(datasets(), ALPHAS))
        outputs = calculate_in_node(cases)
        self.assertEqual(len(outputs), len(cases))
        constant = 0
        max_error = 0.0
        for (counts, alpha), output in zip(cases, outputs):
            with self.subTest(counts=counts, alpha=alpha):
                X, y = [], []
                for pair, (positive, n) in zip(PAIRS, counts):
                    X.extend([pair] * n)
                    y.extend([1] * positive + [0] * (n - positive))
                kwargs = {"alpha": alpha, "interactions": [(0, 1)]}
                encoder = TargetEncoder(**kwargs, target_type="binary")
                if len(set(y)) == 1:
                    # Binary mode deliberately rejects a one-class target.
                    with self.assertRaisesRegex(ValueError, "require two classes"):
                        encoder.fit(X, y)
                    encoder = TargetEncoder(**kwargs, target_type="continuous")
                    constant += 1
                expected = encoder.fit(X, y).transform(PAIRS)
                values = np.asarray(output["values"])
                self.assertEqual(values.shape, (4, 3))
                self.assertIn(values.dtype.kind, "iuf")
                self.assertTrue(np.all((values >= 0) & (values <= 1)))
                np.testing.assert_allclose(values, expected, rtol=0, atol=1e-14)
                rounded = expected.round(4)
                self.assertEqual(
                    output["features"], [[f"{x:.4f}" for x in row] for row in rounded]
                )
                self.assertEqual(
                    output["percentages"], [f"{x:.2%}" for x in rounded[:, 2]]
                )
                max_error = max(max_error, float(np.max(np.abs(values - expected))))
        print(
            f"{len(cases) - constant} binary cases, {constant} single-class controls, "
            f"{len(cases) * 12} values, max absolute error {max_error:.3g}"
        )


if __name__ == "__main__":
    unittest.main()
