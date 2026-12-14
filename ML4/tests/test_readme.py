import re
import unittest
from pathlib import Path

from ml4 import load_data


class ReadmeTests(unittest.TestCase):
    def test_project_link_leads_straight_to_setup(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text()
        opening = [line.strip() for line in readme.splitlines() if line.strip()][:3]
        self.assertEqual(opening, [
            "# ML4 · Classifying banknotes with a kernel method",
            "[ML4 project description (PDF)](project_ML4.pdf)",
            "## Set up your working copy",
        ])
        self.assertTrue((root / "project_ML4.pdf").is_file())
        self.assertLess(readme.index("python my_fit.py"), readme.index("](classification.png)"))

    def test_observations(self):
        root = Path(__file__).resolve().parents[1]
        self.assertTrue((root / "observations.png").is_file())
        text = (root / "README.md").read_text().replace("−", "-")
        (X, y), _, _ = load_data()
        for i in (360, 584):
            values = " | ".join(f"{v:.3f}" for v in X[i])
            self.assertIn(f"| `X[{i}]` | {values} | {y[i]:+g} |", text)

    def test_worked_solution_and_edit_points(self):
        root = Path(__file__).resolve().parents[1]
        script = (root / "my_fit.py").read_text()
        readme = (root / "README.md").read_text()
        example, *edits = re.findall(r"^```python\n(.*?)^```$", readme, re.M | re.S)
        self.assertEqual(example, script[script.index("import numpy as np"):])
        lines = example.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("from "):
                self.assertNotIn(",", line)
                self.assertTrue(lines[i + 1].startswith("# "), line)
        self.assertTrue(edits)
        for excerpt in edits:
            self.assertIn(excerpt, example)
