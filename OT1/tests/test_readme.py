import re
import unittest
from pathlib import Path


class ReadmeTests(unittest.TestCase):
    def test_description_and_figure(self):
        root = Path(__file__).resolve().parents[1]
        text = (root / "README.md").read_text()
        opening = [line.strip() for line in text.splitlines() if line.strip()][:3]
        self.assertEqual(opening, [
            "# OT1 · Estimating a rainfall image by optimal transport",
            "[OT1 project description (PDF)](project_OT1.pdf)",
            "## Set up your working copy",
        ])
        self.assertLess(text.index("python my_fit.py"), text.index("](rainfall.png)"))
        for link in re.findall(r"\]\(([^)]+)\)", text):
            self.assertTrue(link.startswith("https://") or (root / link).is_file(), link)

    def test_worked_solution_and_edit_points(self):
        root = Path(__file__).resolve().parents[1]
        script = (root / "my_fit.py").read_text()
        text = (root / "README.md").read_text()
        example, *edits = re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)
        self.assertEqual(example, script[script.index("import numpy as np"):])
        lines = example.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("from "):
                self.assertNotIn(",", line)
                self.assertTrue(lines[i + 1].startswith("# "), line)
        self.assertTrue(edits)
        for excerpt in edits:
            self.assertIn(excerpt, example)
