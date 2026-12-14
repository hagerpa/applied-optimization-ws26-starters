import re
import unittest
from pathlib import Path


class ReadmeTests(unittest.TestCase):
    def test_project_link_leads_straight_to_setup(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text()
        opening = [line.strip() for line in readme.splitlines() if line.strip()][:3]
        self.assertEqual(opening, [
            "# IP1 · Recovering a signal from incomplete observations",
            "[IP1 project description (PDF)](project_IP1.pdf)",
            "## Set up your working copy",
        ])
        self.assertTrue((root / "project_IP1.pdf").is_file())
        self.assertLess(readme.index("python my_fit.py"), readme.index("](recovery.png)"))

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
