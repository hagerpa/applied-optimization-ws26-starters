import re
import unittest
from pathlib import Path


class ReadmeTests(unittest.TestCase):
    def test_solution_and_edit_points_match_my_fit(self):
        root = Path(__file__).resolve().parents[1]
        script = (root / "my_fit.py").read_text()
        readme = (root / "README.md").read_text()
        core = script[script.index("import numpy"):]
        solution, *edits = re.findall(r"^```python\n(.*?)^```$", readme, re.M | re.S)
        self.assertEqual(solution, core)
        lines = solution.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("from "):
                self.assertNotIn(",", line)
                self.assertTrue(lines[i + 1].startswith("# "), line)
        self.assertTrue(edits)
        for excerpt in edits:
            self.assertIn(excerpt, core)
