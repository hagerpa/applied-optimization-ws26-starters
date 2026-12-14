import re
import unittest
from pathlib import Path


class ReadmeTests(unittest.TestCase):
    def test_worked_solution_and_edit_points_match_the_script(self):
        project = Path(__file__).resolve().parents[1]
        script = (project / "my_fit.py").read_text()
        readme = (project / "README.md").read_text()
        worked, *edit_points = re.findall(r"^```python\n(.*?)^```$", readme, re.M | re.S)
        self.assertEqual(worked, script[script.index("import numpy"):])
        lines = worked.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("from "):
                self.assertNotIn(",", line)
                self.assertTrue(lines[i + 1].startswith("# "), line)
        self.assertTrue(edit_points)
        for excerpt in edit_points:
            self.assertIn(excerpt, script)
