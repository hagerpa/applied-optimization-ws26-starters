import re
import unittest
from pathlib import Path


class ReadmeTests(unittest.TestCase):
    def test_setup_and_results(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text()
        self.assertEqual([line for line in readme.splitlines() if line][:3], [
            "# ML3 · Pricing an American option by regression",
            "[ML3 project description (PDF)](project_ML3.pdf)",
            "## Set up your working copy",
        ])
        results = readme.split("python my_fit.py", 1)[1].split("## What to improve")[0]
        for figure in ("exercise.png", "exercise-paths.png"):
            self.assertTrue((root / figure).is_file())
            self.assertIn(f"]({figure})", results)

    def test_worked_solution_and_edit_points(self):
        root = Path(__file__).resolve().parents[1]
        script = (root / "my_fit.py").read_text()
        readme = (root / "README.md").read_text()
        example, *edits = re.findall(r"^```python\n(.*?)^```$", readme, re.M | re.S)
        self.assertEqual(example, script[script.index("from time import"):])
        lines = example.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("from "):
                self.assertNotIn(",", line)
                self.assertTrue(lines[i + 1].startswith("# "), line)
        self.assertTrue(edits)
        for excerpt in edits:
            self.assertIn(excerpt, example)
