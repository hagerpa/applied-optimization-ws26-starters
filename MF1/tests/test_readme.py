import inspect
import re
import unittest
from pathlib import Path

from ao_finance.grid import log_differences, roughness


class ReadmeTests(unittest.TestCase):
    def test_synthetic_example(self):
        project = Path(__file__).resolve().parents[1]
        readme = (project / "README.md").read_text()
        figure = "synthetic-implied-volatility.png"
        self.assertTrue((project / figure).is_file())
        self.assertIn(f"include {figure}", (project / "MANIFEST.in").read_text().splitlines())
        self.assertLess(readme.index("python my_fit.py`"), readme.index(f"]({figure})"))
        self.assertLess(readme.index(f"]({figure})"), readme.index("python my_fit.py --market"))

    def test_examples_match_my_fit(self):
        project = Path(__file__).resolve().parents[1]
        script = (project / "my_fit.py").read_text()
        readme = (project / "README.md").read_text()
        basic, improvements = readme.split("## What to improve\n", 1)
        basic = basic.split("## A basic solution with a power curve\n", 1)[1]
        python_blocks = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
        calibration, plotting = python_blocks.findall(basic)
        for source in (script, calibration, plotting):
            lines = source.splitlines()
            for i, line in enumerate(lines):
                if line.startswith("from "):
                    self.assertNotIn(",", line)
                    self.assertTrue(lines[i + 1].startswith("# "), line)
        model_start = calibration.index("def local_volatility(")
        penalty_code = calibration[calibration.index("def log_differences("):model_start]
        functions = [inspect.getsource(f).rstrip() for f in (log_differences, roughness)]
        self.assertEqual(penalty_code.rstrip(), "\n\n\n".join(functions))
        settings = "MARKET_CASES ="
        calibration_code = calibration[calibration.index(settings):].replace(penalty_code, "")
        plotting_code = plotting[plotting.index("def plot_smile("):]
        self.assertEqual(calibration_code + "\n\n" + plotting_code,
                         script[script.index(settings):])
        for excerpt in python_blocks.findall(improvements):
            self.assertIn(excerpt, script)
