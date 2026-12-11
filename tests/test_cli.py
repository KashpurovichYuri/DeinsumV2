"""Run each published example through the installed module command."""

from subprocess import check_output
import sys
import unittest


class CommandTests(unittest.TestCase):
    def test_each_example_reports_its_published_comparison(self):
        for example, result in [
            ("gemm", "tiled schedule traffic 576"),
            ("fusion", "92400 legal orders; threshold 6 words"),
            ("mttkrp", "Joint phase lower bound (all extents 8, S=8, X=24): 2464"),
        ]:
            with self.subTest(example=example):
                output = check_output([sys.executable, "-m", "deinsum", example], text=True)
                self.assertIn(result, output)
