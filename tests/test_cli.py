"""Run each published example through the installed module command."""

from subprocess import check_output
import sys
import unittest


class CommandTests(unittest.TestCase):
    def test_each_example_reports_its_published_comparison(self):
        for example, results in [
            ("gemm", ["tiled schedule traffic 576"]),
            ("fusion", ["92400 legal orders; threshold 6 words",
                        "recompute h in place | the default rule, or one permitting h | 12, 2, 7, 14",
                        "split, store and reload h | every rule | 16, 6, 4, 12",
                        "split, recompute h | the default rule, or one permitting h | 22, 2, 6, 20"]),
            ("mttkrp", ["Joint phase lower bound (all extents 8, S=8, X=24): 2464",
                        "recompute x in 2x1 | every rule | 24 reads, 4 writes, peak 6, 24 updates",
                        "store x, tile u 2x2: 5248 transfers, peak 7, 4608 updates | recompute x in 4x1, w per step: 5312 transfers, peak 7, 5120 updates",
                        "store x, tile u 4x2: 4224 transfers, peak 11, 4608 updates | recompute x in 2x2, w per step: 4416 transfers, peak 10, 6144 updates",
                        "store x, tile u 4x4: 3200 transfers, peak 21, 4608 updates | recompute x in 4x4, w per step: 2240 transfers, peak 26, 5120 updates"]),
        ]:
            with self.subTest(example=example):
                output = check_output([sys.executable, "-m", "deinsum", example], text=True)
                for result in results:
                    self.assertIn(result, output)
