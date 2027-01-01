"""Run each published example through the installed module command."""

from subprocess import check_output
import sys
import unittest

from tests import extended


class CommandTests(unittest.TestCase):
    @extended
    def test_each_example_reports_its_published_comparison(self):
        for example, results in [
            ("gemm", ["phase lower bound 368 at X=24 and 374 at the strongest integer budget X=19; tiled schedule traffic 576"]),
            ("fusion", ["92400 legal orders; threshold 6 words",
                        "recompute h in place | the default rule, or one permitting h | 12, 2, 7, 14",
                        "split, store and reload h | every rule | 16, 6, 4, 12",
                        "split, recompute h | the default rule, or one permitting h | 22, 2, 6, 20"]),
            ("mttkrp", ["8^4 at S=8, X=22: lower bound 2498, 19 updates per phase | every legal trace under the strict rule, and elsewhere only a trace that makes each x once",
                        "8^4 at S=8, X=19: lower bound 1551, 29 updates per phase | every legal trace under every rule",
                        "8^4 at S=8, X=19: lower bound 3212, 14 updates per phase",
                        "8^4 at S=8, X=20: lower bound 1488, 33 updates per phase | every legal trace under every rule",
                        "Phase-local premise on recompute x in 4x1, w per step: [False, False, False]",
                        "recompute x in 2x1 | every rule | 24 reads, 4 writes, peak 6, 24 updates",
                        "store x, tile u 2x2: 5248 transfers, peak 7, 4608 updates | recompute x in 4x1, w per step: 5312 transfers, peak 7, 5120 updates",
                        "store x, tile u 4x2: 4224 transfers, peak 11, 4608 updates | recompute x in 2x2, w per step: 4416 transfers, peak 10, 6144 updates",
                        "store x, tile u 4x4: 3200 transfers, peak 21, 4608 updates | recompute x in 4x4, w per step: 2240 transfers, peak 26, 5120 updates | 742 for every trace, 1100 for each x made once"]),
        ]:
            with self.subTest(example=example):
                output = check_output([sys.executable, "-m", "deinsum", example], text=True)
                for result in results:
                    self.assertIn(result, output)
