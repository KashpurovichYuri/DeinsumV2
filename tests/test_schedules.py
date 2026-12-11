"""Check schedule construction and replay when domain and reduction orders differ."""

import unittest

from deinsum import (
    Program, consume_each_h, fusion, mttkrp, replay, reuse_each_x_across_rows,
    schedule_in_statement_order,
)


class ScheduleTests(unittest.TestCase):
    def test_named_schedules_ignore_extent_dictionary_order(self):
        for original, data, candidate, expected in [
            (fusion(1, 2, 3), {"T": [[[1, 2, 3], [4, 5, 6]]], "v": [1, -2, 0], "w": [2, 5]},
             consume_each_h, {"y": [-36]}),
            (mttkrp(1, 2, 3, 1), {"t": [[[1, 2, 3], [4, 5, 6]]], "v": [[2], [5]], "w": [[1], [-2], [0]]},
             lambda p: reuse_each_x_across_rows(p, 1), {"u": [[-36]]}),
        ]:
            p = Program(dict(reversed(original.extents.items())), original.statements.values(), original.outputs)
            for schedule in (candidate, schedule_in_statement_order):
                with self.subTest(outputs=p.outputs, schedule=schedule):
                    self.assertEqual(replay(p, data, 32, schedule(p)).outputs, expected)
