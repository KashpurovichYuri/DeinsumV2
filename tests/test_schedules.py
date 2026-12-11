"""Check schedule construction and replay when domain and reduction orders differ."""

import unittest

from deinsum import (
    Access, Move, Point, Program, Statement, consume_each_h, fusion, mttkrp, replay,
    reuse_each_x_across_rows, schedule_in_statement_order,
)


def points(trace):
    """Keep only the updates of a trace, dropping its memory moves."""
    return [op for op in trace if isinstance(op, Point)]


def stores(trace):
    """Count the stores of a trace."""
    return sum(isinstance(op, Move) and op.action == "store" for op in trace)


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

    def test_release_policy_changes_memory_moves_but_not_the_arithmetic(self):
        weighted_sum = Program(
            {"i": 2, "k": 3},
            [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), reduction="k"),
             Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), reduction="i")],
            outputs=("score",),
        )
        for p, data in [
            (fusion(2, 3, 2), {"T": [[[1 + (i * 3 + j) * 2 + k for k in range(2)] for j in range(3)] for i in range(2)],
                               "v": [2, -1], "w": [3, -2, 4]}),
            (mttkrp(2, 2, 2, 2), {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]],
                                 "w": [[-2, 1], [5, 2]]}),
            (weighted_sum, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}),
        ]:
            with self.subTest(outputs=p.outputs):
                retained = list(schedule_in_statement_order(p))
                released = list(schedule_in_statement_order(p, release_between_statements=True))
                self.assertEqual(points(retained), points(released))
                self.assertGreater(stores(released), stores(retained))
                capacity = sum(t.size for t in p.tensors.values())
                self.assertEqual(replay(p, data, capacity, retained).outputs, replay(p, data, capacity, released).outputs)
