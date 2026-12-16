"""Check schedule construction, candidate comparison and replay when domain and reduction orders differ."""

from itertools import chain, product
import unittest

from deinsum import (
    Access, Move, Point, Program, Replay, Statement, Word, best_feasible_candidate_by_replay, consume_each_h,
    emit_moves_for_grouped_updates, fusion, mttkrp, replay, reuse_each_x_across_rows, schedule_in_statement_order,
)


def points(trace):
    """Keep only the updates of a trace, dropping its memory moves."""
    return [op for op in trace if isinstance(op, Point)]


def stores(trace):
    """Count the stores of a trace."""
    return sum(isinstance(op, Move) and op.action == "store" for op in trace)


class ScheduleTests(unittest.TestCase):
    def test_candidate_comparison_measures_a_recompute_only_under_permission(self):
        p = mttkrp(2, 2, 2, 2)
        data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}

        def recompute():
            """Make x[0,0,0] again after the stored statement order has finished."""
            stored = schedule_in_statement_order(p, release_between_statements=True)
            return chain(stored, (Move("load", Word("v", (0, 0))), Move("load", Word("w", (0, 0))),
                                  p.point("x", j=0, k=0, l=0)))

        # The prescribed order transfers 24 + 12 words in 24 updates; the recompute adds two reads and one update.
        self.assertEqual(best_feasible_candidate_by_replay(p, data, 10, [("recompute", recompute())]),
                         ("recompute", Replay({"u": [[58, 39], [67, 49]]}, 26, 12, 10, 25)))
        with self.assertRaisesRegex(ValueError, "out-of-order or repeated update"):
            best_feasible_candidate_by_replay(p, data, 10, [("recompute", recompute())], recomputation=False)

    def test_traffic_and_peak_tie_is_broken_by_fewer_updates(self):
        p = fusion(2, 2, 2)
        data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}

        def redundant_pass():
            """Repeat both steps of h(0,0) while their inputs are still resident, so nothing is read again."""
            order = []
            for i, j in product(range(2), repeat=2):
                steps = [p.point("h", i=i, j=j, k=k) for k in range(2)]
                order.extend(steps * 2 if (i, j) == (0, 0) else steps)
                order.append(p.point("y", i=i, j=j))
            vectors = (Word(name, (n,)) for name in ("v", "w") for n in range(2))
            return emit_moves_for_grouped_updates(p, [order], preload=vectors)

        self.assertEqual(replay(p, data, 7, redundant_pass()), Replay({"y": [-4, 0]}, 12, 2, 7, 14))
        self.assertEqual(replay(p, data, 7, consume_each_h(p)), Replay({"y": [-4, 0]}, 12, 2, 7, 12))
        for candidates in [[("consume_each_h", consume_each_h(p)), ("redundant", redundant_pass())],
                          [("redundant", redundant_pass()), ("consume_each_h", consume_each_h(p))]]:
            with self.subTest(first=candidates[0][0]):
                best = best_feasible_candidate_by_replay(p, data, 7, candidates)
                self.assertEqual(best, ("consume_each_h", Replay({"y": [-4, 0]}, 12, 2, 7, 12)))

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
