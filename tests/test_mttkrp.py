"""Verify the fixed Fig. 4 path against a direct contraction, not its access maps."""

from dataclasses import replace
from itertools import chain
from math import ceil
import unittest

from deinsum import (
    Access, Move, Point, Program, Replay, Word, best_feasible_candidate_by_replay, candidate_schedules, emit_moves_for_grouped_updates, min_capacity_at_compulsory_traffic, mttkrp, one_extra_read_witness, recompute_x_in_box, replay, replay_candidates, reuse_each_x_across_rows, schedule_in_statement_order, store_x_then_tile_u,
)


def example(I, J, K, L):
    """Compute a signed MTTKRP reference directly from the three supplied factors."""
    t = [[[5*i - 3*j + k for k in range(K)] for j in range(J)] for i in range(I)]
    v = [[j - 2*l + 1 for l in range(L)] for j in range(J)]
    w = [[2*k + l - 3 for l in range(L)] for k in range(K)]
    u = [[sum(t[i][j][k] * v[j][l] * w[k][l] for j in range(J) for k in range(K))
          for l in range(L)] for i in range(I)]
    return {"t": t, "v": v, "w": w}, {"u": u}


class MttkrpTest(unittest.TestCase):
    def test_rank_slab_schedule_rejects_a_declaration_it_was_not_written_for(self):
        x, u = mttkrp(2, 2, 2, 2).statements.values()
        renamed = Program(
            {"a": 2, "b": 2, "c": 2, "d": 2},
            (replace(x, left=Access("v", "bd"), right=Access("w", "cd"), output=Access("x", "bcd")),
             replace(u, left=Access("t", "abc"), right=Access("x", "bcd"), output=Access("u", "ad"), reduction="bc")),
            outputs=("u",),
        )
        for schedule in (lambda q: reuse_each_x_across_rows(q, 1), lambda q: store_x_then_tile_u(q, 1, 1),
                         lambda q: recompute_x_in_box(q, 1, 1), candidate_schedules):
            with self.subTest(schedule=schedule), self.assertRaisesRegex(ValueError, "expected the fixed path"):
                list(schedule(renamed))
        with self.assertRaisesRegex(ValueError, "expected the fixed path"):
            list(one_extra_read_witness(renamed))
        with self.assertRaisesRegex(ValueError, "all extents two"):
            list(one_extra_read_witness(mttkrp(2, 2, 2, 3)))

    def test_rectangular_shapes_fanout_and_clipped_slabs(self):
        for I, J, K, L in [(2, 3, 4, 5), (1, 1, 1, 1)]:
            p = mttkrp(I, J, K, L)
            data, expected = example(I, J, K, L)
            self.assertEqual(p.work, (I + 1) * J*K*L)
            self.assertEqual(p.compulsory, I*J*K + J*L + K*L + I*L)
            at = (J-1, K-1, L-1)
            groups = p.address_groups(p.points("u"))
            self.assertEqual(groups[Word("x", at)], {Point("u", (i, *at)) for i in range(I)})
            capacity = sum(t.size for t in p.tensors.values())
            separate = replay(p, data, capacity, schedule_in_statement_order(p, release_between_statements=True))
            self.assertEqual(separate.outputs, expected)
            self.assertEqual(separate.reads + separate.writes, p.compulsory + 2*J*K*L)
            for b in range(1, L+1):
                run = replay(p, data, capacity, reuse_each_x_across_rows(p, b))
                self.assertEqual(run.outputs, expected)
                self.assertEqual((run.reads, run.writes), (J*L + K*L + ceil(L/b)*I*J*K, I*L))

    def test_do_not_drop_product_after_only_one_consumer(self):
        p = mttkrp(2, 2, 2, 2)
        data, _ = example(2, 2, 2, 2)
        trace = list(reuse_each_x_across_rows(p, 2))
        end = trace.index(Point("u", (0, 0, 0, 0))) + 1
        with self.assertRaisesRegex(ValueError, "unsaved live"):
            replay(p, data, 12, [*trace[:end], Move("drop", Word("x", (0, 0, 0)))], recomputation=False)

    def test_retaining_x_matches_the_eleven_word_threshold_without_materialization(self):
        p = mttkrp(2, 2, 2, 2)
        data, expected = example(2, 2, 2, 2)
        result = min_capacity_at_compulsory_traffic(p)
        self.assertEqual((result.capacity, result.legal_orders), (11, 619518072549376))
        for trace in [emit_moves_for_grouped_updates(p, [result.order]), schedule_in_statement_order(p)]:
            run = replay(p, data, 11, trace)
            self.assertEqual((run.outputs, run.reads, run.writes, run.peak), (expected, 16, 4, 11))
        run = replay(p, data, 10, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual((run.reads, run.writes, run.peak), (24, 12, 10))

    def test_wider_rank_block_saves_traffic_only_when_it_fits(self):
        p = mttkrp(2, 2, 2, 2)
        data, _ = example(2, 2, 2, 2)

        def widths():
            """Supply fresh iterators for the two legal rank widths."""
            return [(b, reuse_each_x_across_rows(p, b)) for b in (1, 2)]

        self.assertIsNone(best_feasible_candidate_by_replay(p, data, 5, widths()))
        for s, expected in [(6, (1, 28, 6)), (11, (1, 28, 6)), (12, (2, 20, 12))]:
            b, run = best_feasible_candidate_by_replay(p, data, s, widths())
            self.assertEqual((b, run.reads + run.writes, run.peak), expected)
        # A bad trace is not silently discarded as a memory-infeasible candidate.
        bad = chain(reuse_each_x_across_rows(p, 2), [Move("load", Word("unknown", ()))])
        with self.assertRaisesRegex(ValueError, "out-of-range word"):
            best_feasible_candidate_by_replay(p, data, 5, [("bad", bad)])

    def test_one_extra_read_at_ten_words_reaches_note_three_optimum(self):
        program = mttkrp(2, 2, 2, 2)
        data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]],
                "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
        run = replay(program, data, 10, one_extra_read_witness(program))
        self.assertEqual((run.reads, run.writes, run.peak), (17, 4, 10))
        self.assertEqual(run.outputs, {"u": [[58, 39], [67, 49]]})


class RecomputeBoxTest(unittest.TestCase):
    data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
    result = [[58, 39], [67, 49]]

    def test_k_block_outside_j_breaks_the_reduction_order(self):
        p = mttkrp(2, 2, 2, 2)
        order = [q for k0 in range(2) for j in range(2) for k in [k0] for l in range(2)
                 for q in (p.point("x", j=j, k=k, l=l), *(p.point("u", i=i, j=j, k=k, l=l) for i in range(2)))]
        for rule in (True, False):  # Steps 0, 2, 1, 3 of each output: the second j comes before the second k.
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, r"out-of-order.*\(0, 1, 0, 0\)"):
                replay(p, self.data, 12, emit_moves_for_grouped_updates(p, [order]), rule)

    def test_tiny_schedules_at_ten_and_eleven_words(self):
        p = mttkrp(2, 2, 2, 2)
        cost = {  # reads, writes, peak words, executed updates; prescribed work is 24
            "statement order, store and release": (24, 12, 10, 24), "statement order, retain x": (16, 4, 11, 24),
            "rank slab 1": (24, 4, 6, 24), "rank slab 2": (16, 4, 12, 24),
            "store x, tile u 1x1": (44, 12, 3, 24), "store x, tile u 1x2": (36, 12, 4, 24),
            "store x, tile u 2x1": (36, 12, 4, 24), "store x, tile u 2x2": (28, 12, 7, 24),
            "recompute x in 1x1": (32, 4, 5, 32), "recompute x in 1x1, w per step": (40, 4, 4, 32),
            "recompute x in 1x2": (24, 4, 9, 32), "recompute x in 1x2, w per step": (32, 4, 7, 32),
            "recompute x in 2x1": (24, 4, 6, 24), "recompute x in 2x1, w per step": (28, 4, 5, 24),
            "recompute x in 2x2": (16, 4, 12, 24), "recompute x in 2x2, w per step": (20, 4, 10, 24),
        }
        too_wide = {10: {"statement order, retain x", "rank slab 2", "recompute x in 2x2"},
                    11: {"rank slab 2", "recompute x in 2x2"}}
        for capacity in (10, 11):
            results = dict(replay_candidates(p, self.data, capacity, [(label, trace) for (_, label), trace in candidate_schedules(p)]))
            self.assertEqual(set(results), set(cost))
            for label, (reads, writes, peak, updates) in cost.items():
                with self.subTest(capacity=capacity, schedule=label):
                    expected = None if label in too_wide[capacity] else Replay({"u": self.result}, reads, writes, peak, updates)
                    self.assertEqual(results[label], expected)

    def test_only_a_rule_permitting_x_accepts_a_box_narrower_than_i(self):
        p = mttkrp(2, 2, 2, 2)
        narrow = lambda: recompute_x_in_box(p, 1, 2)  # Two row blocks of one row: every x is made twice.
        wide = lambda: recompute_x_in_box(p, 2, 1)  # One row block of all rows: nothing is made twice.
        with self.assertRaisesRegex(ValueError, "cannot drop unsaved live word"):
            replay(p, self.data, 12, narrow(), False)
        for rule in (True, {"x": True}):
            self.assertEqual(replay(p, self.data, 9, narrow(), rule).outputs, {"u": self.result})
        for rule in (False, {}):
            self.assertEqual(replay(p, self.data, 6, wide(), rule).updates, 24)

    def test_each_candidate_is_named_for_the_strategy_its_trace_needs(self):
        p = mttkrp(2, 2, 2, 2)
        capacity = sum(t.size for t in p.tensors.values())  # Every candidate fits; only its rule is in question.
        names = [(kind, label) for (kind, label), trace in candidate_schedules(p)]
        self.assertEqual(sorted({kind for kind, label in names}), ["recompute", "reuse"])
        for index, (kind, label) in enumerate(names):
            with self.subTest(strategy=kind, schedule=label):
                trace = lambda: candidate_schedules(p)[index][1]  # A fresh iterator for each replay.
                replay(p, self.data, capacity, trace(), {"x": True})
                if kind == "reuse":
                    replay(p, self.data, capacity, trace(), False)
                else:
                    with self.assertRaisesRegex(ValueError, "unsaved live"):
                        replay(p, self.data, capacity, trace(), False)

    def test_box_sides_must_be_positive_integers(self):
        p = mttkrp(2, 2, 2, 2)
        for sides in [(0, 1), (2, -1), (1.0, 1), (True, 1)]:
            for schedule in (recompute_x_in_box, store_x_then_tile_u):
                with self.subTest(sides=sides, schedule=schedule.__name__), self.assertRaisesRegex(ValueError, "box sides must be positive integers"):
                    list(schedule(p, *sides))

    def test_holding_w_for_one_step_lowers_the_peak_of_a_narrow_box(self):
        p = mttkrp(8, 8, 8, 8)
        ones = [[1] * 8 for _ in range(8)]
        held = replay(p, {"t": [[[1] * 8 for _ in range(8)] for _ in range(8)], "v": ones, "w": ones}, 7, recompute_x_in_box(p, 4, 1, hold={"w": "jk"}))
        self.assertEqual((held.reads, held.writes, held.peak, held.updates), (5248, 64, 7, 5120))
        with self.assertRaisesRegex(ValueError, "capacity 7 exceeded"):  # Every w of the box stays to its last j.
            replay(p, {"t": [[[1] * 8 for _ in range(8)] for _ in range(8)], "v": ones, "w": ones}, 7, recompute_x_in_box(p, 4, 1))

    def test_clipped_box_at_unequal_extents_matches_the_direct_contraction(self):
        p = mttkrp(5, 3, 4, 6)  # Rows 2, 2, 1 and columns 4, 2.
        data, expected = example(5, 3, 4, 6)
        run = replay(p, data, 16, recompute_x_in_box(p, 2, 4, hold={"w": "jk"}))
        self.assertEqual((run.outputs, run.reads, run.writes, run.peak, run.updates), (expected, 390, 30, 16, 576))

    def test_named_winners_at_eight_words_and_above(self):
        p = mttkrp(8, 8, 8, 8)
        data, expected = example(8, 8, 8, 8)
        for label, schedule, capacity, cost in [
            ("store x, tile u 2x2", lambda: store_x_then_tile_u(p, 2, 2), 7, (4672, 576, 7, 4608)),
            ("store x, tile u 4x4", lambda: store_x_then_tile_u(p, 4, 4), 21, (2624, 576, 21, 4608)),
            ("recompute x in 4x1, w per step", lambda: recompute_x_in_box(p, 4, 1, hold={"w": "jk"}), 7, (5248, 64, 7, 5120)),
            ("recompute x in 4x4, w per step", lambda: recompute_x_in_box(p, 4, 4, hold={"w": "jk"}), 26, (2176, 64, 26, 5120)),
        ]:
            with self.subTest(schedule=label):
                run = replay(p, data, capacity, schedule())
                self.assertEqual((run.outputs, run.reads, run.writes, run.peak, run.updates), (expected, *cost))
                with self.assertRaisesRegex(ValueError, "capacity"):
                    replay(p, data, capacity - 1, schedule())
