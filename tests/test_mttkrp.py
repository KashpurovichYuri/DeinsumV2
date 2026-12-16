"""Verify the fixed Fig. 4 path against a direct contraction, not its access maps."""

from dataclasses import replace
from itertools import chain
from math import ceil
import unittest

from deinsum import (Access, Move, Point, Program, Word, best_feasible_candidate_by_replay,
                     emit_moves_for_grouped_updates, min_capacity_at_compulsory_traffic, mttkrp, one_extra_read_witness,
                     replay, reuse_each_x_across_rows, schedule_in_statement_order)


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
        with self.assertRaisesRegex(ValueError, "expected the fixed path"):
            list(reuse_each_x_across_rows(renamed, 1))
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
