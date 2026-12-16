"""Compare fusion orders by numerical result, intermediate transfers and peak storage."""

from dataclasses import replace
import unittest

from deinsum import (
    Access, Point, Program, consume_each_h, emit_moves_for_grouped_updates, fusion, min_capacity_at_compulsory_traffic, recompute_h_after_split, recompute_h_in_place, replay, schedule_in_statement_order,
)
from deinsum.kernels.fusion import TINY_WITNESS


def fusion_reference(I, J, K):
    """Compute signed inputs and the two contractions directly, without replay."""
    tensor = [[[1 + (i * J + j) * K + k for k in range(K)] for j in range(J)] for i in range(I)]
    v = [(-1)**k * (2 - k) for k in range(K)]
    w = [(-1)**j * (3 - j) for j in range(J)]
    h = [[sum(x * z for x, z in zip(row, v)) for row in plane] for plane in tensor]
    return {"T": tensor, "v": v, "w": w}, [sum(x * z for x, z in zip(row, w)) for row in h]


class FusionTests(unittest.TestCase):
    def test_consume_each_h_rejects_a_declaration_it_was_not_written_for(self):
        h, y = fusion(2, 2, 2).statements.values()
        renamed = Program(
            {"a": 2, "b": 2, "c": 2},
            (replace(h, left=Access("T", "abc"), right=Access("v", "c"), output=Access("h", "ab"), reduction="c"),
             replace(y, left=Access("h", "ab"), right=Access("w", "b"), output=Access("y", "a"), reduction="b")),
            outputs=("y",),
        )
        self.assertFalse(renamed.same_as(fusion(2, 2, 2)))
        self.assertTrue(fusion(2, 2, 2).same_as(fusion(2, 2, 2)))
        for schedule in (consume_each_h, recompute_h_in_place, recompute_h_after_split):
            with self.subTest(schedule=schedule.__name__), self.assertRaisesRegex(ValueError, "expected the two-statement example"):
                list(schedule(renamed))

    def test_materializing_h_adds_one_store_and_one_load_per_element(self):
        for I, J, K in [(2, 2, 2), (2, 3, 5), (1, 1, 1)]:
            p = fusion(I, J, K)
            inputs, expected = fusion_reference(I, J, K)
            for label, trace, extra, tiny_peak in [
                ("stored h", schedule_in_statement_order(p, release_between_statements=True), I * J, 4),
                ("immediate use", consume_each_h(p), 0, 7),
            ]:
                with self.subTest(extents=(I, J, K), schedule=label):
                    run = replay(p, inputs, J + K + 3, trace)
                    self.assertEqual(run.outputs, {"y": expected})
                    self.assertEqual((run.reads, run.writes), (I * J * K + J + K + extra, I + extra))
                    if I == J == K == 2:
                        self.assertEqual(run.peak, tiny_peak)

    def test_retained_and_searched_orders_both_attain_fourteen_transfers_at_six_words(self):
        p = fusion(2, 2, 2)
        data, expected = fusion_reference(2, 2, 2)
        result = min_capacity_at_compulsory_traffic(p)
        for order in [result.order, TINY_WITNESS]:
            trace = list(emit_moves_for_grouped_updates(p, [order]))
            run = replay(p, data, 6, trace)
            self.assertEqual((run.outputs["y"], run.reads, run.writes, run.peak), (expected, 12, 2, 6))
            with self.assertRaisesRegex(ValueError, "capacity"):
                replay(p, data, 5, trace)


class RecomputeFusionTest(unittest.TestCase):
    data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}

    def test_repeated_pass_with_resident_operands_adds_work_and_no_read(self):
        p = fusion(2, 2, 2)
        inputs, expected = fusion_reference(2, 2, 2)
        consume = replay(p, inputs, 7, consume_each_h(p))
        again = replay(p, inputs, 7, recompute_h_in_place(p))
        self.assertEqual((again.outputs, again.reads, again.writes, again.peak), ({"y": expected}, consume.reads, consume.writes, consume.peak))
        self.assertEqual((consume.updates, again.updates, p.work), (12, 14, 12))
        with self.assertRaisesRegex(ValueError, "out-of-order or repeated update"):
            replay(p, inputs, 7, recompute_h_in_place(p), False)

    def test_recomputing_after_a_split_rereads_what_storing_would_have_kept(self):
        p = fusion(2, 2, 2)
        inputs, expected = fusion_reference(2, 2, 2)
        again = replay(p, inputs, 6, recompute_h_after_split(p))
        stored = replay(p, inputs, 4, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual((again.outputs, again.reads, again.writes, again.peak, again.updates), ({"y": expected}, 22, 2, 6, 20))
        self.assertLess((stored.reads + stored.writes, stored.updates), (again.reads + again.writes, again.updates))
        order = [op for op in recompute_h_after_split(p) if isinstance(op, Point)]
        produced = list(p.points("h"))
        self.assertEqual(order[:len(produced)], produced)

        def strict():  # The same order emitted under False, so the split stores h.
            return emit_moves_for_grouped_updates(p, [produced, order[len(produced):]], recomputation=False)

        stored = replay(p, inputs, 6, strict())  # The default rule still runs it.
        self.assertEqual((stored.reads, stored.writes), (22, 6))
        with self.assertRaisesRegex(ValueError, "out-of-order or repeated update"):
            replay(p, inputs, 6, strict(), False)

    def test_six_word_witness_stays_at_fourteen_under_the_default_rule(self):
        p = fusion(2, 2, 2)
        inputs, expected = fusion_reference(2, 2, 2)
        run = replay(p, inputs, 6, emit_moves_for_grouped_updates(p, [TINY_WITNESS]))
        self.assertEqual((run.outputs, run.reads, run.writes, run.peak, run.updates), ({"y": expected}, 12, 2, 6, 12))
