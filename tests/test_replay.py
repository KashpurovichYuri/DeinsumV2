"""Check residence, ordered value flow and final stores through replay."""

from dataclasses import replace
import unittest

from deinsum import Access, Move, Point, Program, Replay, Word, emit_moves_for_grouped_updates, fusion, gemm, replay


class DotProductTest(unittest.TestCase):
    a0, a1 = Word("A", (0, 0)), Word("A", (0, 1))
    b0, b1 = Word("B", (0, 0)), Word("B", (1, 0))
    c = Word("C", (0, 0))
    trace = (
        Move("load", a0), Move("load", b0), Point("C", (0, 0, 0)),
        Move("drop", a0), Move("drop", b0),
        Move("load", a1), Move("load", b1), Point("C", (0, 0, 1)), Move("store", c),
    )

    def run_trace(self, trace, capacity=3):
        """Run the same signed input against a supplied sequence of moves."""
        return replay(gemm(1, 1, 2), {"A": [[2, -3]], "B": [[4], [5]]}, capacity, trace)

    def test_first_update_creates_a_free_zero_and_final_store_is_charged(self):
        self.assertEqual(self.run_trace(self.trace), Replay({"C": [[-7]]}, 4, 1, 3))

    def test_boolean_and_float_indices_do_not_alias_integer_addresses(self):
        for indices in [(False, 0), (0, 0.0)]:
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "out-of-range word"):
                self.run_trace((Move("load", Word("A", indices)), *self.trace[1:]))

    def test_two_slots_cannot_hold_both_operands_and_the_accumulator(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.run_trace(self.trace, 2)

    def test_update_rejects_an_evicted_operand(self):
        with self.assertRaisesRegex(ValueError, "nonresident operand"):
            self.run_trace((*self.trace[:2], Move("drop", self.a0), *self.trace[2:]))

    def test_second_reduction_step_cannot_run_first(self):
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            self.run_trace((*self.trace[:2], Point("C", (0, 0, 1))))

    def test_reloaded_partial_sum_needs_a_new_store_after_the_last_update(self):
        spill = (Move("store", self.c), Move("drop", self.c), Move("load", self.c))
        trace = (*self.trace[:5], *spill, *self.trace[5:])
        self.assertEqual(self.run_trace(trace), Replay({"C": [[-7]]}, 5, 2, 3))
        with self.assertRaisesRegex(ValueError, "unstored output"):
            self.run_trace(trace[:-1])  # The stored partial sum is stale.


class IntermediateReplayTests(unittest.TestCase):
    def test_partial_intermediate_can_be_spilled_but_not_consumed_or_discarded(self):
        p = fusion(1, 1, 2)
        data = {"T": [[[1, 3]]], "v": [2, -1], "w": [3]}
        order = [*p.points("h"), *p.points("y")]
        trace = list(emit_moves_for_grouped_updates(p, [order]))
        first = trace[:trace.index(order[0]) + 1]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, data, 5, [*first, Move("load", Word("w", (0,))), order[-1]])
        for point in order[:-1]:
            before_consumer = trace[:trace.index(point) + 1]
            with self.assertRaisesRegex(ValueError, "unsaved live"):
                replay(p, data, 5, [*before_consumer, Move("drop", Word("h", (0, 0)))])
        split = emit_moves_for_grouped_updates(p, [[order[0]], order[1:]])
        self.assertEqual(replay(p, data, 5, split).outputs, {"y": [-3]})

    def test_produced_tensor_can_be_required_as_output_and_feed_two_statements(self):
        basic = fusion(1, 1, 1)
        h, y = basic.statements.values()
        z = replace(y, output=Access("z", "i"))
        p = Program(basic.extents, [h, y, z], outputs=("h", "y", "z"))
        data = {"T": [[[1]]], "v": [2], "w": [3]}
        order = [point for name in p.statements for point in p.points(name)]
        trace = list(emit_moves_for_grouped_updates(p, [order]))
        self.assertEqual(replay(p, data, 5, trace).outputs, {"h": [[2]], "y": [6], "z": [6]})
        internal = Program(p.extents, [h, y, z], outputs=("y", "z"))
        stop = trace.index(order[1]) + 1
        with self.assertRaisesRegex(ValueError, "unsaved live"):
            replay(internal, data, 5, [*trace[:stop], Move("drop", Word("h", (0, 0)))])
