"""Check minimum-capacity witnesses and inclusive lifetimes by replay."""

import unittest

from deinsum import Access, Replay, emit_moves_for_grouped_updates, gemm, min_capacity_at_compulsory_traffic, replay
from deinsum.exact import live_counts


class ExactThresholdTest(unittest.TestCase):
    program = gemm(2, 2, 2)
    inputs = {"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]}

    def test_threshold_order_for_either_operand_layout_replays_at_six_words(self):
        for right, values in [(Access("B", "kj"), self.inputs["B"]), (Access("T", "jk"), [[5, 7], [6, 8]])]:
            with self.subTest(right=right):
                p = gemm(2, 2, 2, right=right)
                data = {"A": self.inputs["A"], right.name: values}
                result = min_capacity_at_compulsory_traffic(p)
                self.assertEqual((result.capacity, result.legal_orders), (6, 2520))
                trace = tuple(emit_moves_for_grouped_updates(p, [result.order]))
                self.assertEqual(replay(p, data, 6, trace), Replay({"C": [[19, 22], [43, 50]]}, 8, 4, 6))
                with self.assertRaisesRegex(ValueError, "capacity"):
                    replay(p, data, 5, trace)

    def test_hand_order_in_note_has_inclusive_lifetimes(self):
        order = tuple(self.program.points("C"))
        self.assertEqual(live_counts(self.program, order), (3, 5, 6, 6, 6, 6, 5, 3))
        trace = emit_moves_for_grouped_updates(self.program, [order])
        self.assertEqual(replay(self.program, self.inputs, 6, trace), Replay({"C": [[19, 22], [43, 50]]}, 8, 4, 6))
