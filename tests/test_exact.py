"""Check minimum-capacity witnesses and inclusive lifetimes by replay, and the threshold under permission."""

import unittest

from deinsum import (
    Access, Move, Program, Replay, Statement, Word, each_intermediate_feeds_one_consumer,
    emit_moves_for_grouped_updates, gemm, live_counts, min_capacity_at_compulsory_traffic, replay,
)

# Each x[j,k] is read by y and by q, and no step of q can precede the first creation of zz, which needs y complete.
shared_product = Program(
    {"j": 4, "k": 2},
    [
        Statement(Access("v", "j"), Access("w", "k"), Access("x", "jk"), ""),
        Statement(Access("x", "jk"), Access("c", "jk"), Access("y", ""), "jk"),
        Statement(Access("y", ""), Access("E", "jk"), Access("zz", "jk"), ""),
        Statement(Access("x", "jk"), Access("zz", "jk"), Access("q", ""), "jk"),
    ],
    outputs=("y", "q"),
)


def shared_product_trace(program):
    """Drop each x after y reads it and make it again for q from v and w, which stay resident."""
    cells = [(j, k) for j in range(4) for k in range(2)]
    trace = [Move("load", Word("v", (j,))) for j in range(4)] + [Move("load", Word("w", (k,))) for k in range(2)]
    for j, k in cells:  # The first pass of every x: y consumes it at once.
        trace += [program.point("x", j=j, k=k), Move("load", Word("c", (j, k))), program.point("y", j=j, k=k),
                  Move("drop", Word("x", (j, k))), Move("drop", Word("c", (j, k)))]
    for j, k in cells:  # The second pass: zz is read once and never stored.
        trace += [Move("load", Word("E", (j, k))), program.point("zz", j=j, k=k), Move("drop", Word("E", (j, k))),
                  program.point("x", j=j, k=k), program.point("q", j=j, k=k), Move("drop", Word("zz", (j, k))),
                  Move("drop", Word("x", (j, k)))]
    trace += [Move(action, Word(name, ())) for name in ("y", "q") for action in ("store", "drop")]
    return trace + [Move("drop", Word("v", (j,))) for j in range(4)] + [Move("drop", Word("w", (k,))) for k in range(2)]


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
                self.assertEqual(replay(p, data, 6, trace), Replay({"C": [[19, 22], [43, 50]]}, 8, 4, 6, 8))
                with self.assertRaisesRegex(ValueError, "capacity"):
                    replay(p, data, 5, trace)

    def test_hand_order_in_note_has_inclusive_lifetimes(self):
        order = tuple(self.program.points("C"))
        self.assertEqual(live_counts(self.program, order), (3, 5, 6, 6, 6, 6, 5, 3))
        trace = emit_moves_for_grouped_updates(self.program, [order])
        self.assertEqual(replay(self.program, self.inputs, 6, trace), Replay({"C": [[19, 22], [43, 50]]}, 8, 4, 6, 8))


class ThresholdUnderPermissionTest(unittest.TestCase):
    def test_permission_lowers_the_threshold_when_a_word_feeds_two_consumers(self):
        data = {"v": [2, 3, 5, 7], "w": [11, 13], "c": [[(j + 1) * (k + 2) for k in range(2)] for j in range(4)],
                "E": [[(j + 3) - k for k in range(2)] for j in range(4)]}
        self.assertFalse(each_intermediate_feeds_one_consumer(shared_product))
        strict = min_capacity_at_compulsory_traffic(shared_product)
        self.assertEqual((strict.capacity, shared_product.compulsory), (11, 24))
        trace = shared_product_trace(shared_product)
        for rule in (True, {"x": True}):  # y and q by direct summation; the 32 prescribed updates and eight more.
            run = replay(shared_product, data, 10, trace, rule)
            self.assertEqual(run, Replay({"y": 3111, "q": 5658909}, 22, 2, 10, 40))
        with self.assertRaisesRegex(ValueError, "unsaved live"):  # The same trace needs permission.
            replay(shared_product, data, 12, trace, False)
