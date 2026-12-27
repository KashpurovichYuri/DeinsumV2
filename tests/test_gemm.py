"""Check GEMM schedules against explicit transfer counts and independent matrix products."""

from collections import Counter
from math import factorial
import unittest

from deinsum import (
    Access, Move, Program, Replay, Statement, Word, emit_moves_for_grouped_updates, gemm, legal_orders, peak_histogram, replay,
    tile_gemm_output,
)


def transpose_right_moves(trace):
    """Relabel the right operand's addresses; a supplied transpose costs no moves."""
    for op in trace:
        if isinstance(op, Move) and op.word.array == "B":
            yield Move(op.action, Word("T", op.word.indices[::-1]))
        else:
            yield op


class GemmTests(unittest.TestCase):
    a = [[1, 2, 0, -1, 3], [4, 0, -2, 1, 5]]
    b = [[2, -1, 3], [3, 4, 0], [0, 2, 1], [4, -3, 5], [1, 5, -2]]
    right = Access("T", "jk")

    def test_supplied_transpose_relabels_each_tile_load_without_changing_traffic(self):
        reference = [[sum(x*y for x, y in zip(row, col)) for col in zip(*self.b)] for row in self.a]
        expected = Replay({"C": reference}, reads=35, writes=6, peak=8, updates=30)
        normal, transposed = gemm(2, 3, 5), gemm(2, 3, 5, right=self.right)
        self.assertEqual(transposed.tensors["T"].shape, (3, 5))
        trace, other = tuple(tile_gemm_output(normal, 2)), tuple(tile_gemm_output(transposed, 2))
        self.assertEqual(tuple(transpose_right_moves(trace)), other)
        self.assertEqual(replay(normal, {"A": self.a, "B": self.b}, 8, trace), expected)
        self.assertEqual(replay(transposed, {"A": self.a, "T": list(zip(*self.b))}, 8, other), expected)
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            replay(transposed, {"A": self.a, "T": self.b}, 8, other)
        with self.assertRaisesRegex(ValueError, "out-of-range word"):
            replay(transposed, {"A": self.a, "T": list(zip(*self.b))}, 8, trace)

    def test_renamed_output_is_returned_in_its_declared_ji_orientation(self):
        p = gemm(2, 3, 5, left=Access("U", "ki"), right=Access("V", "jk"), output=Access("R", "ji"))
        reference = [[sum(x*y for x, y in zip(row, col)) for row in self.a] for col in zip(*self.b)]
        data = {"U": list(zip(*self.a)), "V": list(zip(*self.b))}
        self.assertEqual(replay(p, data, 8, tile_gemm_output(p, 2)), Replay({"R": reference}, 35, 6, 8, 30))

    def test_tile_width_controls_reloads_and_the_last_tile_uses_only_remaining_rows(self):
        left = [[1, 2], [3, 4], [-1, 0]]
        product = [[19, 22], [43, 50], [-5, -6]]
        for rows, width, capacity, reads in [(2, 1, 3, 16), (2, 2, 8, 8), (3, 2, 8, 14)]:
            p = gemm(rows, 2, 2)
            data = {"A": left[:rows], "B": [[5, 6], [7, 8]]}
            with self.subTest(rows=rows, tile_width=width):
                result = replay(p, data, capacity, tile_gemm_output(p, width))
                self.assertEqual(result, Replay({"C": product[:rows]}, reads, 2 * rows, capacity, 4 * rows))

    def test_unsupported_gemm_maps_are_rejected_before_analysis(self):
        for right in (Access("A", "kj"), Access("T", "kk"), Access("T", "ij")):
            with self.subTest(right=right), self.assertRaises(ValueError):
                gemm(2, 3, 5, right=right)

    def test_the_tiler_refuses_a_shifted_or_functional_look_alike_of_gemm(self):
        # The hand tiler was written for two unshifted operands accumulated in order: a shifted operand or a function
        # makes a look-alike it refuses by name, before any move is emitted.
        shifted = Statement(Access("A", "ik"), Access("B", "kj", offsets=(1, 0)), Access("C", "ij"), "k")
        functional = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), reduction="k",
                               function=lambda a, b, previous: previous + a * b)
        for statement, shapes in ((shifted, {"B": (6, 3)}), (functional, None)):
            p = Program({"i": 2, "j": 3, "k": 5}, [statement], ("C",), shapes=shapes)
            with self.subTest(statement=statement.operands), self.assertRaisesRegex(ValueError, "no offsets and no function"):
                list(tile_gemm_output(p, 2))

    def test_replaying_all_tiny_orders_reproduces_the_lifetime_histogram(self):
        for right, values in [(Access("B", "kj"), [[5, 6], [7, 8]]), (self.right, [[5, 7], [6, 8]])]:
            p = gemm(2, 2, 2, right=right)
            inputs = {"A": [[1, 2], [3, 4]], right.name: values}
            observed = Counter()
            orders = list(legal_orders(p))
            # Four independent two-step chains have 8!/2**4 interleavings; distinct legal orders can be no more.
            self.assertEqual(len(set(orders)), factorial(8) // 2**4)
            for order in orders:
                for ij in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    self.assertEqual([point.indices[2] for point in order if point.indices[:2] == ij], [0, 1])
                trace = emit_moves_for_grouped_updates(p, [order])
                run = replay(p, inputs, capacity=12, trace=trace)
                self.assertEqual((run.outputs, run.reads, run.writes), ({"C": [[19, 22], [43, 50]]}, 8, 4))
                observed[run.peak] += 1
            self.assertEqual(observed, {6: 400, 7: 1544, 8: 504, 9: 72})
            self.assertEqual(peak_histogram(p), observed)
