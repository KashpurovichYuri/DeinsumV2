"""An address permutation must change the trace labels, but not its I/O cost."""

import unittest

from gemm.exact import search_threshold
from gemm.model import Access, Gemm, GemmStatement, Move, Tensor, Update, Word
from gemm.replay import Replay, replay
from gemm.soap import phase_bound, tiled_trace


TRANSPOSED = GemmStatement(right=Access("T", "jk"))


def transpose_moves(trace):
    """Independent address bijection between the two stated test problems."""
    for op in trace:
        if isinstance(op, Move) and op.word.array == "B":
            yield Move(op.action, Word("T", op.word.col, op.word.row))
        else:
            yield op


class IndexedReplayTests(unittest.TestCase):
    # Unequal extents and nonconstant data expose role and orientation mistakes.
    a = [[1, 2, 0, -1, 3], [4, 0, -2, 1, 5]]
    b = [[2, -1, 3], [3, 4, 0], [0, 2, 1], [4, -3, 5], [1, 5, -2]]

    def test_shapes_projection_and_point(self):
        p = Gemm(2, 3, 5, TRANSPOSED)
        self.assertEqual(p.tensors, (Tensor("A", (2, 5)), Tensor("T", (3, 5)), Tensor("C", (2, 3))))
        projections = [set(), set(), set()]
        for update in p.points():
            for addresses, word in zip(projections, p.statement.words(update)):
                addresses.add(word)
        self.assertEqual([len(group) for group in projections], [10, 15, 6])
        self.assertEqual(p.statement.words(Update(1, 2, 4)), (("A", 1, 4), ("T", 2, 4), ("C", 1, 2)))

    def test_tiled_replay_and_bound(self):
        reference = [[sum(x * y for x, y in zip(row, col)) for col in zip(*self.b)] for row in self.a]
        expected = Replay(reference, reads=35, writes=6, peak=8)
        normal, transposed = Gemm(2, 3, 5), Gemm(2, 3, 5, TRANSPOSED)
        trace = tuple(tiled_trace(normal, 2))
        other = tuple(tiled_trace(transposed, 2))
        self.assertEqual(tuple(transpose_moves(trace)), other)
        self.assertEqual(replay(normal, self.a, self.b, 8, trace), expected)
        self.assertEqual(replay(transposed, self.a, list(zip(*self.b)), 8, other), expected)
        with self.assertRaisesRegex(ValueError, "wrong shape for T"):
            replay(transposed, self.a, self.b, 8, other)
        with self.assertRaisesRegex(ValueError, "invalid load"):
            replay(transposed, self.a, list(zip(*self.b)), 8, trace)
        self.assertEqual(phase_bound(normal, 8), phase_bound(transposed, 8))

    def test_no_special_operand_names_or_orientations(self):
        stmt = GemmStatement(Access("U", "ki"), Access("V", "jk"), Access("R", "ji"))
        p = Gemm(2, 3, 5, stmt)
        result = replay(p, list(zip(*self.a)), list(zip(*self.b)), 8, tiled_trace(p, 2))
        standard = Gemm(2, 3, 5)
        self.assertEqual(result, replay(standard, self.a, self.b, 8, tiled_trace(standard, 2)))

    def test_threshold_returns_witness_in_its_own_statement(self):
        normal, transposed = Gemm(2, 2, 2), Gemm(2, 2, 2, TRANSPOSED)
        first, second = search_threshold(normal), search_threshold(transposed)
        self.assertEqual(first.histogram, {6: 400, 7: 1544, 8: 504, 9: 72})
        self.assertEqual(second.histogram, first.histogram)
        self.assertEqual((first.capacity, second.capacity), (6, 6))
        self.assertEqual(tuple(transpose_moves(first.trace())), tuple(second.trace()))
        a, b = [[1, 2], [3, 4]], [[5, 6], [7, 8]]
        expected = Replay([[19, 22], [43, 50]], 8, 4, 6)
        self.assertEqual(replay(normal, a, b, 6, first.trace()), expected)
        self.assertEqual(replay(transposed, a, list(zip(*b)), 6, second.trace()), expected)

    def test_unsupported_statement_rejected_before_analysis(self):
        for access in (Access("A", "kj"), Access("T", "kk"), Access("T", "ij")):
            with self.subTest(access=access), self.assertRaises(ValueError):
                GemmStatement(right=access)
