import unittest

from gemm.model import Gemm, Move, Update, Word
from gemm.replay import Replay, replay


class DotProductTest(unittest.TestCase):
    a0, a1 = Word("A", 0, 0), Word("A", 0, 1)
    b0, b1 = Word("B", 0, 0), Word("B", 1, 0)
    c = Word("C", 0, 0)
    trace = (
        Move("load", a0), Move("load", b0), Update(0, 0, 0),
        Move("drop", a0), Move("drop", b0),
        Move("load", a1), Move("load", b1), Update(0, 0, 1), Move("store", c),
    )

    def run_trace(self, trace, capacity=3):
        return replay(Gemm(1, 1, 2), [[2, -3]], [[4], [5]], capacity, trace)

    def test_dot(self):
        self.assertEqual(self.run_trace(self.trace), Replay([[-7]], 4, 1, 3))

    def test_distinct_accumulator(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.run_trace(self.trace, 2)

    def test_evicted_input(self):
        with self.assertRaisesRegex(ValueError, "nonresident operand"):
            self.run_trace((*self.trace[:2], Move("drop", self.a0), *self.trace[2:]))

    def test_reversed_reduction(self):
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            self.run_trace((*self.trace[:2], Update(0, 0, 1)))

    def test_partial_spill(self):
        spill = (Move("store", self.c), Move("drop", self.c), Move("load", self.c))
        trace = (*self.trace[:5], *spill, *self.trace[5:])
        self.assertEqual(self.run_trace(trace), Replay([[-7]], 5, 2, 3))
        with self.assertRaisesRegex(ValueError, "unstored output"):
            self.run_trace(trace[:-1])  # The stored partial sum is stale.
