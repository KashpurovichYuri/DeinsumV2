import unittest
from itertools import product

from gemm.exact import compulsory_trace, legal_orders, live_counts, search_threshold
from gemm.model import Gemm, Update
from gemm.replay import Replay, replay


class ExactThresholdTest(unittest.TestCase):
    def test_all_interleavings(self):
        orders = set(legal_orders(Gemm(2, 2, 2)))
        self.assertEqual(len(orders), 2520)
        for order in orders:
            for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
                self.assertEqual([p.k for p in order if (p.i, p.j) == (i, j)], [0, 1])

    def test_threshold_and_witness(self):
        program = Gemm(2, 2, 2)
        result = search_threshold(program)
        self.assertEqual(result.capacity, 6)
        self.assertEqual(sum(result.histogram.values()), 2520)
        self.assertEqual(max(live_counts(result.order)), 6)
        args = program, [[1, 2], [3, 4]], [[5, 6], [7, 8]]
        trace = tuple(compulsory_trace(result.order))
        self.assertEqual(replay(*args, 6, trace), Replay([[19, 22], [43, 50]], 8, 4, 6))
        with self.assertRaisesRegex(ValueError, "capacity"):
            replay(*args, 5, trace)

    def test_hand_order_in_note(self):
        order = tuple(Update(*point) for point in product(range(2), repeat=3))
        self.assertEqual(live_counts(order), (3, 5, 6, 6, 6, 6, 5, 3))
        result = replay(Gemm(2, 2, 2), [[1, 2], [3, 4]], [[5, 6], [7, 8]], 6, compulsory_trace(order))
        self.assertEqual(result, Replay([[19, 22], [43, 50]], 8, 4, 6))
