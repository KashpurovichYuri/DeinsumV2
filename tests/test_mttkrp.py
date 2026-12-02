"""Verify the fixed Fig. 4 path against a direct contraction, not its access maps."""

from itertools import chain
from math import ceil
import unittest

from contractions.exact import search_threshold
from contractions.model import Move, Point, Word
from contractions.mttkrp import mttkrp, producer_first, rank_slabs
from contractions.replay import replay
from contractions.schedules import choose_parameter, ordered_trace


def example(I, J, K, L):
    t = [[[5*i - 3*j + k for k in range(K)] for j in range(J)] for i in range(I)]
    v = [[j - 2*l + 1 for l in range(L)] for j in range(J)]
    w = [[2*k + l - 3 for l in range(L)] for k in range(K)]
    u = [[sum(t[i][j][k] * v[j][l] * w[k][l] for j in range(J) for k in range(K))
          for l in range(L)] for i in range(I)]
    return {"t": t, "v": v, "w": w}, {"u": u}


class MttkrpTest(unittest.TestCase):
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
            separate = replay(p, data, capacity, producer_first(p, materialize=True))
            self.assertEqual(separate.outputs, expected)
            self.assertEqual(separate.reads + separate.writes, p.compulsory + 2*J*K*L)
            for b in range(1, L+1):
                run = replay(p, data, capacity, rank_slabs(p, b))
                self.assertEqual(run.outputs, expected)
                self.assertEqual((run.reads, run.writes), (J*L + K*L + ceil(L/b)*I*J*K, I*L))

    def test_do_not_drop_product_after_only_one_consumer(self):
        p = mttkrp(2, 2, 2, 2)
        data, _ = example(2, 2, 2, 2)
        trace = list(rank_slabs(p, 2))
        end = trace.index(Point("u", (0, 0, 0, 0))) + 1
        with self.assertRaisesRegex(ValueError, "unsaved live"):
            replay(p, data, 12, [*trace[:end], Move("drop", Word("x", (0, 0, 0)))])

    def test_exact_threshold_and_fixed_witness(self):
        p = mttkrp(2, 2, 2, 2)
        data, expected = example(2, 2, 2, 2)
        result = search_threshold(p)
        self.assertEqual((result.capacity, result.legal_orders), (11, 619518072549376))
        for trace in [ordered_trace(p, [result.order]), producer_first(p, materialize=False)]:
            run = replay(p, data, 11, trace)
            self.assertEqual((run.outputs, run.reads, run.writes, run.peak), (expected, 16, 4, 11))
        run = replay(p, data, 10, producer_first(p, materialize=True))
        self.assertEqual((run.reads, run.writes, run.peak), (24, 12, 10))

    def test_family_optimum_and_feasibility(self):
        p = mttkrp(2, 2, 2, 2)
        data, _ = example(2, 2, 2, 2)
        def widths():
            return [(b, rank_slabs(p, b)) for b in (1, 2)]

        self.assertIsNone(choose_parameter(p, data, 5, widths()))
        for s, expected in [(6, (1, 28, 6)), (11, (1, 28, 6)), (12, (2, 20, 12))]:
            b, run = choose_parameter(p, data, s, widths())
            self.assertEqual((b, run.reads + run.writes, run.peak), expected)
        # A bad trace is not silently discarded as a memory-infeasible candidate.
        bad = chain(rank_slabs(p, 2), [Move("load", Word("unknown", ()))])
        with self.assertRaisesRegex(ValueError, "invalid load"):
            choose_parameter(p, data, 5, [("bad", bad)])
