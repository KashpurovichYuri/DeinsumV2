"""Compare fusion orders by numerical result, intermediate transfers and peak storage."""

import unittest

from deinsum import (
    consume_each_h, emit_moves_for_grouped_updates, fusion, min_capacity_at_compulsory_traffic,
    replay, schedule_in_statement_order,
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
