"""Compare analytic phase bounds against replayed costs, which need not attain them."""

import unittest

from deinsum import (
    Access, Program, Statement, emit_moves_for_grouped_updates, fusion, gemm,
    min_capacity_at_compulsory_traffic, mttkrp, replay, three_projection_bound, tile_gemm_output,
)


class ProjectionBudgetTests(unittest.TestCase):
    def test_tiny_gemm_bound_stays_at_the_compulsory_floor(self):
        program = gemm(2, 2, 2)
        for capacity in range(3, 9):
            self.assertEqual(three_projection_bound(program, "C", capacity), 12)

    def test_bound_does_not_exceed_replayed_traffic_at_the_exact_threshold(self):
        matrix = [[1, 2], [3, 4]]
        tensor = [matrix, matrix]
        for p, statement, data in [
            (gemm(2, 2, 2), "C", {"A": matrix, "B": matrix}),
            (fusion(2, 2, 2), "y", {"T": tensor, "v": [1, 2], "w": [3, 4]}),
            (mttkrp(2, 2, 2, 2), "u", {"t": tensor, "v": matrix, "w": matrix}),
        ]:
            with self.subTest(statement=statement):
                threshold = min_capacity_at_compulsory_traffic(p)
                trace = emit_moves_for_grouped_updates(p, [threshold.order])
                run = replay(p, data, threshold.capacity, trace)
                self.assertLessEqual(three_projection_bound(p, statement, threshold.capacity), run.traffic)

    def test_eight_by_eight_bound_is_stronger_than_compulsory_but_below_tile_cost(self):
        matrix = [[1] * 8 for _ in range(8)]
        for right in [Access("B", "kj"), Access("T", "jk")]:
            p = gemm(8, 8, 8, right=right)
            with self.subTest(right=right):
                result = replay(p, {"A": matrix, right.name: matrix}, 8, tile_gemm_output(p, 2))
                self.assertEqual((result.reads, result.writes, result.peak), (512, 64, 8))
                self.assertEqual((p.compulsory, three_projection_bound(p, "C", 8), result.traffic), (192, 368, 576))

    def test_same_cover_for_mttkrp_subtracts_the_512_product_creation_marks(self):
        program = mttkrp(8, 8, 8, 8)
        self.assertEqual(three_projection_bound(program, "u", 8, budget=20), 240 * 12 - 512)
        self.assertEqual(three_projection_bound(program, "u", 8), 186 * 16 - 512)

    def test_three_projection_formula_rejects_an_uncovered_reduction_axis(self):
        program = Program({"r": 3}, [Statement(Access("a", "r"), Access("b", ""), Access("s", ""), "r")], ["s"])
        with self.assertRaisesRegex(ValueError, "projections"):
            three_projection_bound(program, "s", 3)

    def test_unknown_statement_is_named_before_any_bound_is_formed(self):
        with self.assertRaisesRegex(ValueError, "unknown statement 'c'; the program declares \\('C',\\)"):
            three_projection_bound(gemm(2, 2, 2), "c", 8)
