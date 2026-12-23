"""Check exact work caps from fractional covers against integer powers."""

from fractions import Fraction
from math import floor, isqrt
import unittest

from deinsum import Access, WorkCap, mttkrp, uncovered_axes


def floor_of_fused(budget):
    """Return the largest integer y with 3125·y³ ≤ 4·budget⁵, by bisection on integers."""
    low, high = 0, budget * budget + 1
    while low < high:
        middle = (low + high + 1) // 2
        if 3125 * middle**3 <= 4 * budget**5:
            low = middle
        else:
            high = middle - 1
    return low


class WorkCapTests(unittest.TestCase):
    fused = WorkCap.from_weights((Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))
    pair = WorkCap.from_weights((Fraction(1, 2),) * 3)

    def test_floors_are_exact_where_floating_point_is_not(self):
        self.assertEqual((self.fused.floor(20), 3125 * 16**3 == 4 * 20**5, 3125 * 17**3 > 4 * 20**5), (16, True, True))
        self.assertEqual(floor((4 * 20**5 / 3125) ** (1 / 3)), 15)  # The control that the exact floor corrects.
        self.assertEqual((self.fused.floor(19), self.pair.floor(19), self.pair.floor(20)), (14, 15, 17))

    def test_every_floor_matches_integer_powers(self):
        for budget in range(0, 700):
            with self.subTest(budget=budget):
                self.assertEqual((self.fused.floor(budget), self.pair.floor(budget)),
                                 (floor_of_fused(budget), isqrt(budget**3 // 27)))

    def test_exponent_decides_whether_a_budget_exists(self):
        # The fused cap has chi(X) = (2X/5)^(2/3)(X/5) and the pair cap chi(X) = (X/3)^(3/2).
        budgets = [cap.continuous_budget(8) for cap in (self.fused, self.pair, WorkCap.from_weights((1, 1)), WorkCap.from_weights((1, 0)))]
        self.assertEqual(budgets, [Fraction(20), Fraction(24), Fraction(16), None])
        # With S=0 the infimum of chi(X)/X is approached as X tends to zero.
        self.assertIsNone(self.pair.continuous_budget(0))
        self.assertEqual(self.pair.intensity(0), (0, 0))
        self.assertEqual([cap.exponent for cap in (self.fused, self.pair, WorkCap.from_weights((1, 0)))],
                         [Fraction(5, 3), Fraction(3, 2), Fraction(1)])

    def test_weights_are_exact_and_not_negative(self):
        for weights in [(0.5, 0.5), (Fraction(-1, 2), Fraction(3, 2)), (), (True, False), (0, 0)]:  # All zero covers no axis.
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                WorkCap.from_weights(weights)

    def test_cap_bounds_but_is_not_attained_when_a_zero_weight_term_does_not_fit(self):
        # The most i*j with i*j + i + j <= 8 and i, j >= 1 is the request of fusion's second statement (note 4,
        # Theorem 2). The cover (1, 0, 0) gives the cap X, but i and j receive no share: the lengths 2 and 2
        # that fit beside i*j reach four, not eight.
        cap = WorkCap.from_weights((1, 0, 0))
        largest = max(i * j for i in range(1, 9) for j in range(1, 9) if i * j + i + j <= 8)
        self.assertEqual((cap.exponent, cap.floor(8), largest), (Fraction(1), 8, 4))

    def test_cover_is_checked_against_the_projected_axes(self):
        x, u = mttkrp(2, 2, 2, 2).statements.values()
        factors = (u.left, x.left, x.right, u.output)
        self.assertEqual(uncovered_axes("ijkl", factors, (Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))), "")
        self.assertEqual(uncovered_axes("ijkl", factors, (Fraction(1, 2),) * 4), "")
        self.assertEqual(uncovered_axes("ijkl", factors[:2], (Fraction(1, 2), Fraction(1, 2))), "ikl")
        self.assertEqual(uncovered_axes("ijkl", (Access("t", "ijk"),), (1,)), "l")
        with self.assertRaises(ValueError):
            uncovered_axes("ijkl", factors, (Fraction(1, 2),) * 3)
