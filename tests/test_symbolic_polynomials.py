"""Check public exact polynomial data and equality independent of the analyzer."""

from fractions import Fraction
import unittest

from deinsum import Polynomial


class PolynomialTests(unittest.TestCase):
    def test_collect_exact_coefficients_and_evaluate_polynomial(self):
        n = Polynomial.monomial(("N",))
        exact = n * (n + Polynomial.monomial()) * Polynomial.monomial(coefficient=Fraction(1, 2))
        self.assertEqual(str(exact), "1/2*N^2 + 1/2*N")
        self.assertEqual(exact.evaluate({"N": 7}), 28)
        self.assertEqual(exact.leading, Polynomial.monomial(("N", "N"), Fraction(1, 2)))
        self.assertEqual(Polynomial(exact.terms + exact.terms), exact + exact)

    def test_refuse_inexact_coefficients_and_nonintegral_or_negative_powers(self):
        with self.assertRaisesRegex(ValueError, "exact rationals"):
            Polynomial((((("n", 1),), 0.2),))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            Polynomial((((("n", -1),), Fraction(1)),))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            Polynomial((((("n", Fraction(1, 2)),), Fraction(1)),))
