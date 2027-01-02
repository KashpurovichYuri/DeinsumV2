"""Check the solver seam through the public cover operation: a proposer answers, the exact check admits or refuses."""

from fractions import Fraction
import sys
import unittest
from unittest import mock

from deinsum import WorkCap, analyze_io, cover_family, cover_proposer, gemm, optimal_cover, tile_constants

GEMM = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
# ab + cd + ac + bd for work abcd: two optimal vertices with zero weights and their all-positive midpoint.
FOUR_TERMS = ((1, 1, 0, 0), (0, 0, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1))
# MTTKRP's fused group charges t[i,j,k], u[i,l], v[j,l] and w[k,l], not the local product x.
FUSED = ((1, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1))
# A dot product a[k] b[k] over k: the least cover needs one operand and the result alone, so the exponent is one.
DOT = ((1,), (1,), (0,))


class Skewed:
    """Answer a cover of optimal weight with tile lengths whose work grows too slowly."""

    name = "skewed"

    def propose(self, incidence, powers):
        """Return half weights and third exponents."""
        return [Fraction(1, 2)] * len(incidence), [Fraction(1, 3)] * len(powers)


class Uncovered:
    """Answer tile lengths of the right growth but weights that leave every axis below one."""

    name = "uncovered"

    def propose(self, incidence, powers):
        """Return a third on each access and half exponents."""
        return [Fraction(1, 3)] * len(incidence), [Fraction(1, 2)] * len(powers)


class CoverOperationTests(unittest.TestCase):
    def test_the_four_term_control_certifies_exponent_two_and_the_cap_over_sixteen(self):
        cover = optimal_cover(FOUR_TERMS)
        self.assertEqual((cover.weights, cover.exponent, cover.lengths, cover.optimal, cover.proposer),
                         ((Fraction(1, 2),) * 4, Fraction(2), (Fraction(1, 2),) * 4, True, "vertex enumeration"))
        # The exponent is not the constant: the midpoint's cap is X^2/16 and a vertex's X^2/4.
        self.assertEqual((WorkCap.from_weights(cover.weights).floor(16), WorkCap.from_weights((1, 1, 0, 0)).floor(4)), (16, 4))
        self.assertEqual([tile_constants(cover)[axis] for axis in range(4)], [{2: Fraction(-1)}] * 4)  # v = sqrt(X)/2 each.
        a = b = c = d = 2  # Attained at X = 16: a*b + c*d + a*c + b*d = 16 <= 16 and a*b*c*d = 16.
        self.assertEqual((a * b + c * d + a * c + b * d, a * b * c * d), (16, 16))
        self.assertEqual(WorkCap.from_weights(cover.weights).floor(4), 1)  # At four the tile of side one attains the floor of the cap.

    def test_identical_incidence_columns_do_not_explode_with_rank(self):
        incidence=tuple(tuple(row[a//16] for a in range(48)) for row in GEMM)
        cover=optimal_cover(incidence)
        self.assertEqual(cover.weights,(Fraction(1,2),)*3)
        self.assertEqual(cover.lengths,(Fraction(1,32),)*48)
        self.assertEqual(cover.exponent,Fraction(3,2))
        # Identical incidence with unequal work powers: the strongest
        # constraint dominates and the exponent is lifted only to it.
        weighted=optimal_cover(((1,1),(1,1)),powers=(Fraction(1),Fraction(2)))
        self.assertEqual(weighted.lengths,(Fraction(0),Fraction(2,2)))
        self.assertEqual(weighted.exponent,Fraction(2))

    def test_a_proposer_whose_pair_fails_the_check_is_refused_and_named(self):
        self.assertEqual([cover_proposer(solver)[0] for solver in (None, "vertices", "highs", Skewed())],
                         ["vertex enumeration", "vertex enumeration", "SciPy HiGHS", "skewed"])
        with self.assertRaisesRegex(ValueError, "skewed proposed a pair that fails the exact check.*weights total 2 but the tile's work grows as X\\*\\*4/3"):
            optimal_cover(FOUR_TERMS, solver=Skewed())
        with self.assertRaisesRegex(ValueError, "uncovered proposed a pair that fails the exact check.*leaves axis 0 at weight 2/3, below 1"):
            analyze_io(gemm(3, 3, 3), capacity=3, solver=Uncovered())
        with self.assertRaisesRegex(ValueError, "uncovered proposed a pair"):
            cover_family(GEMM, solver=Uncovered())
        self.assertEqual(optimal_cover(FOUR_TERMS).weights, (Fraction(1, 2),) * 4)  # Nothing was repaired or kept from the refusals.
        for solver in ("unknown", 7, object()):
            with self.subTest(solver=solver), self.assertRaisesRegex(ValueError, "cover proposer"):
                cover_proposer(solver)
        self.assertEqual((optimal_cover(((0,), (0,), (0,))), cover_family(((0,), (0,), (0,)))), (None, ()))

    def test_highs_agrees_with_the_default_on_the_four_controls(self):
        with mock.patch.dict(sys.modules, {"scipy.optimize": None}):
            with self.assertRaisesRegex(ImportError, r"deinsum\[solver\]"):
                optimal_cover(GEMM, solver="highs")
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is not installed; the reproduction's environment has it")
        controls = [("gemm", GEMM), ("dot", DOT), ("four terms", FOUR_TERMS), ("fused", FUSED)]
        default = {name: optimal_cover(incidence) for name, incidence in controls}
        self.assertEqual([cover.exponent for cover in default.values()], [Fraction(3, 2), Fraction(1), Fraction(2), Fraction(5, 3)])
        for name, incidence in controls:
            with self.subTest(control=name):
                highs = optimal_cover(incidence, solver="highs")
                self.assertEqual((highs.exponent, highs.optimal, highs.proposer), (default[name].exponent, True, "SciPy HiGHS"))
        # A unique optimum comes back as is; where the default keeps a midpoint of vertices, HiGHS answers one vertex.
        self.assertEqual(optimal_cover(GEMM, solver="highs").weights, (Fraction(1, 2),) * 3)
        vertex = optimal_cover(FOUR_TERMS, solver="highs")
        self.assertIn(vertex.weights, [(1, 1, 0, 0), (0, 0, 1, 1)])
        self.assertIsNone(tile_constants(vertex))  # The two unweighted projections still need words.


if __name__ == "__main__":
    unittest.main()
