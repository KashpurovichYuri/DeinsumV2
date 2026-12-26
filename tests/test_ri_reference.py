"""Check the dense RI reference: exact index sums against hand-worked values, then NumPy against both."""

import doctest
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import unittest

from benchmarks.ri import reference
from benchmarks.ri.cases import load_case
from benchmarks.ri.reference import Mismatch, first_mismatch, index_sums, numpy_contractions

ROOT = Path(__file__).resolve().parent.parent
INTEGER_FIXTURES = ("unit", "odd", "unequal", "eight", "symmetric")
ROUTES = ("transform", "raw", "TJ", "TK", "exchange", "TJK", "J", "K", "JK", "pair", "iteration", "fock", "full")
try:
    import numpy
except ImportError:
    numpy = None


def load_tests(loader, tests, pattern):
    """Add the reference's docstring examples to discovery, the NumPy one only where NumPy loads."""
    for example in doctest.DocTestFinder().find(reference):
        if example.examples and (numpy is not None or "numpy_contractions" not in example.name):
            tests.addTest(doctest.DocTestCase(example))
    return tests


class IndexSumsTests(unittest.TestCase):
    def test_unit_iteration_matches_the_hand_worked_values(self):
        # With G = -1, D = 2, C = 1 and h = 1: V = D.G = -2, J = G.V = 2, H = C.G = -1, K2 = H.H = 1,
        # then K = K2/2, Y = J - K and F = h + Y. A half-integer K shows the factor of two.
        sums, = index_sums(load_case("unit", "fock"))
        self.assertEqual({name: tensor["values"] for name, tensor in sums.items()}, {
            "V": [-2], "J": [2], "H": [-1], "K2": [1], "K": [Fraction(1, 2)], "Y": [Fraction(3, 2)],
            "F": [Fraction(5, 2)],
        })
        self.assertEqual({name: tensor["axes"] for name, tensor in sums.items()},
                         {"V": "p", "J": "mn", "H": "imp", "K2": "mn", "K": "mn", "Y": "mn", "F": "mn"})

    def test_a_reversed_sign_would_change_every_observable(self):
        # Y = J - K. No integer fixture has J = K, so storing J + K would be seen.
        for fixture in INTEGER_FIXTURES:
            with self.subTest(fixture=fixture):
                sums, = index_sums(load_case(fixture))
                J, K, Y = (sums[name]["values"] for name in "JKY")
                self.assertTrue(any(y != j + k for j, k, y in zip(J, K, Y)))

    def test_a_missing_core_hamiltonian_would_change_every_fock_matrix(self):
        # F = h + Y with a nonzero h. Storing Y alone would be seen.
        for fixture in INTEGER_FIXTURES:
            with self.subTest(fixture=fixture):
                sums, = index_sums(load_case(fixture, "fock"))
                Y, F = sums["Y"]["values"], sums["F"]["values"]
                self.assertTrue(any(f != y for f, y in zip(F, Y)))

    def test_transform_then_iteration_reproduces_the_supplied_G_start(self):
        for fixture in ("odd", "unequal"):
            with self.subTest(fixture=fixture):
                supplied = load_case(fixture)
                transform, first, second = index_sums(load_case(fixture, "full", iterations=2))
                # T gives the supplied integrals, the first iteration the supplied-G result, and the second uses D2, C2.
                self.assertEqual(transform["G"]["values"], supplied["inputs"]["G"]["values"])
                self.assertEqual(first["Y"]["values"], index_sums(supplied)[0]["Y"]["values"])
                self.assertNotEqual(second["Y"]["values"], first["Y"]["values"])

    def test_index_sums_import_neither_numpy_nor_the_package(self):
        # Site packages are disabled, so NumPy and the package cannot load: the exact sums need neither.
        script = (
            "import sys\n"
            "from benchmarks.ri.cases import load_case\n"
            "from benchmarks.ri.reference import index_sums\n"
            "sums, = index_sums(load_case('odd', 'fock'))\n"
            "assert sums['Y']['values'][0] == -179 / 2, sums['Y']['values'][0]\n"
            "assert not [name for name in sys.modules if name.split('.')[0] in ('deinsum', 'numpy', 'scipy')]\n"
        )
        result = subprocess.run([sys.executable, "-EBS", "-c", script], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_index_sums_of_a_split_case_are_the_sums_of_the_whole_problem(self):
        # Slices and placement are not the reference's to execute: the record is the one-rank one.
        for placement in ("supplied", "charged"):
            with self.subTest(placement=placement):
                split = load_case("odd", ranks=3, placement=placement)
                self.assertEqual(index_sums(split), index_sums(load_case("odd")))

    def test_an_equation_this_reference_does_not_hold_is_refused_by_name(self):
        case = load_case("odd")
        case["stages"][0]["path"][0]["inputs"] = ["G"]
        with self.assertRaisesRegex(ValueError, r"no equation in this reference for \('V', \('G',\)\)"):
            index_sums(case)

    def test_the_exchange_as_printed_differs_from_the_shared_factor_only_on_nonsymmetric_data(self):
        # Eqs. 7 and 10 print the second exchange factor with the integral's AO indices exchanged. The
        # contract reads one integral the same way in both factors; the two agree when it is AO-symmetric.
        for route in ("iteration", "raw"):
            for fixture, equal in (("symmetric", True), ("odd", False)):
                with self.subTest(route=route, fixture=fixture):
                    case = load_case(fixture, route)
                    shared, printed = index_sums(case), index_sums(case, exchange="printed")
                    # Nothing before the exchange sum reads the second factor's orientation.
                    before = [name for name in shared[0] if name not in ("K2", "K", "Y")
                              and (route == "iteration" or name in ("Vb", "W", "U"))]
                    self.assertEqual([printed[0][name]["values"] for name in before],
                                     [shared[0][name]["values"] for name in before])
                    self.assertEqual(printed[0]["K2"]["values"] == shared[0]["K2"]["values"], equal)
        # On the nonsymmetric fixture the printed reading gives K2[0,0] = -8 where the shared factor gives 219,
        # and off the diagonal K2[0,1] = -169 and K2[1,0] = 26: which factor comes first is visible.
        printed, shared = index_sums(load_case("odd"), exchange="printed"), index_sums(load_case("odd"))
        self.assertEqual([printed[0]["K2"]["values"][index] for index in (0, 1, 3)],
                         [-8, -169, 26])
        self.assertEqual(shared[0]["K2"]["values"][0], 219)
        with self.assertRaisesRegex(ValueError, "unknown exchange reading 'transposed'"):
            index_sums(load_case("odd"), exchange="transposed")

    def test_raw_routes_agree_with_transformed_when_the_metric_is_the_supplied_X(self):
        # With G = B L and X = L Lᵀ, Eq. 6 gives Eq. 9 and Eq. 7 gives Eq. 10, exactly.
        for fixture in (*INTEGER_FIXTURES, "rounding"):
            with self.subTest(fixture=fixture):
                raw, transformed = index_sums(load_case(fixture, "raw")), index_sums(load_case(fixture))
                self.assertEqual([raw[0][name]["values"] for name in ("J", "K2", "K", "Y")],
                                 [transformed[0][name]["values"] for name in ("J", "K2", "K", "Y")])


class FirstMismatchTests(unittest.TestCase):
    def test_the_first_value_outside_the_declared_tolerance_is_named(self):
        exact = [{"V": {"values": [Fraction(1, 2), Fraction(3, 4)]}, "Y": {"values": [Fraction(-7)]}}]
        same = [{"V": {"values": [0.5, 0.75]}, "Y": {"values": [-7.0]}}]
        self.assertIsNone(first_mismatch(exact, same, {"atol": 0, "rtol": 0}))
        near = [{"V": {"values": [0.5 + 1e-13, 0.75]}, "Y": {"values": [-7.0]}}]
        self.assertEqual(first_mismatch(exact, near, {"atol": 0, "rtol": 0}),
                         Mismatch(stage=0, tensor="V", index=0, expected=Fraction(1, 2), actual=0.5 + 1e-13))
        self.assertIsNone(first_mismatch(exact, near, {"atol": 1e-12, "rtol": 0}))

    def test_the_relative_tolerance_scales_with_the_exact_value(self):
        # |actual - expected| <= atol + rtol |expected|: an error of 4e-12 around 2 passes once atol + rtol|expected|
        # reaches 4e-12.
        exact, actual = [{"K": {"values": [Fraction(2)]}}], [{"K": {"values": [2 + 4e-12]}}]
        self.assertEqual(first_mismatch(exact, actual, {"atol": 1e-12, "rtol": 1e-12}).index, 0)
        self.assertIsNone(first_mismatch(exact, actual, {"atol": 1e-12, "rtol": 2e-12}))

    def test_a_value_exactly_at_the_tolerance_agrees(self):
        # The boundary is inside: an error equal to atol + rtol|expected| is not a mismatch.
        self.assertIsNone(first_mismatch([{"K": {"values": [Fraction(1)]}}], [{"K": {"values": [1.5]}}], {"atol": 0, "rtol": 0.5}))

    def test_the_relative_and_absolute_tolerances_keep_their_roles(self):
        # The relative part scales with the exact value, not with the value under test, and the two are not exchanged.
        self.assertEqual(first_mismatch([{"K": {"values": [Fraction(4)]}}], [{"K": {"values": [4 + 7e-12]}}],
                                        {"atol": 2e-12, "rtol": 1e-12}).index, 0)
        self.assertEqual(first_mismatch([{"K": {"values": [Fraction(1)]}}], [{"K": {"values": [2.5]}}],
                                        {"atol": 0, "rtol": 1}).index, 0)

    def test_a_value_that_is_not_a_finite_number_is_a_mismatch(self):
        # An implementation that produced NaN or infinity has left the tolerance, whatever the exact value.
        exact = [{"V": {"values": [Fraction(1, 2)]}}]
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(first_mismatch(exact, [{"V": {"values": [value]}}], {"atol": 1e-12, "rtol": 1e-12}),
                                 Mismatch(stage=0, tensor="V", index=0, expected=Fraction(1, 2), actual=value))

    def test_a_missing_tensor_or_a_different_length_is_reported_before_any_value(self):
        exact = [{"V": {"values": [Fraction(1, 2), Fraction(3, 4)]}}]
        for given, mismatch in [
            ([{}], Mismatch(stage=0, tensor="V", index=None, expected="derived", actual="not derived")),
            ([{"V": {"values": [0.5]}}], Mismatch(stage=0, tensor="V", index=None, expected=2, actual=1)),
            ([], Mismatch(stage=0, tensor=None, index=None, expected="derived", actual="not derived")),
        ]:
            with self.subTest(given=given):
                self.assertEqual(first_mismatch(exact, given, {"atol": 0, "rtol": 0}), mismatch)


@unittest.skipUnless(numpy is not None, "NumPy is not installed; the generator and the NumPy reference need it")
class NumPyContractionsTests(unittest.TestCase):
    def test_numpy_contractions_agree_with_index_sums_on_every_sequential_case(self):
        compared = set()
        for fixture in (*INTEGER_FIXTURES, "rounding"):
            for route in ROUTES:
                for iterations in ((1, 2) if route in ("full", "raw") else (1,)):
                    with self.subTest(fixture=fixture, route=route, iterations=iterations):
                        case = load_case(fixture, route, iterations=iterations)
                        exact, contracted = index_sums(case), numpy_contractions(case)
                        self.assertIsNone(first_mismatch(exact, contracted, case["arithmetic"]))
                        self.assertEqual([(name, tensor["axes"], tensor["shape"]) for stage in exact for name, tensor in stage.items()],
                                         [(name, tensor["axes"], tensor["shape"]) for stage in contracted for name, tensor in stage.items()])
                        compared.update(name for stage in exact for name in stage)
        # G, V, J, H, K and Y are compared each on its own, with the raw intermediates and the Fock matrix.
        self.assertLessEqual({"G", "V", "J", "H", "K2", "K", "Y", "Vb", "W", "U", "F"}, compared)

    def test_without_a_tolerance_numpy_rounding_shows_against_the_exact_sums(self):
        # The declared tolerance covers NumPy's rounding on this fixture. With none, the sums are no longer equal
        # and the first disagreement is located.
        case = load_case("rounding")
        mismatch = first_mismatch(index_sums(case), numpy_contractions(case), {"atol": 0, "rtol": 0})
        self.assertEqual((mismatch.stage, mismatch.tensor, mismatch.index, float(mismatch.expected)), (0, "V", 0, -0.08))

    def test_numpy_contractions_of_a_split_case_are_those_of_the_whole_problem(self):
        # Slices and placement are not the reference's to execute: the record is the one-rank one.
        for placement in ("supplied", "charged"):
            with self.subTest(placement=placement):
                split = load_case("odd", ranks=3, placement=placement)
                self.assertEqual(numpy_contractions(split), numpy_contractions(load_case("odd")))

    def test_the_supplied_inverse_metric_is_read_by_its_declared_axes(self):
        # Every fixture supplies X = L Lᵀ, symmetric, so none can tell X[c,b] from X[b,c]. Put a nonsymmetric
        # X[c,b] = 1 + 5c + b in its place, in memory only. The references must still agree under the declared
        # axes, and by Eq. 6 W[c] - W[0] is then 5c times the sum of V, which a transposed reading does not give.
        case = load_case("odd", "raw")
        X = case["inputs"]["X"]
        X["values"] = [value + 1 for value in range(len(X["values"]))]
        self.assertIsNone(first_mismatch(index_sums(case), numpy_contractions(case), case["arithmetic"]))
        sums, = index_sums(case)
        W, V = sums["W"]["values"], sums["Vb"]["values"]
        self.assertNotEqual(sum(V), 0)
        self.assertEqual([W[c] - W[0] for c in range(1, len(W))], [5 * c * sum(V) for c in range(1, len(W))])

    def test_an_expression_this_reference_does_not_hold_is_refused_by_name(self):
        case = load_case("odd")
        case["stages"][0]["path"][4]["expression"] = "0.25 * K2"
        with self.assertRaisesRegex(ValueError, r"no NumPy reading for the expression '0.25 \* K2'"):
            numpy_contractions(case)
