"""Check the dense RI reference: exact index sums against hand-worked values."""

import doctest
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import unittest

from benchmarks.ri import reference
from benchmarks.ri.cases import load_case
from benchmarks.ri.reference import index_sums

ROOT = Path(__file__).resolve().parent.parent
INTEGER_FIXTURES = ("unit", "odd", "unequal", "eight", "symmetric")


def load_tests(loader, tests, pattern):
    """Add the reference's docstring examples to discovery."""
    tests.addTests(doctest.DocTestSuite(reference))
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
