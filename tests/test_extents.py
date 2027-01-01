"""Check extent regimes, independent subset counts and finite replay."""

from fractions import Fraction as F
from itertools import combinations
import unittest

from deinsum import (Access, PowerProduct, Program, Statement, analyze_extents, gemm,
                     emit_moves_for_grouped_updates, replay, syrk, trmm)


class ExtentTests(unittest.TestCase):
    def test_gemm_symbolic_switches_and_stationary_limit_tie(self):
        e = analyze_extents(gemm(100, 100, 4))
        interior = e.caps[0]
        thin, = [c for c in e.caps if c.intensity is not None and str(c.intensity) == "k"]
        self.assertEqual(interior.budget_factor, 3)
        self.assertIsNone(thin.budget_factor)
        self.assertTrue(interior.switch(thin).equivalent(PowerProduct(F(27), 1, (("k", F(2)),))))
        self.assertEqual(e.active_intensities(63), (interior,))
        self.assertEqual(set(e.active_intensities(64)), {interior, thin})
        self.assertEqual(e.active_intensities(65), (thin,))
        self.assertEqual(str(e.term(thin)), "(i*j*k)*k^(-1)")
        self.assertTrue(all(c.holds(dict(e.report.values, X=432)) for c in e.cap_conditions(thin)))
        self.assertTrue(all(c.holds(dict(e.report.values, S=65)) for c in e.intensity_conditions(thin)))

    def test_each_cap_bounds_every_subset_even_with_shared_storage_or_domain_rules(self):
        uneven = Program(dict(i=2, j=1, k=2, l=2), [
            Statement(Access("a", "ijk"), Access("b", "kl"), Access("c", "ijl"), "k")], ("c",))
        for p in (gemm(2, 2, 2), syrk(2, 2), trmm(2, 2), uneven):
            e = analyze_extents(p)
            points = list(p.points(next(iter(p.statements))))
            for size in range(1, len(points)+1):
                for subset in combinations(points, size):
                    budget = len({w for point in subset for w in p.words(point)})
                    with self.subTest(program=p, size=size, budget=budget):
                        self.assertGreaterEqual(e.cap_at(budget), size)
                        for c in e.caps:
                            if c.exponent:
                                self.assertGreaterEqual(c.specialize(e.report.values).floor(budget), size)
                            else:
                                self.assertGreaterEqual(c.coefficient.enclosure(e.report.values)[0], size)

    def test_finite_optimizer_matches_exhaustive_budgets_and_independent_replay(self):
        for p, capacity in [(gemm(8, 8, 1), 8), (gemm(5, 5, 2), 16),
                            (gemm(5, 5, 5), 5), (syrk(4, 4), 8),
                            (trmm(4, 3), 8), (gemm(4, 5, 1), 29)]:
            with self.subTest(program=p, capacity=capacity):
                e = analyze_extents(p)
                # Once every cap reaches W, no larger budget can contribute.
                x = capacity + 1
                terms = []
                while True:
                    cap = e.cap_at(x)
                    terms.append((x-capacity) * max(0, (p.work-1)//cap))
                    if cap == p.work:
                        break
                    x += 1
                result = e.finite_bound(capacity)
                self.assertEqual(result.phase.term, max(terms))
                self.assertEqual(result.value, max(p.compulsory, max(terms)))
                self.assertGreaterEqual(result.value, e.report.finite_bound(capacity).value)
                groups = [(point,) for point in p.points(next(iter(p.statements)))]
                moves = tuple(emit_moves_for_grouped_updates(p, groups))
                run = replay(p, None, capacity, moves)
                self.assertLessEqual(result.value, run.traffic)
                self.assertEqual(e.finite_bound(p.total_words).value, p.compulsory)

    def test_linear_and_full_volume_branches(self):
        p = gemm(8, 8, 1)
        e = analyze_extents(p)
        self.assertEqual(e.cap_at(60), 60)
        self.assertEqual(e.cap_at(100), p.work)
        self.assertEqual(e.finite_bound(8, budget=60).phase.term, 52)
        self.assertEqual(e.finite_bound(8).value, 80)
        vector = Program({"r": 8}, [Statement(Access("a", "r"), Access("b", "r"),
                                               Access("s", ""), "r")], ("s",))
        e = analyze_extents(vector)
        self.assertEqual(str(e.active_intensities(3)[0].intensity), "1/2")
        self.assertEqual(e.cap_at(5), 2)

    def test_unsupported_versioned_program_is_not_certified(self):
        from deinsum import lu
        with self.assertRaisesRegex(ValueError, "version accounting"):
            analyze_extents(lu(5))
