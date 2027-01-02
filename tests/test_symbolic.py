"""Check symbolic volumes, exact coefficients, regimes and finite phase certificates."""

from fractions import Fraction as F
import unittest
from dataclasses import replace

from deinsum import (
    Access, Cover, Polynomial, PowerProduct, Program, Statement, SymbolicTerm, analyze_io,
    analyze_symbolic, cholesky, gemm, lu, polybench_three_mm, replay, right_looking_cholesky, st1,
    symm, syrk, trace_in_statement_order, triangular_syrk, trmm, two_mm, uneven_split,
)


def target(symbols, coefficient, memory_power):
    """Spell an independent monomial target for symbolic comparison."""
    return SymbolicTerm(Polynomial.monomial(tuple(symbols), coefficient),
                        PowerProduct(F(1), 1, (("S", F(memory_power)),) if memory_power else ()))


class SymbolicTests(unittest.TestCase):
    def test_rectangular_gemm_derives_coefficient_and_exponent_without_sampling(self):
        p = gemm(7, 11, 13)
        r = analyze_symbolic(p, dimensions={"i": "I", "j": "J", "k": "K"})
        self.assertEqual(r.volumes[0].work, Polynomial.monomial(("I", "J", "K")))
        self.assertEqual([str(image) for _, image in r.volumes[0].images], ["I*K", "J*K", "I*J"])
        self.assertEqual(r.cover.covered, (F(1),)*3)
        self.assertEqual(r.cover.weights, (F(1, 2),)*3)
        self.assertEqual(r.cover.lengths, (F(1, 2),)*3)
        self.assertTrue(r.cap.equivalent(PowerProduct(F(1, 27), 2, (("X", F(3, 2)),))))
        self.assertEqual(r.budget_factor, F(3))
        self.assertTrue(r.intensity.equivalent(PowerProduct(F(1, 2), 1, (("S", F(1, 2)),))))
        self.assertTrue(r.term.equivalent(target("IJK", 2, F(-1, 2))))
        self.assertFalse(r.term.equivalent(target("IJ", 2, F(-1, 2))))
        self.assertFalse(r.term.equivalent(target("IJK", 1, F(-1, 2))))
        for axis, side in r.tile:
            self.assertTrue(side.equivalent(PowerProduct(F(1), 1, (("S", F(1, 2)),))))
        self.assertEqual(r.extent_violations(49), ())
        self.assertEqual(r.extent_violations(50), ("i",))
        self.assertEqual(r.term.enclosure(dict(I=7, J=11, K=13, S=49)), (F(286), F(286)))

    def test_fresh_multioperand_coordinate_cover_is_not_binary_only(self):
        from deinsum import analyze_certified, plan_streamed_tiles, replay_streamed_tiles
        p=Program(dict(i=3,j=4,k=5,l=6),(
            Statement(output=Access("C","il"),operands=(Access("A","ij"),Access("B","jk"),Access("D","kl")),
                      reduction="jk"),),("C",))
        report=analyze_symbolic(p)
        self.assertEqual(report.cover.exponent,F(2))
        self.assertEqual(report.cover.weights,(F(1,2),)*4)
        self.assertEqual(str(report.term.leading),"(4*i*j*k*l)*S^(-1)")
        selection=analyze_certified(p,16)
        plan=plan_streamed_tiles(selection)
        run=replay_streamed_tiles(plan)
        self.assertLessEqual(report.finite_bound(16).value,run.traffic)
        self.assertEqual(run.traffic,plan.traffic_upper)

    def test_extent_aliases_are_explicit_or_required_by_storage_not_by_numeric_coincidence(self):
        p = gemm(8, 8, 8)
        self.assertEqual(str(analyze_symbolic(p).volumes[0].work), "i*j*k")
        square = analyze_symbolic(p, dimensions=dict(i="N", j="N", k="N"))
        self.assertTrue(square.term.equivalent(target("NNN", 2, F(-1, 2))))
        with self.assertRaisesRegex(ValueError, "equal extents"):
            analyze_symbolic(gemm(2, 3, 4), dimensions=dict(i="N", j="N"))
        with self.assertRaisesRegex(ValueError, "one dimension symbol"):
            analyze_symbolic(syrk(3, 4), dimensions=dict(i="I", j="J"))
        self.assertEqual(dict(analyze_symbolic(syrk(3, 4), dimensions=dict(j="N")).dimensions)["i"], "N")

    def test_shared_storage_changes_ammgm_coefficient_not_work_exponent(self):
        r = analyze_symbolic(syrk(5, 7), dimensions=dict(i="N", k="M"))
        self.assertEqual(r.charges, (("A", F(1)), ("C", F(1, 2))))
        self.assertTrue(r.cap.equivalent(PowerProduct(F(4, 27), 2, (("X", F(3, 2)),))))
        self.assertTrue(r.term.equivalent(target("MNN", 1, F(-1, 2))))
        self.assertIsNone(r.extent_violations(16))
        self.assertEqual(r.tile, ())

    def test_renamed_dense_symmetric_control_does_not_require_kernel_recognition(self):
        r = analyze_symbolic(symm(5, 7), dimensions=dict(i="M", k="M", j="N"))
        self.assertTrue(r.term.equivalent(target("MMN", 2, F(-1, 2))))
        p = gemm(5, 7, 5, left=Access("y", "ki"), right=Access("z", "jk"), output=Access("out", "ji"))
        renamed = analyze_symbolic(p, dimensions=dict(i="M", k="M", j="N"))
        self.assertTrue(renamed.term.equivalent(r.term))

    def test_triangular_and_strict_domains_count_symbolically_at_every_small_extent(self):
        for n in range(1, 8):
            for p, expected in (
                (lu(n), n*(n-1)*(2*n-1)//6),
                (cholesky(n), n*(n-1)*(n-2)//6),
                (right_looking_cholesky(n), (n**3-n)//6),
                (triangular_syrk(3, n), 3*n*(n+1)//2),
            ):
                with self.subTest(n=n, p=p):
                    r = analyze_symbolic(p)
                    self.assertEqual(r.volumes[0].work.evaluate(r.values), expected)
                    self.assertEqual(expected, len(list(p.points(next(iter(p.statements))))))
                    self.assertIsNone(r.term)
                    self.assertTrue(any("version accounting" in reason for reason in r.reasons))
        m, n = 5, 7
        r = analyze_symbolic(trmm(m, n), dimensions=dict(i="M", k="M", j="N"))
        self.assertEqual(str(r.volumes[0].work), "1/2*M^2*N + 1/2*M*N")
        self.assertEqual(r.volumes[0].work.evaluate(r.values), 105)
        self.assertTrue(r.term.leading.equivalent(target("MMN", 1, F(-1, 2))))
        self.assertIsNone(r.extent_violations(16))
        self.assertTrue(analyze_symbolic(trmm(m, n)).term.equivalent(r.term))
        # Equal sample extents without a stated equality cannot justify the triangular polynomial.
        p = trmm(m, n)
        bare = Program(p.extents, p.statements.values(), p.outputs)
        self.assertIsNone(analyze_symbolic(bare).term)

    def test_nonrectangular_fresh_phase_bound_is_valid_against_independent_replay(self):
        p = trmm(4, 3)
        r = analyze_symbolic(p, dimensions=dict(i="M", k="M", j="N"))
        for budget in (8, 12, 24):
            run = replay(p, None, p.total_words, trace_in_statement_order(p))
            bound = r.finite_bound(p.total_words, budget=p.total_words+budget)
            self.assertLessEqual(bound.value, run.traffic)
        # A less roomy output-by-output trace has more traffic; the count is under
        # the same memory contract, not compared with a trace at another capacity.
        from deinsum import emit_moves_for_grouped_updates
        groups = [(point,) for point in p.points("C")]
        moves = tuple(emit_moves_for_grouped_updates(p, groups))
        peak = replay(p, None, p.total_words, moves).peak
        run = replay(p, None, peak, moves)
        self.assertEqual(peak, 3)
        self.assertEqual(r.finite_bound(peak).value, 42)
        self.assertLessEqual(r.finite_bound(peak).value, run.traffic)

    def test_small_depth_and_fit_regime_keep_finite_phase_bound_separate(self):
        p = gemm(8, 8, 1)
        r = analyze_symbolic(p)
        self.assertEqual(r.extent_violations(8), ("k",))
        self.assertEqual(r.finite_bound(8).value, analyze_io(p, 8).lower_bound)
        self.assertEqual(r.finite_bound(p.total_words).value, p.compulsory)
        p = gemm(8, 8, 8)
        r = analyze_symbolic(p)
        self.assertEqual(r.finite_bound(8).value, 374)
        self.assertEqual(r.finite_bound(8, budget=24).value, 368)
        self.assertEqual(r.finite_bound(8).scope.made_once, ())
        self.assertEqual(r.term.enclosure(dict(r.values, S=4)), (F(512), F(512)))
        self.assertEqual(r.finite_bound(4).value, 511)

    def test_linear_intensity_has_limit_and_no_finite_minimizer(self):
        p = Program({"r": 8}, [Statement(Access("a", "r"), Access("b", "r"), Access("s", ""), "r")], ("s",))
        r = analyze_symbolic(p)
        self.assertEqual(r.cover.exponent, 1)
        self.assertIsNone(r.budget_factor)
        self.assertIsNone(r.extent_violations(3))
        self.assertTrue(r.term.equivalent(target("r", 2, 0)))
        run = replay(p, None, 3, trace_in_statement_order(p))
        self.assertLessEqual(r.finite_bound(3).value, run.traffic)

    def test_multi_statement_work_is_reported_without_an_invented_joint_term(self):
        r = analyze_symbolic(polybench_three_mm(2, 3, 2, 4, 3))
        self.assertEqual([str(v.work) for v in r.volumes], ["i*j*k", "k*l*m", "i*k*m"])
        self.assertEqual(r.reasons, ("joint phase accounting not derived",))
        self.assertIsNone(r.term)
        with self.assertRaisesRegex(ValueError, "joint phase"):
            r.finite_bound(8)
        self.assertEqual([str(v.work) for v in analyze_symbolic(two_mm(2,3,4,5)).volumes], ["i*j*k", "i*k*l"])
        self.assertTrue(any("translated" in reason for reason in analyze_symbolic(st1(2, 3)).reasons))
        self.assertIsNone(analyze_symbolic(uneven_split(5, 2)).volumes[0].work)

    def test_symbolic_reserved_names_and_uppercase_extent_bound_do_not_change_semantics(self):
        p = Program({"S": 3}, [Statement(Access("A", "S"), Access("B", "S"), Access("C", "S"), "")], ("C",))
        r = analyze_symbolic(p)
        self.assertNotIn("S", r.values)
        self.assertEqual(r.term.enclosure(dict(r.values, S=8)), (F(9), F(9)))
        # An uppercase bound is a reference to the lowercase axis's extent, not a coordinate.
        p = Program({"i": 5, "I": 3}, [Statement(Access("A", "iI"), Access("B", "I"), Access("C", "i"), "I",
                                                 bounds={"I": (0, "I")})], ("C",))
        self.assertIsNone(analyze_symbolic(p).volumes[0].work)
        # Dotless ı uppercases to I, but the parser reads I as extent i.
        p = Program({"i": 5, "ı": 3}, [Statement(Access("A", "iı"), Access("B", "ı"), Access("C", "i"), "ı",
                                                 bounds={"ı": (0, "I")})], ("C",))
        self.assertIsNone(analyze_symbolic(p).volumes[0].work)

    def test_finite_certificate_refuses_invalid_reconstruction(self):
        vector = Program({"i": 3}, [Statement(Access("A","i"),Access("B","i"),Access("C","i"),"")], ("C",))
        r = analyze_symbolic(gemm(8, 8, 8))
        with self.assertRaisesRegex(ValueError, "different incidence"):
            replace(r, cover=analyze_symbolic(vector).cover).finite_bound(192)
        with self.assertRaisesRegex(ValueError, "cover leaves"):
            replace(r, cover=replace(r.cover, weights=(F(1, 3),)*3)).finite_bound(8)


    def test_dimension_aliases_are_preserved_in_the_source_declaration(self):
        p = trmm(5, 7)
        self.assertEqual(p.dimension_aliases, dict(i="M", j="N", k="M"))
        self.assertTrue(analyze_symbolic(p).term.leading.equivalent(target("MMN", 1, F(-1, 2))))
        renamed = analyze_symbolic(p, dimensions={"k": "L"})
        self.assertEqual(dict(renamed.dimensions), dict(i="L", j="N", k="L"))
        with self.assertRaisesRegex(ValueError, "one dimension symbol"):
            analyze_symbolic(p, dimensions={"i": "I", "k": "K"})
        with self.assertRaisesRegex(ValueError, "equal extents"):
            Program(dict(i=2, j=3, k=4), gemm(2,3,4).statements.values(), ("C",),
                    dimension_aliases={"i": "M", "k": "M"})
        self.assertTrue(p.same_as(Program(p.extents, p.statements.values(), p.outputs)))

    def test_table2_comparison_script_checks_terms_and_known_differences_algebraically(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from papers.notes import table2_symbolic
        output = StringIO()
        with redirect_stdout(output):
            status = table2_symbolic.main()
        self.assertEqual(status, 0)
        self.assertIn("8 algebraic matches on declared models, 2 known weaker bounds, 0 unexpected differences.", output.getvalue())
