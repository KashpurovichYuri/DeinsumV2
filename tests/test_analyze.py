"""Check the public analysis interaction: a report, its candidate and an independent replay."""

from fractions import Fraction
import unittest

from deinsum import Access, Candidate, Infeasible, NoFit, Point, Program, Statement, Word, analyze_io, gemm, mttkrp, replay

weighted = Program({"i": 2, "k": 3}, (
    Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i"),
), ("score",))
data = {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}  # h = [3, 9], so score = -3 + 18 = 15.


class AnalyzeIoTests(unittest.TestCase):
    def test_the_smallest_case_claims_its_strongest_integer_budget_and_names_its_cover(self):
        report = analyze_io(gemm(3, 3, 3), capacity=3)
        self.assertEqual((report.lower_bound, report.certificate.compulsory, report.certificate.claimed),
                         (39, 27, "phase count of C"))  # Compulsory: 9 + 9 + 9 words; two updates per phase at X=6.
        (proof,) = report.certificate.statements
        (count,) = proof.counts
        self.assertEqual((proof.statement, proof.work, proof.marked, proof.scope), ("C", 27, (), "every legal trace under every rule"))
        self.assertEqual((count.value, count.budget, count.cap, count.full_phases), (39, 6, 2, 13))
        self.assertEqual((count.stop.rule, count.stop.evaluated, count.stop.through), ("envelope", 6, 9))  # Budgets 4 to 9, not 4 to 27.
        cover = count.cover
        self.assertEqual((cover.weights, cover.exponent, cover.proposer, cover.optimal),
                         ((Fraction(1, 2),) * 3, Fraction(3, 2), "vertex enumeration", True))
        self.assertEqual(count.charged, (("A", Fraction(1, 2)), ("B", Fraction(1, 2)), ("C", Fraction(1, 2))))
        (reference,) = report.soap_reference
        self.assertEqual((reference.group, reference.branch, reference.responder, reference.budget), ("C", "solver", "vertex enumeration", 9))
        self.assertEqual((reference.count.value, reference.count.budget), (30, 9))  # The continuous budget 3S, counted exactly.
        self.assertEqual(reference.required_data, "i*k + k*j + i*j")
        # The controls as data: the eight-by-eight product, also with its inputs transposed and its tensors renamed, claims
        # 374 at X=19 and counts 368 at its reference budget X=24; the matrix square keeps (1, 1/2) on (A, C); the dot
        # product stops at its floor and names exponent one.
        renamed = gemm(8, 8, 8, left=Access("U", "ki"), right=Access("V", "jk"), output=Access("R", "ji"))
        for program, names in [(gemm(8, 8, 8), ("A", "B", "C")), (renamed, ("U", "V", "R"))]:
            with self.subTest(tensors=names):
                report = analyze_io(program, capacity=8)
                (count,) = report.certificate.statements[0].counts
                self.assertEqual((report.lower_bound, count.value, count.budget, count.cap), (374, 374, 19, 15))
                self.assertEqual((report.soap_reference[0].budget, report.soap_reference[0].count.value), (24, 368))
                self.assertEqual([tensor for tensor, _ in count.charged], list(names))
        square = Program(dict(i=8, j=8, k=8), [Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")], ("C",))
        (count,) = analyze_io(square, capacity=8).certificate.statements[0].counts
        self.assertEqual((count.cover.weights, count.charged, count.budget, count.cap, count.value),
                         ((Fraction(1, 2),) * 3, (("A", Fraction(1)), ("C", Fraction(1, 2))), 22, 39, 182))  # cap 2(X/3)^(3/2)
        dot = Program({"r": 8}, [Statement(Access("a", "r"), Access("b", "r"), Access("s", ""), "r")], ("s",))
        report = analyze_io(dot, capacity=3)
        counts = report.certificate.statements[0].counts
        self.assertEqual([count.cover.exponent for count in counts], [1, Fraction(3, 2)])  # The optimal cover first on a tie.
        self.assertEqual((report.lower_bound, report.certificate.claimed, counts[0].value), (17, "compulsory floor", 17))
        self.assertEqual((report.soap_reference[0].branch, report.soap_reference[0].budget), ("constant_intensity", None))

    def test_the_floor_and_the_fallback_are_reported_and_replayed_at_one_capacity(self):
        for rule in (False, True, {"h": True}):
            with self.subTest(rule=rule):
                report = analyze_io(weighted, capacity=5, recomputation=rule)
                self.assertEqual(report.lower_bound, 12)  # Six A, three v, two w read once; score stored once.
                chosen = report.candidate()
                self.assertIsInstance(chosen, Candidate)
                self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                                 ("statement order, store and release", 16, 5, 8))
                run = replay(weighted, data, 5, report.candidate_trace(), recomputation=report.recomputation)
                self.assertEqual(run.outputs, {"score": 15})
                self.assertLessEqual(report.lower_bound, run.traffic)
                self.assertLessEqual(run.peak, 5)

    def test_repeated_requests_give_fresh_identical_traces_under_the_snapshotted_rule(self):
        rule = {"h": True}
        report = analyze_io(weighted, capacity=5, recomputation=rule)
        rule["h"] = False  # The caller's mapping changes after the report exists.
        self.assertEqual(report.recomputation, {"h": True})
        with self.assertRaises(TypeError):
            report.recomputation["h"] = False
        self.assertEqual(list(report.candidate_trace()), list(report.candidate_trace()))
        for _ in range(2):
            run = replay(weighted, data, 5, report.candidate_trace(), recomputation=report.recomputation)
            self.assertEqual((run.outputs, run.traffic, run.peak), ({"score": 15}, 16, 5))
        self.assertIs(report.candidate(), report.candidate())  # Selected once, then kept.

    def test_an_update_that_cannot_fit_is_proved_infeasible_and_named(self):
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        report = analyze_io(Program(dict(i=2, j=2, k=2), [square], ("C",)), capacity=2)
        self.assertEqual(report.candidate(), Infeasible(
            Point("C", (0, 0, 1)), (Word("A", (0, 1)), Word("A", (1, 0)), Word("C", (0, 0)))))
        with self.assertRaisesRegex(ValueError, r"update C\[0,0,1\] needs A\[0,1\], A\[1,0\], C\[0,0\]: 3 words"):
            report.candidate_trace()
        # Two tensor names can be two words: the scalar square fits where the matrix square cannot.
        scalar = Program({}, [Statement(Access("a", ""), Access("a", ""), Access("x", ""), "")], ("x",))
        self.assertIsInstance(analyze_io(scalar, capacity=2).candidate(), Candidate)

    def test_a_capacity_no_generated_order_fits_is_a_no_fit_not_a_proof(self):
        report = analyze_io(gemm(2, 2, 2), capacity=4)  # A three-word output tile fits here, so infeasibility is not proved.
        outcome = report.candidate()
        self.assertIsInstance(outcome, NoFit)
        # In loop order i, j, k the update (0, 1, 0) finds A[0,0], B[0,0], A[0,1], B[1,0] resident, loads B[0,1] and creates C[0,1].
        self.assertEqual([(miss.order.label, miss.counted.peak) for miss in outcome.misses],
                         [("statement order, store and release", 6), ("statement order, retain intermediates", 6)])
        self.assertEqual((outcome.misses[0].counted.resident_at_peak, outcome.misses[0].counted.peak_at),
                         ((Word("A", (0, 0)), Word("A", (0, 1)), Word("B", (0, 0)), Word("B", (0, 1)), Word("B", (1, 0)),
                           Word("C", (0, 1))), Point("C", (0, 1, 0))))
        with self.assertRaisesRegex(ValueError, r"statement order, store and release peaks at 6 words with "
                                                r"A\[0,0\], A\[0,1\], B\[0,0\], B\[0,1\], B\[1,0\], C\[0,1\] resident"):
            report.candidate_trace()

    def test_strategies_follow_the_rule_and_an_unknown_one_is_refused(self):
        strict = analyze_io(weighted, capacity=5, recomputation=False)
        self.assertEqual(([s.name for s in strict.strategies], strict.recomputation), (["reuse"], {"h": False}))
        with self.assertRaisesRegex(ValueError, "strategy"):
            strict.candidate("recompute")
        for rule in (True, {"h": True}):
            with self.subTest(rule=rule):
                report = analyze_io(weighted, capacity=5, recomputation=rule)
                self.assertEqual([s.name for s in report.strategies], ["reuse", "recompute"])
                self.assertEqual(report.recomputation, {"h": True})
                self.assertEqual([report.candidate(s).strategy for s in ("reuse", "recompute")], ["reuse", "recompute"])
        (only,) = strict.strategies
        self.assertEqual((only.lower_bound, only.hypotheses, [order.label for order in only.orders]),
                         (12, (), ["statement order, store and release", "statement order, retain intermediates"]))
        self.assertEqual(list(only.orders[0].trace(weighted)), list(strict.candidate_trace()))  # An order reaches its trace.

    def test_the_report_alone_does_not_enumerate_the_declaration(self):
        report = analyze_io(mttkrp(10**6, 10**6, 10**6, 10**6), capacity=8)  # t has 10**18 words.
        self.assertEqual(report.lower_bound, 10**18 + 3 * 10**12)
        self.assertIn("t 1000000000000000000 words", report.groups[0].explanation)

    def test_a_negative_capacity_is_refused(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            analyze_io(weighted, capacity=-1)

    def test_renaming_and_permuting_change_no_result(self):
        renamed = Program({"a": 2, "b": 3}, (
            Statement(Access("M", "ab"), Access("q", "b"), Access("g", "a"), "b"),
            Statement(Access("g", "a"), Access("r", "a"), Access("total", ""), "a")), ("total",))
        report = analyze_io(renamed, capacity=5)
        self.assertEqual((report.lower_bound, report.candidate().counted.traffic), (12, 16))
        run = replay(renamed, {"M": [[1, 2, 3], [4, 0, 1]], "q": [2, -1, 1], "r": [-1, 2]}, 5,
                     report.candidate_trace(), recomputation=report.recomputation)
        self.assertEqual((run.outputs, run.traffic, run.peak), ({"total": 15}, 16, 5))
        transposed = Program({"i": 2, "k": 3}, (
            Statement(Access("A", "ki"), Access("v", "k"), Access("h", "i"), "k"),
            Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
        report = analyze_io(transposed, capacity=5)
        run = replay(transposed, {"A": [[1, 4], [2, 0], [3, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5, report.candidate_trace())
        self.assertEqual((report.lower_bound, run.outputs, run.traffic, run.peak), (12, {"score": 15}, 16, 5))
