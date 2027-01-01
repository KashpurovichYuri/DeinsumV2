"""Check the public analysis interaction: a report, its candidate and an independent replay."""

from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random
import unittest

from tests import extended

from deinsum import (
    Access, BoxOrder, Candidate, EVERY_TRACE, Infeasible, Miss, NoFit, PhaseLocal, Point, Program, Replay, Scope, Statement, Word, analyze_io,
    box_updates, candidate_orders, right_looking_cholesky, example_one, fusion, gemm, lu,
    mttkrp, recompute_x_in_box, replay, trace_in_statement_order,
)
from papers.notes.control_declarations import four_axis, ritj
from tests.declarations import (
    entries, factorization_reference, floor_by_walk, fan_out, own_array_reader, rank_one_in_place, read_then_update_in_place, stencil_reference,
)

weighted = Program({"i": 2, "k": 3}, (
    Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i"),
), ("score",))
data = {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}  # h = [3, 9], so score = -3 + 18 = 15.


def declared_product(program, terms):
    """Multiply by the declaration alone: each output coordinate sums the terms' product over the reduction axis."""
    (statement,) = program.statements.values()
    extents = program.extents

    def built(axes, environment, term):
        """Materialize one tensor along its declared axes, in nest order, from its term."""
        if not axes:
            return term(environment)
        return [built(axes[1:], {**environment, axes[0]: index}, term) for index in range(extents[axes[0]])]

    def summed(axes, environment):
        """Sum the product over the reduction axis at one output coordinate."""
        if axes:
            return [summed(axes[1:], {**environment, axes[0]: index}) for index in range(extents[axes[0]])]
        return sum(terms[statement.left.name]({**environment, statement.reduction: step})
                   * terms[statement.right.name]({**environment, statement.reduction: step})
                   for step in range(extents[statement.reduction]))

    return ({access.name: built(access.axes, {}, terms[access.name]) for access in (statement.left, statement.right)},
            {statement.output.name: summed(statement.output.axes, {})})


def cut_orders(orders):
    """Name the box orders among ``orders`` that cut the reduction."""
    return [order for order in orders if isinstance(order, BoxOrder) and order.reduction_sides]


class AnalyzeIoTests(unittest.TestCase):
    def test_the_smallest_case_claims_its_strongest_integer_budget_and_names_its_cover(self):
        report = analyze_io(gemm(3, 3, 3), capacity=3)
        self.assertEqual((report.lower_bound, report.certificate.compulsory, report.certificate.claimed),
                         (39, 27, "phase count of C"))  # Compulsory: 9 + 9 + 9 words; two updates per phase at X=6.
        (proof,) = report.certificate.groups
        (count,) = proof.counts
        self.assertEqual((proof.statements, proof.work, proof.marked, proof.scope), (("C",), 27, (), EVERY_TRACE))
        self.assertEqual((count.value, count.budget, count.cap, count.full_phases), (39, 6, 2, 13))
        # The projections are listed as the accesses charged with their weights, not implied through the cover's incidence.
        self.assertEqual([(charged.roles, charged.cover.weights, charged.cap) for charged in count.classes],
                         [((Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), (Fraction(1, 2),) * 3, 2)])
        self.assertEqual((count.stop.rule, count.stop.evaluated, count.stop.through), ("envelope", 6, 9))  # Budgets 4 to 9, not 4 to 27.
        cover = count.cover
        self.assertEqual((cover.weights, cover.exponent, cover.proposer, cover.optimal),
                         ((Fraction(1, 2),) * 3, Fraction(3, 2), "vertex enumeration", True))
        self.assertEqual(count.charged, (("A", Fraction(1, 2)), ("B", Fraction(1, 2)), ("C", Fraction(1, 2))))
        (reference,) = report.soap_reference
        self.assertEqual((reference.group, reference.branch, reference.responder, reference.budget), ("C", "solver", "vertex enumeration", 9))
        self.assertEqual((reference.count.value, reference.count.budget), (30, 9))  # The continuous budget 3S, counted exactly.
        self.assertEqual([(c.roles, c.cap) for c in reference.count.classes], [(count.classes[0].roles, 5)])
        self.assertEqual(reference.required_data, "i*k + k*j + i*j")
        self.assertRegex(report.groups[0].explanation, r"tile 1\.732 by 1\.732 by 1\.732 on \([ijk, ]+\), of which k is streamed in its "
                         r"stated order and not cut")  # The reduction's length is named; only the free axes are cut.
        self.assertNotIn("union of addresses", report.groups[0].explanation)  # A, B and C are distinct tensors: no address is shared.

    def test_a_transposed_product_replays_at_the_same_cost_and_keeps_both_budget_counts(self):
        renamed = gemm(8, 8, 8, left=Access("U", "ki"), right=Access("V", "jk"), output=Access("R", "ji"))
        terms = {"left": lambda env: 10 * env["i"] + env["k"], "right": lambda env: 10 * env["k"] + env["j"]}
        for program, names in [(gemm(8, 8, 8), ("A", "B", "C")), (renamed, ("U", "V", "R"))]:
            with self.subTest(tensors=names):
                report = analyze_io(program, capacity=8)
                (count,) = report.certificate.groups[0].counts
                self.assertEqual((report.lower_bound, count.value, count.budget, count.cap), (374, 374, 19, 15))
                self.assertEqual((report.soap_reference[0].budget, report.soap_reference[0].count.value), (24, 368))
                self.assertEqual([tensor for tensor, _ in count.charged], list(names))
                chosen = report.candidate()
                self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak), (f"{names[2]} in boxes of i by 2, j by 2", 576, 7))
                values, expected = declared_product(program, {names[0]: terms["left"], names[1]: terms["right"]})
                run = replay(program, values, 8, report.candidate_trace())
                self.assertEqual((run.outputs, run.traffic, run.peak), (expected, 576, 7))

    def test_a_matrix_square_combines_the_weights_of_both_reads(self):
        square = Program(dict(i=8, j=8, k=8), [Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")], ("C",))
        (count,) = analyze_io(square, capacity=8).certificate.groups[0].counts
        self.assertEqual((count.cover.weights, count.charged, count.budget, count.cap, count.value),
                         ((Fraction(1, 2),) * 3, (("A", Fraction(1)), ("C", Fraction(1, 2))), 22, 39, 182))  # cap 2(X/3)^(3/2)

    def test_the_dot_product_compares_both_covers_with_the_same_floor(self):
        dot = Program({"r": 8}, [Statement(Access("a", "r"), Access("b", "r"), Access("s", ""), "r")], ("s",))
        report = analyze_io(dot, capacity=3)
        counts = report.certificate.groups[0].counts
        self.assertEqual([count.cover.exponent for count in counts], [1, Fraction(3, 2)])
        self.assertEqual((report.lower_bound, report.certificate.claimed, counts[0].value, counts[0].term), (17, "compulsory floor", 17, 12))
        self.assertEqual((report.soap_reference[0].branch, report.soap_reference[0].budget), ("constant_intensity", None))
        first, second = report.groups[0].explanation.split("Also evaluated:")
        self.assertIn("Raw term at X=15: 12, below the compulsory floor 17; bound 17 transfers", first)
        self.assertIn("weights 1/2, 1/2, 1/2 on (a, b, s)", second)
        self.assertIn("Raw term at X=6: 9, below the compulsory floor 17; bound 17 transfers", second)

    def test_fusion_has_constant_intensity_for_each_statement_and_the_pair(self):
        self.assertEqual([(r.group, r.branch, r.intensity, r.budget, r.responder) for r in analyze_io(fusion(8, 8, 8), capacity=8).soap_reference],
                         [("h", "constant_intensity", (Fraction(1), Fraction(1)), None, None),
                          ("y", "constant_intensity", (Fraction(1), Fraction(1)), None, None),
                          ("h;y", "constant_intensity", (Fraction(1), Fraction(1)), None, None)])  # The fused group keeps the exponent.

    def test_a_work_cap_need_not_have_an_attaining_tile(self):
        # At X=8, jk=i=4 uses the entire budget. Even one word of b
        # disqualifies this as an equality tile. The count still holds.
        statement = Statement(Access("A", "jk"), Access("b", "k"), Access("c", "i"), "jk")
        broadcast = Program(dict(i=8, j=8, k=8), [statement], ("c",))
        report = analyze_io(broadcast, 4)
        reference, = report.soap_reference
        self.assertEqual((reference.budget, reference.count.cap, reference.count.cover.weights), (8, 16, (1, 0, 1)))
        self.assertIsNone(reference.inner_tile)
        self.assertIsNone(report.groups[0].tile)
        # The two reads of M must fill the same charged set, not just
        # projections of equal volume. This would require i=k=j and leave
        # no way to give M twice the share of C.
        square = Statement(Access("M", "ik"), Access("M", "kj"), Access("C", "ij"), "k")
        self.assertIsNone(analyze_io(Program(broadcast.extents, [square], ("C",)), 8).soap_reference[0].inner_tile)
        # With three independent axes the shares are X/3 = S/2. Even a
        # continuous equality tile requires every side to be at least one.
        independent = Statement(Access("a", "j"), Access("b", "k"), Access("c", "i"), "jk")
        program = Program(broadcast.extents, [independent], ("c",))
        self.assertIsNone(analyze_io(program, 1).soap_reference[0].inner_tile)
        self.assertEqual(analyze_io(program, 2).soap_reference[0].inner_tile, ((1, 1),) * 3)

    @extended
    def test_a_derived_box_is_an_order_that_replays_to_the_published_traffic(self):
        p = gemm(8, 8, 8)
        report = analyze_io(p, capacity=8)
        (group,) = report.groups
        self.assertEqual((group.tile.statement, group.tile.sides), ("C", {"i": 2, "j": 2}))  # The reference tile sqrt(8), floored.
        chosen = report.candidate()
        self.assertIsInstance(chosen, Candidate)
        self.assertIsInstance(chosen.order, BoxOrder)
        self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                         ("C in boxes of i by 2, j by 2", 576, 7, 512))  # Best in the supplied family; the kernel tiler needs eight words.
        # An unequal product clips its last box at each edge: three rows and five columns in boxes of two and three.
        q = gemm(3, 5, 4)
        report = analyze_io(q, capacity=8)
        self.assertEqual(report.groups[0].tile.sides, {"i": 2, "j": 2})  # The same reference tile sqrt(8), floored.
        chosen = report.candidate()
        self.assertIsInstance(chosen, Candidate)
        boxes = [box for box in candidate_orders(q, "reuse") if isinstance(box, BoxOrder)]
        self.assertEqual(len(boxes), 12)  # Sides one to four on i (capped at the extent three) and one to four on j.
        trace = list(report.candidate_trace())
        self.assertEqual(sum(isinstance(op, Point) for op in trace), q.work)
        data = {"A": [[i + k for k in range(4)] for i in range(3)], "B": [[k + 2 * j for j in range(5)] for k in range(4)]}
        run = replay(q, data, 8, trace)
        self.assertEqual(run.outputs, {"C": [[sum((i + k) * (k + 2 * j) for k in range(4)) for j in range(5)] for i in range(3)]})
        self.assertEqual((run.traffic, run.peak), (chosen.counted.traffic, chosen.counted.peak))
        # The empty span is decided to narrow nothing: a tensor named with it stays from first to last touch, as if unnamed.
        r = gemm(1, 2, 1)
        named = BoxOrder("C", {"i": 1, "j": 1}, hold={"A": ""})
        self.assertEqual((named.label, list(named.trace(r))), ("C in boxes of i by 1, j by 1", list(BoxOrder("C", {"i": 1, "j": 1}).trace(r))))
        # A box may make the intermediate it alone reads again inside it. The axes that index the intermediate nest outermost
        # within a step, and an input may be held for one step. The winner of the hand schedules at 8^4 is this order, trace
        # for trace: 5,312 transfers in seven words and 5,120 updates, where each stored box needs 73 words for x's own
        # statement group and the same box without the span needs fifteen.
        p = mttkrp(8, 8, 8, 8)
        winner = BoxOrder("u", {"i": 4, "l": 1}, supply="x", hold={"w": "jk"}, within_step="li")
        self.assertEqual((winner.label, winner.within_step), ("u in boxes of i by 4, l by 1, x made in the box, w held for jk", "li"))
        self.assertEqual(list(winner.trace(p)), list(recompute_x_in_box(p, 4, 1, hold={"w": "jk"})))
        ones = [[1] * 8 for _ in range(8)]
        run = replay(p, {"t": [[[1] * 8 for _ in range(8)] for _ in range(8)], "v": ones, "w": ones}, 8, winner.trace(p))
        self.assertEqual((run.outputs, run.traffic, run.peak, run.updates), ({"u": [[64] * 8 for _ in range(8)]}, 5312, 7, 5120))
        bare = BoxOrder("u", {"i": 4, "l": 1}, supply="x", within_step="li")
        counted = [replay(p, None, p.total_words, order.trace(p)).peak for order in (BoxOrder("u", {"i": 1, "l": 4}), bare)]
        self.assertEqual(counted, [73, 15])
        # The family selects that order as best in the supplied family: at 8 by 3 by 3 by 3, where it replays in two
        # seconds, it wins at seven and eight words, and at nine words a box that holds nothing wins with fewer transfers.
        # The family holds the two statement orders and twelve boxes, each stored whole and in three lines of x and made again
        # under four spans: t[i,j,k] is read within one step, so v and w are the tensors a span can narrow. The recompute family
        # also holds the pair's tile as an order once its side on k floors above one, at eight words and not at seven.
        q = mttkrp(8, 3, 3, 3)
        ones = [[1] * 3 for _ in range(3)]
        data = {"t": [[[1] * 3 for _ in range(3)] for _ in range(8)], "v": ones, "w": ones}
        held = "u in boxes of i by 4, l by 1, x made in the box, w held for jk"
        for capacity, label, traffic, peak, updates, again in [(7, held, 312, 7, 270, 98), (8, held, 312, 7, 270, 99),
                                                              (9, "u in boxes of i by 3, l by 1, x made in the box", 294, 9, 297, 99)]:
            with self.subTest(capacity=capacity):
                report = analyze_io(q, capacity=capacity)
                self.assertEqual([len(strategy.orders) for strategy in report.strategies], [50, again])  # Every supplied box repeats x here.
                self.assertEqual(next(order for order in report.strategies[1].orders if isinstance(order, BoxOrder) and order.supply).within_step, "li")
                chosen = report.candidate()
                self.assertIsInstance(chosen, Candidate)
                self.assertEqual((chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                                 ("recompute", label, traffic, peak, updates))
                run = replay(q, data, capacity, report.candidate_trace(), recomputation=report.recomputation)
                self.assertEqual((run.outputs, run.traffic, run.peak), ({"u": [[9] * 3 for _ in range(8)]}, traffic, peak))
                self.assertGreaterEqual(run.traffic, report.lower_bound)
        # A box that repeats nothing belongs to the compute-once family: with four rows the 4 by 1 box makes each x once
        # and is selected under the strict rule at seven words, and nothing narrower is offered there.
        tiny = mttkrp(4, 2, 2, 2)
        strict = analyze_io(tiny, capacity=7, recomputation=False)
        again = [order for order in strict.strategies[0].orders if isinstance(order, BoxOrder) and order.supply]
        self.assertEqual(sorted((order.sides["i"], order.sides["l"]) for order in again), [(4, 1)] * 4 + [(4, 2)] * 4)  # Four spans each.
        chosen = strict.candidate()
        self.assertEqual((chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                         ("reuse", "u in boxes of i by 4, l by 1, x made in the box, w held for jk", 52, 7, 40))

    def test_a_stored_box_with_its_producer_in_lines_is_selected_where_nothing_else_fits(self):
        # Lines give the compute-once family an order where it had none. At eight rows and four words no statement order fits
        # and no box that makes x again is offered under the strict rule; under the default rule that one-by-one box was the
        # only candidate, at 176 transfers and 128 updates. The stored one-by-two box with x in lines of j fits four words,
        # repeats nothing and is selected under both rules with 132 transfers; replayed on ones at four words it is feasible.
        narrow = mttkrp(8, 2, 2, 2)
        data = {"t": [[[1, 1], [1, 1]] for _ in range(8)], "v": [[1, 1], [1, 1]], "w": [[1, 1], [1, 1]]}
        strict = analyze_io(narrow, capacity=4, recomputation=False)
        self.assertFalse(any(isinstance(order, BoxOrder) and order.supply for order in strict.strategies[0].orders))
        for report in (strict, analyze_io(narrow, capacity=4)):
            chosen = report.candidate()
            self.assertEqual((chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                             ("reuse", "u in boxes of i by 1, l by 2, x made in lines of j", 132, 4, narrow.work))
            run = replay(narrow, data, 4, report.candidate_trace(), recomputation=report.recomputation)
            self.assertEqual((run.outputs, run.traffic, run.peak), ({"u": [[4, 4] for _ in range(8)]}, 132, 4))

    def test_an_unfamiliar_exponent_one_statement_reports_its_floor_and_replays_a_box(self):
        # RI-TJ's first statement, Eq. 9 of the RI paper with the transformed integrals supplied: V[p] = sum_{i,j} E[p,i,j] D[i,j].
        # At two auxiliaries and two AOs, E has 8 words, D 4 and V 2; 8 updates; compulsory traffic 14.
        first = Program({"p": 2, "i": 2, "j": 2}, [Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij")], ("V",))
        report = analyze_io(first, capacity=3)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (14, "compulsory floor", 14))
        (proof,) = report.certificate.groups
        # Half weights: X=6 holds two updates, so three full phases give 9.
        # The least cover needs only E; its best term is 7-3=4. Both lose to 14.
        self.assertEqual([(count.cover.exponent, count.term, count.value) for count in proof.counts],
                         [(Fraction(3, 2), 9, 14), (1, 4, 14)])
        self.assertIn("largest applicable capacity term is 9 transfers at X=6", report.certificate.explanation)
        self.assertEqual((report.soap_reference[0].branch, report.soap_reference[0].budget, report.groups[0].tile),
                         ("constant_intensity", None, None))  # Exponent one: no continuous budget, so no proposed tile.
        self.assertIn("exponent 1, the least, certified by a primal/dual pair", report.groups[0].explanation)
        chosen = report.candidate()
        self.assertIsInstance(chosen, Candidate)
        self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak), ("V in boxes of p by 1", 18, 3))
        data = {"E": [[[p + 2 * i + 3 * j for j in range(2)] for i in range(2)] for p in range(2)], "D": [[i - j for j in range(2)] for i in range(2)]}
        run = replay(first, data, 3, report.candidate_trace())
        self.assertEqual(run.outputs, {"V": [sum((p + 2 * i + 3 * j) * (i - j) for i in range(2) for j in range(2)) for p in range(2)]})
        self.assertEqual((run.traffic, run.peak), (18, 3))
        self.assertIsInstance(analyze_io(first, capacity=2).candidate(), Infeasible)  # An update needs E, D and V.
        # At eight AOs and eight auxiliaries the half-weight cover counts two updates per phase at X=6: 3 marks in each of
        # ceil(512/2) - 1 = 255 full phases give 765, above the compulsory floor of 512 + 64 + 8 = 584 words.
        large = Program({"p": 8, "i": 8, "j": 8}, [Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij")], ("V",))
        report = analyze_io(large, capacity=3)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.groups[0].counts[0].cover.proposer),
                         (765, "phase count of V", "equal half weights"))

    def test_the_floor_and_the_fallback_are_reported_and_replayed_at_one_capacity(self):
        for rule in (False, True, {"h": True}):
            with self.subTest(rule=rule):
                report = analyze_io(weighted, capacity=5, recomputation=rule)
                self.assertEqual(report.lower_bound, 12)  # Six A, three v, two w read once; score stored once.
                chosen = report.candidate()
                self.assertIsInstance(chosen, Candidate)
                self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                                 ("h in boxes of i by 2", 16, 4, 8))  # The statement orders' 16 transfers in four words, not five.
                run = replay(weighted, data, 5, report.candidate_trace(), recomputation=report.recomputation)
                self.assertEqual(run.outputs, {"score": 15})
                self.assertLessEqual(report.lower_bound, run.traffic)
                self.assertLessEqual(run.peak, 5)
                # Each group's explanation names the intermediate once, with its reader, after the counts it claims, and
                # identifies the fallback; so does the certificate's explanation of a compulsory-only result.
                self.assertEqual([group.explanation.count("Intermediates:") for group in report.groups], [1, 1, 1])  # h, score and h with score.
                self.assertIn(" Intermediates: h is made by statement h and read by score. Fallback: statement order, store and "
                              "release, which every declaration supports.", report.groups[1].explanation)
                self.assertIn("Fallback: statement order", report.certificate.explanation)
                self.assertIn("Fallback: statement order", analyze_io(fusion(2, 3, 5), capacity=4).groups[1].explanation)  # No tile.

    def test_statement_groups_are_counted_together_and_the_strongest_count_is_claimed_with_its_regime(self):
        # Dense RI-TJ, Eq. 9 of the RI paper with the transformed integrals supplied: both statements read E and V has a reader
        # per output. Each statement and the group of both have exponent one. At three words a capacity term stands above the
        # floor; from four words the floor is the answer; the report names the regime and the groups it considered.
        for capacity, rule, bound, claimed, regime in [
            (3, False, 757, "phase count of V", "capacity-limited at this capacity"),
            (4, False, 640, "compulsory floor", "compulsory traffic at this capacity"),
            (4, True, 640, "compulsory floor", "compulsory traffic at this capacity"),  # From four words the floor under either rule.
            (8, False, 640, "compulsory floor", "compulsory traffic at this capacity"),
        ]:
            with self.subTest(capacity=capacity, recomputation=rule):
                report = analyze_io(ritj(8, 8), capacity=capacity, recomputation=rule)
                self.assertEqual([group.statements for group in report.groups], [("V",), ("J",), ("V", "J")])
                self.assertEqual([proof.statements for proof in report.certificate.groups], [("V",), ("J",), ("V", "J")])
                self.assertEqual([proof.work for proof in report.certificate.groups], [512, 512, 1024])
                self.assertEqual((report.lower_bound, report.certificate.claimed), (bound, claimed))
                self.assertIn(f"regime: {regime}", report.certificate.explanation)
                self.assertIn("Groups considered: V, J and V with J.", report.certificate.explanation)
                self.assertIn("Fallback: statement order", report.certificate.explanation)
                # Each group's count bounds the whole program for any interleaving, schedules outside the grouping included; the
                # groups overlap, so their counts are combined by maximum and never summed.
                self.assertIn("Each group's count bounds the whole program for any interleaving in its scope, since every legal trace runs "
                              "that group's points; counts are combined by maximum, never summed, because groups can share transfers.",
                              report.certificate.explanation)
                self.assertEqual([(reference.group, reference.branch, reference.required_data, reference.work, reference.count)
                                  for reference in report.soap_reference],
                                 [("V", "constant_intensity", "p*i*j + i*j + p", "p*i*j", None),
                                  ("J", "constant_intensity", "p*i*j + p + i*j", "p*i*j", None),
                                  ("V;J", "constant_intensity", "p*i*j + i*j + i*j", "p*i*j", None)])
        report = analyze_io(ritj(8, 8), capacity=3, recomputation=False)
        merged = report.groups[2]
        self.assertIsNone(merged.tile)  # The reference tile is the fused statement's; no box of one statement is derived from it.
        self.assertEqual([cover.exponent for cover in merged.covers], [Fraction(3, 2), Fraction(3, 2), Fraction(1, 1), Fraction(1, 1)])  # Each member's.
        self.assertIn("Phase count of V with J: 1024 points, V 512 and J 512; at X=6 a phase holds at most 4 points, V 2 under weights "
                      "1/2, 1/2, 1/2 (exponent 3/2) and J 2 under weights 1/2, 1/2, 1/2 (exponent 3/2), summed", merged.explanation)
        self.assertIn("Full phases × marks per phase: 255 × 3 less 8 artificial charges for creating V", merged.explanation)
        self.assertIn("Raw term at X=6: 757, above the compulsory floor 640; bound 757 transfers", merged.explanation)
        self.assertIn("requires V made once; applies under this rule", merged.explanation)
        self.assertIn("Continuous reference: exponent one, so the intensity tends to 1.000 and no continuous budget exists; this is the "
                      "reference of the fused statement: its data omits V, produced inside the group and read by no statement outside "
                      "it, its work is the product of all the axes, and no box of a member is derived from its tile.", merged.explanation)
        self.assertIn("E is read by both V and J: one address can serve several members, and every load is a mark.",
                      merged.explanation)
        self.assertIn("V is created by V and read by J inside this group", merged.explanation)
        self.assertTrue(merged.explanation.endswith("Fallback: statement order, store and release, which every declaration supports."))
        self.assertIn("V is created here and read by J later", report.groups[0].explanation)
        # Each reference says which projections its data counts and what the pinned code's simplification keeps: the terms
        # within one degree of the leading one, p*i*j here, so the output p is dropped from each statement, and in the group
        # D and J, both i*j, are added; V counts as written by a statement that reduces. J reads V, which another statement
        # writes, with loops of its own that V does not index, so its reference says the pinned pass may carry one and state
        # more, instead of attributing its data to the pinned code; V and the group are settled by the declaration. The sum
        # of caps is stated with its alternative wherever it is stated.
        self.assertIn("Data p*i*j + i*j + p counts every projection outside the group; the pinned code's simplification keeps "
                      "p*i*j + i*j, dropping p for V.", report.groups[0].explanation)
        self.assertIn("Data p*i*j + p + i*j counts every projection outside the group; the pinned code's degree rule on it keeps "
                      "p*i*j + i*j, dropping p for V; the pinned pass may carry a loop of J on its read of V, counting it beyond its "
                      "size.", report.groups[1].explanation)
        self.assertIn("Data p*i*j + i*j + i*j counts every projection outside the group; the pinned code's simplification keeps "
                      "the same terms.", merged.explanation)
        self.assertEqual([reference.recorded_data for reference in report.soap_reference],
                         ["p*i*j + i*j", "p*i*j + i*j", "p*i*j + 2*i*j"])
        self.assertIn("Each member gets the full budget. A tighter joint cap must allow every split of the budget and account "
                      "for addresses shared by members.", merged.explanation)
        self.assertIn("V is incoming to this group", report.groups[1].explanation)
        self.assertIn("Raw term at X=511: 500, below the compulsory floor 640; bound 640 transfers", report.groups[1].explanation)
        # Under the default rule V may be made again, so the report keeps the floor and the compute-once family carries the count.
        report = analyze_io(ritj(8, 8), capacity=3)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (640, "compulsory floor"))
        self.assertIn("No evaluated phase count covers every trace under this rule.", report.certificate.explanation)
        self.assertIn("requires V made once; not guaranteed under this rule", report.groups[2].explanation)
        self.assertEqual((report.strategies[0].lower_bound, report.strategies[0].certificate.claimed, len(report.strategies[0].hypotheses)),
                         (757, "phase count of V", 1))

    def test_the_fused_reference_omits_the_product_and_keeps_the_reduced_output(self):
        report = analyze_io(mttkrp(8, 8, 8, 8), capacity=8)
        self.assertEqual([group.statements for group in report.groups], [("x",), ("u",), ("x", "u")])
        # The pinned code's data keeps u, whose statement reduces, and leaves out x, whose statement does not: written without
        # an accumulate edge, x is never an input of its statement.
        self.assertEqual([reference.recorded_data for reference in report.soap_reference],
                         ["j*l + k*l", "i*j*k + j*k*l + i*l", "j*l + k*l + i*j*k + i*l"])
        for group in report.groups:  # Each reference's data is settled by the declaration, so each is the pinned code's own.
            self.assertIn("the pinned code's simplification keeps", group.explanation)
        fused = report.soap_reference[2]
        self.assertEqual((fused.group, fused.statements, fused.inputs, fused.required_data, fused.work, fused.branch),
                         ("x;u", ("x", "u"), ("v", "w", "t"), "j*l + k*l + i*j*k + i*l", "i*j*k*l", "solver"))
        self.assertEqual((fused.budget, fused.lengths, fused.leading_term), (20, (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3), Fraction(2, 3)), (3072, 3072)))
        self.assertEqual(fused.intensity, (Fraction(4, 3), Fraction(4, 3)))  # S^(2/3)/3 at S=8.
        self.assertEqual([(float(low), float(high)) for low, high in fused.inner_tile], [(2.0, 2.0)] * 4)
        self.assertIn("a leading term of about 3072.000 transfers; this is the reference of the fused statement: its data omits x, "
                      "produced inside the group and read by no statement outside it", report.groups[2].explanation)

    def test_a_pair_whose_tile_cuts_the_reduction_gets_that_box_once(self):
        # MTTKRP at 8^4 and eight words. The pair's tile is 2 on every axis; the pinned code streams the reduction axis with the
        # largest side, the first on ties, so j streams and k is cut by 2. The recompute family offers that box once and the
        # reuse family not at all, i by 2 making x again in each i-block.
        p = mttkrp(8, 8, 8, 8)
        report = analyze_io(p, capacity=8)

        self.assertEqual([cut_orders(strategy.orders) for strategy in report.strategies],
                         [[], [BoxOrder("u", {"i": 2, "l": 2}, supply="x", within_step="li", reduction_sides={"k": 2})]])  # Nested as a supplied box.
        cut, = cut_orders(report.strategies[1].orders)
        data = {"t": [[[((i + 1) * (j + 2) + k) % 7 - 3 for k in range(8)] for j in range(8)] for i in range(8)],
                "v": [[(j - l) % 5 - 2 for l in range(8)] for j in range(8)], "w": [[(k + 2 * l) % 6 - 3 for l in range(8)] for k in range(8)]}
        run = replay(p, data, report.capacity, cut.trace(p), report.recomputation)
        self.assertEqual(run.cost, (9152, 8, 6144))
        self.assertEqual(run.outputs, replay(p, data, p.total_words, trace_in_statement_order(p)).outputs)

    def test_a_reference_carries_what_the_pass_may_state_beyond_its_data_as_a_field(self):
        # recorded_data is the package's own data. What the pinned pass may state beyond it, where the declaration does not
        # settle the pass's value, is a field, not a sentence a reader has to find in the explanation: a consumer reading h under
        # a loop its read does not index, and a statement of a scalar output. MTTKRP settles every access: None throughout.
        unsettled = Program({"i": 8, "k": 8, "j": 8}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
                                                      Statement(Access("h", "i"), Access("w", "ij"), Access("y", "i"), "j")], ("y",))
        self.assertEqual([(r.statements, r.recorded_data, r.beyond) for r in analyze_io(unsettled, capacity=8).soap_reference],
                         [(("h",), "i*k + k + i", None),
                          (("y",), "2*i + i*j", "the pinned pass may carry a loop of y on its read of h, counting it beyond its size"),
                          (("h", "y"), "i*k + k + 2*i + i*j",
                           "the pinned pass counts h at nothing or at its size, by the loops of y, so its data may differ")])
        scalar = Program({"i": 2, "k": 3}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
                                            Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")], ("score",))
        self.assertEqual([r.beyond for r in analyze_io(scalar, capacity=5).soap_reference],
                         [None, "the pinned pass states no data for a statement with a scalar output",
                          "the pinned pass states no data for a statement with a scalar output"])
        self.assertEqual([r.beyond for r in analyze_io(mttkrp(8, 8, 8, 8), capacity=8).soap_reference], [None, None, None])

    def test_a_pair_with_a_tile_proposes_the_supplied_box_of_its_consumer(self):
        # MTTKRP at 8^4. The pair's fused tile is read on u's free axes: 2 by 2 at eight words and 4 by 8 at sixty-four, where
        # u's own tile is 2 by 2 and 8 by 8. The report hands both tiles to the family, so at sixty-four words a stored box tries
        # one to four, seven and eight and a supplied box those and five; at eight words both tiles give one to four and no
        # order changes. The pair's tile also cuts k.
        for capacity, own, fused, cut, supplied, stored in ((8, {"i": 2, "l": 2}, {"i": 2, "l": 2}, {"k": 2}, [1, 2, 3, 4], [1, 2, 3, 4]),
                                                            (64, {"i": 8, "l": 8}, {"i": 4, "l": 8}, {"k": 4}, [1, 2, 3, 4, 5, 7, 8], [1, 2, 3, 4, 7, 8])):
            with self.subTest(capacity=capacity):
                report = analyze_io(mttkrp(8, 8, 8, 8), capacity=capacity)
                self.assertEqual([group.tile for group in report.groups],
                                 [None, BoxOrder("u", own), BoxOrder("u", fused, supply="x", reduction_sides=cut)])
                boxes = [order for order in report.strategies[1].orders if isinstance(order, BoxOrder)]
                self.assertEqual([sorted({order.sides["i"] for order in boxes if bool(order.supply) == kind}) for kind in (True, False)],
                                 [supplied, stored])
                self.assertIn("the fused tile proposes a box of u supplying x[j,k,l]", report.groups[2].explanation)

    def test_no_single_member_boxes_a_group_of_three_even_with_an_attaining_tile(self):
        # C is also a final output, so its zero-weight projection prevents equality for the triple.
        chain = Program({"i": 8, "j": 8, "k": 8, "m": 8}, [Statement(Access("A", "im"), Access("B", "mk"), Access("C", "ik"), "m"),
                                                         Statement(Access("C", "ik"), Access("D", "kj"), Access("P", "ij"), "k"),
                                                         Statement(Access("P", "ij"), Access("w", "j"), Access("y", "i"), "j")], ("C", "y"))
        report = analyze_io(chain, capacity=64)
        self.assertIsNone(report.soap_reference[5].inner_tile)
        self.assertEqual([(group.statements, group.tile) for group in report.groups],
                         [(("C",), BoxOrder("C", {"i": 8, "k": 8})), (("P",), BoxOrder("P", {"i": 8, "j": 8})), (("y",), None),
                           (("C", "P"), None), (("P", "y"), None), (("C", "P", "y"), None)])
        # Even with an attaining tile (a five-cycle, five shares of 16 at
        # X=80), no single box of a member runs all three statements.
        cycle = Program(dict(i=2, j=2, k=2, m=2, n=2), (
            chain.statement("C"), chain.statement("P"),
            Statement(Access("P", "ij"), Access("w", "jn"), Access("y", "in"), "j")), ("y",))
        report = analyze_io(cycle, 48)
        self.assertEqual([float(high) for _, high in report.soap_reference[-1].inner_tile], [4] * 5)
        self.assertIsNone(report.groups[-1].tile)

    def test_a_short_extent_hides_no_tie_in_the_reduction_sides(self):
        # MTTKRP at (8, 2, 8, 8) and sixty-four words. The pair's tile reads four on j and on k, and j's extent of two clips its
        # side for execution only: the pinned code also chooses the axis it streams before any extent enters. Ranking clipped
        # sides streamed k and cut the whole j extent into one block, the uncut box's own trace at peak 102, which does not fit.
        # The tile streams j and cuts k by four, and the recompute family offers that box once. Replayed with signed data under
        # permission for x it moves 896 transfers in 46 words and gives the direct index sums. It is a candidate, not a winner:
        # an uncut supplied box fits at 464 transfers, and the strict rule refuses the cut box, i by 4 making x again in
        # each i-block. An axis of one value streams just the same.
        p = mttkrp(8, 2, 8, 8)
        report = analyze_io(p, capacity=64)
        self.assertEqual(report.lower_bound, 272)  # The compulsory floor: no count rises above it.
        self.assertEqual(report.groups[2].tile, BoxOrder("u", {"i": 4, "l": 8}, supply="x", reduction_sides={"k": 4}))
        self.assertIn("the tile also cuts k by 4, j streaming as the reduction axis with the largest side", report.groups[2].explanation)
        self.assertEqual(analyze_io(mttkrp(8, 1, 8, 8), capacity=64).groups[2].tile.reduction_sides, {"k": 4})
        cut = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"k": 4})  # Nested as every supplied box is.
        self.assertEqual([cut_orders(strategy.orders) for strategy in report.strategies], [[], [cut]])
        self.assertIn(BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li"), report.strategies[1].orders)  # Uncut beside it.
        # Four values of k in each j are one block: a run of consecutive steps of the declared order, so each word's steps come in order.
        self.assertEqual([(len(block), sorted({p.reduction_step(q) for q in block if q.statement == "u"})) for block in cut.boxes(p)],
                         [(160, [s, s + 1, s + 2, s + 3]) for s in (0, 4, 8, 12)] * 2)
        steps = {}
        for q in cut.trace(p):
            if isinstance(q, Point) and q.statement == "u":
                steps.setdefault((q.indices[0], q.indices[3]), []).append(p.reduction_step(q))
        self.assertEqual(sorted(steps.values()), [list(range(16))] * 64)
        data = {"t": [[[i + 2 * j - k for k in range(8)] for j in range(2)] for i in range(8)],
                "v": [[j - l for l in range(8)] for j in range(2)], "w": [[k + 2 * l for l in range(8)] for k in range(8)]}
        direct = [[sum(data["t"][i][j][k] * data["v"][j][l] * data["w"][k][l] for j in range(2) for k in range(8))
                   for l in range(8)] for i in range(8)]
        self.assertTrue(min(map(min, direct)) < 0 < max(map(max, direct)))  # The check would notice a wrong sign.
        run = replay(p, data, 64, cut.trace(p), {"x": True})
        self.assertEqual((run.outputs, run.traffic, run.peak, run.updates), ({"u": direct}, 896, 46, p.work + 128))
        with self.assertRaisesRegex(ValueError, "unsaved"):
            replay(p, data, 64, cut.trace(p), False)
        uncut = BoxOrder("u", {"i": 8, "l": 4}, supply="x", hold={"w": "jk"}, within_step="li")
        self.assertIn(uncut, report.strategies[0].orders)
        self.assertEqual(replay(p, None, 64, uncut.trace(p), False).cost, (464, 46, p.work))
        # Count and replay the whole family's selection on a small shape with the same tie.
        small = analyze_io(mttkrp(2, 2, 8, 2), capacity=64)
        inputs = {"t": data["t"][:2], "v": [row[:2] for row in data["v"]], "w": [row[:2] for row in data["w"]]}
        selected = replay(small.program, inputs, small.capacity, small.candidate_trace(), small.recomputation)
        self.assertEqual((selected.outputs, selected.cost), ({"u": [row[:2] for row in direct[:2]]}, (56, 24, 96)))

    def test_a_full_inner_side_keeps_only_distinct_reduction_blocks(self):
        # The reference streams j. Covering all of k still gives one block per j, unless j has only one value.
        report = analyze_io(mttkrp(8, 8, 2, 8), capacity=64)
        cut = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"j": 1})
        self.assertEqual([cut_orders(strategy.orders) for strategy in report.strategies], [[], [cut]])
        self.assertIn(BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li"), report.strategies[1].orders)
        self.assertIn("the reference streams j and spans all of k", report.groups[2].explanation)
        self.assertIn("the cut box requires permission to repeat x", report.groups[2].explanation)
        single = analyze_io(mttkrp(8, 1, 2, 8), capacity=64)
        self.assertEqual([cut_orders(strategy.orders) for strategy in single.strategies], [[], []])

    def test_a_full_side_uses_the_nearest_varying_outer_index(self):
        # j and k tie above m. A full k block is one (j,m) tuple, even if m has just one value.
        for m, axis in ((1, "j"), (2, "m")):
            with self.subTest(m=m):
                p = Program(dict(i=2, j=3, m=m, k=2, l=3), (
                    Statement(Access("v", "jml"), Access("w", "kml"), Access("x", "jmkl"), ""),
                    Statement(Access("t", "ijmk"), Access("x", "jmkl"), Access("u", "il"), "jmk")), ("u",))
                tile = analyze_io(p, 64).groups[-1].tile
                full = BoxOrder("u", {"i": 2, "l": 3}, supply="x", reduction_sides={"k": 2})
                self.assertEqual(tile.reduction_sides, {axis: 1})
                self.assertEqual(list(tile.trace(p)), list(full.trace(p)))

    @extended
    def test_a_full_inner_side_preserves_the_cheaper_outer_partition(self):
        # At S=64 the four reduction sides tie at two. Holding the full 2×4 output box for all 64 steps needs
        # 80 words. Releasing it after each j fits in 48; omitting this order used to cost 344 instead of 296.
        p = four_axis()
        rng = Random(42)

        def signed(*shape):
            """Fill a tensor with small signed integers."""
            return [signed(*shape[1:]) for _ in range(shape[0])] if shape else rng.randint(-3, 3)

        v, w, t = signed(2, 2, 4), signed(2, 8, 4), signed(2, 2, 2, 2, 8)
        direct = [[sum(t[i][j][k][h][m] * v[j][h][l] * w[k][m][l]
                       for j, k, h, m in product(range(2), range(2), range(2), range(8)))
                   for l in range(4)] for i in range(2)]
        for rule in (False, True):
            with self.subTest(recomputation=rule):
                report = analyze_io(p, 64, recomputation=rule)
                self.assertEqual(report.lower_bound, 216)  # The compulsory floor, under either rule.
                chosen = report.candidate()
                self.assertEqual(chosen.counted.cost, (296, 48, 768))
                self.assertEqual(chosen.order.reduction_sides, {"j": 1})
                self.assertEqual(list(chosen.order.blocks(p)), [range(32), range(32, 64)])
                run = replay(p, {"v": v, "w": w, "t": t}, 64, report.candidate_trace(), report.recomputation)
                self.assertEqual((run.outputs, run.reads, run.writes, run.peak, run.updates), ({"u": direct}, 280, 16, 48, p.work))

    def test_the_reduction_axis_with_the_largest_side_streams_whatever_the_declared_order(self):
        # A product of two inputs reduced by its only reader over two axes of different reference sides: x[j,l,n] = v[n] w[j,l],
        # then u[i,j] = sum over l and n of x[j,l,n] t[i,l], with l declared outside n. At sixteen words the pair's tile reads
        # 2.31 on l and 10.67 on n, so n streams although it is declared inside l, and l, the outermost reduction axis, is cut
        # by two. Ranking clipped sides tied them at n's extent of two and cut n at its whole extent instead, a block in each l.
        # Boxed whole in i and j, the cut box repeats no point, so both families offer it and the strict rule accepts it: legal
        # at 68 transfers in 11 words, where the plain box attains the compulsory floor.
        p = Program(dict(i=2, j=2, l=8, n=2), (
            Statement(Access("v", "n"), Access("w", "jl"), Access("x", "jln"), ""),
            Statement(Access("x", "jln"), Access("t", "il"), Access("u", "ij"), "ln")), ("u",))
        report = analyze_io(p, capacity=16)
        pair = next(group for group in report.groups if group.statements == ("x", "u"))
        self.assertEqual(pair.tile, BoxOrder("u", {"i": 2, "j": 2}, supply="x", reduction_sides={"l": 2}))
        cut = BoxOrder("u", {"i": 2, "j": 2}, supply="x", within_step="ji", reduction_sides={"l": 2})
        self.assertEqual([cut_orders(strategy.orders) for strategy in report.strategies], [[cut], [cut]])
        data = {"v": [3, -2],
                "w": [[(j + 1) * (l % 4) - 2 for l in range(8)] for j in range(2)],
                "t": [[(2 - i) * (l % 3) - 1 for l in range(8)] for i in range(2)]}
        self.assertEqual([[sum(data["v"][n] * data["w"][j][l] * data["t"][i][l] for l in range(8) for n in range(2))
                           for j in range(2)] for i in range(2)], [[-4, 4], [0, -2]])  # The direct index sums, of both signs.
        run = replay(p, data, 16, cut.trace(p), False)
        self.assertEqual((run.outputs, run.traffic, run.peak, run.updates), ({"u": [[-4, 4], [0, -2]]}, 68, 11, p.work))
        selected = replay(p, data, report.capacity, report.candidate_trace(), report.recomputation)
        self.assertEqual((selected.outputs, selected.cost), (run.outputs, (38, 11, p.work)))  # The compulsory floor.
        # When l is completely covered there is no outer axis, hence no second block.
        small = Program(dict(i=2, j=2, l=2, n=2), p.statements.values(), p.outputs)
        self.assertEqual(analyze_io(small, 16).groups[-1].tile.reduction_sides, {})

    def test_the_finite_counts_show_the_raw_terms_even_when_the_floor_wins(self):
        # For u at 2^4 the phase-local term and the term at the reference budget both lose to 20.
        # At 3^4 the conditional term beats the floor, but the strongest applicable term still loses.
        for n, floor, mixed, local, reference in (
                (2, 20, (12, 4), (19, 11, "below"), -8),
                (3, 54, (15, 28), (14, 60, "above"), 21),
                (4, 112, (21, 91), (19, 198, "above"), 112)):
            with self.subTest(n=n):
                report = analyze_io(mttkrp(n, n, n, n), 8)
                self.assertEqual((report.lower_bound, report.certificate.claimed), (floor, "compulsory floor"))
                self.assertIn(f"largest applicable capacity term is {mixed[1]} transfers at X={mixed[0]} (mixed count of u)",
                              report.certificate.explanation)
                counts, continuous = report.groups[1].explanation.split("Continuous reference:")
                self.assertIn(f"Raw term at X={local[0]}: {local[1]}, {local[2]} the compulsory floor {floor}; "
                              f"bound {max(local[1], floor)} transfers. The term is conditional", counts)
                self.assertIn(f"Raw term at X=24: {reference}, {'equal to' if reference == floor else 'below'} "
                              f"the compulsory floor {floor}; bound {floor} transfers. The term requires x made once; not guaranteed under this rule",
                              continuous)

    def test_the_report_claims_the_strongest_count_that_covers_every_trace_under_its_rule(self):
        # The mixed count needs no premise, so under a rule that permits x to repeat it is claimed where the compute-once count
        # cannot be; under the strict rule the compute-once count is the stronger. The phase-local count is carried, never claimed.
        report = analyze_io(mttkrp(8, 8, 8, 8), capacity=8)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (1551, "mixed count of u"))
        for rule in (False, {}):
            strict = analyze_io(mttkrp(8, 8, 8, 8), capacity=8, recomputation=rule)
            self.assertEqual((strict.lower_bound, strict.certificate.claimed), (2498, "phase count of u"))
        proof = report.certificate.groups[1]
        self.assertEqual([(count.value, count.scope) for count in (proof.mixed, proof.phase_local)],
                         [(1551, EVERY_TRACE), (3212, Scope(phase_local=PhaseLocal("x", 19)))])
        self.assertIn("Raw term at X=19: 1551, above the compulsory floor 704; bound 1551 transfers. The term applies under every rule",
                      report.groups[1].explanation)
        self.assertIn("bound 3212 transfers. The term is conditional on every consumed x being made in its consumer's counting phase at X=19",
                      report.groups[1].explanation)
        self.assertIn("Selected lower bound: 1551 transfers (mixed count of u)", report.certificate.explanation)
        self.assertIn("This rule permits x to repeat.", report.certificate.explanation)
        reuse = report.strategies[0].certificate
        self.assertIn("Selected lower bound: 2498 transfers (phase count of u)", reuse.explanation)
        self.assertIn("Every point must execute once.", reuse.explanation)

    def test_a_term_equal_to_the_floor_leaves_the_floor_claimed(self):
        # GEMM 4^3 at seven words: the strongest count, 48 at X=19, equals the compulsory floor, so it adds nothing and the
        # floor keeps its name.
        report = analyze_io(gemm(4, 4, 4), capacity=7)
        count, _ = report.certificate.groups[0].claim(frozenset())
        self.assertEqual((count.term, count.budget, report.lower_bound), (48, 19, 48))
        self.assertEqual(report.certificate.claimed, "compulsory floor")
        self.assertIn("Selected lower bound: 48 transfers (compulsory floor); regime: compulsory traffic", report.certificate.explanation)

    def test_the_family_reads_an_input_again_below_the_threshold_and_attains_the_floor_at_it(self):
        # GEMM 2^3: twelve transfers are compulsory and six words are the exhaustive threshold (tests/test_exact.py). At six words
        # the selection attains them. At five no legal order can, and the family's best moves sixteen without computing twice.
        program = gemm(2, 2, 2)
        inputs = {"A": [[1, -2], [3, 4]], "B": [[5, -6], [7, 8]]}
        for capacity, reads, peak in ((5, 12, 4), (6, 8, 6)):
            with self.subTest(capacity=capacity):
                report = analyze_io(program, capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed), (12, "compulsory floor"))
                run = replay(program, inputs, capacity, report.candidate_trace(), report.recomputation)
                self.assertEqual(run.outputs, {"C": [[-9, -22], [43, 14]]})
                # Only the four final stores: the extra loads at five words cannot be reloaded partial sums.
                self.assertEqual((run.reads, run.writes, run.peak, run.updates), (reads, 4, peak, 8))

    def test_a_cut_and_its_compute_once_proof_depend_on_the_permission_for_that_product(self):
        # A permission about another tensor leaves the count about x covering every trace under the rule.
        x, u = mttkrp(8, 8, 8, 8).statements.values()
        beside = Program(dict(i=8, j=8, k=8, l=8, n=4), (
            x, u, Statement(Access("d", "in"), Access("e", "n"), Access("y", "i"), "n"),
            Statement(Access("y", "i"), Access("m", "i"), Access("z", ""), "i")), ("u", "z"))
        for rule, expected in (({"y": True}, (2498, "phase count of u")), ({"y": True, "x": True}, (1551, "mixed count of u"))):
            with self.subTest(rule=rule):
                other = analyze_io(beside, capacity=8, recomputation=rule)
                self.assertEqual((other.lower_bound, other.certificate.claimed), expected)
                pair = next(group for group in other.groups if group.statements == ("x", "u"))
                allowed = rule.get("x", False)
                self.assertIn("the cut box requires permission to repeat x, " + ("granted" if allowed else "denied"), pair.explanation)
                self.assertIn("each block makes its own supply of x", pair.explanation)
                consumer = next(group for group in other.groups if group.statements == ("u",))
                self.assertIn("requires x made once; " + ("not guaranteed" if allowed else "applies") + " under this rule",
                              consumer.explanation)
                self.assertIn("x may be remade" if allowed else "x must be made once", consumer.explanation)
                cuts = cut_orders(o for s in other.strategies for o in s.orders)
                self.assertEqual(len(cuts), int(allowed))
        # A permission about y must not admit a narrow i box remaking x, even
        # in the recompute family. Exercise selection as well as the bound.
        tiny = Program(dict(i=2, j=2, k=2, l=2, n=2), beside.statements.values(), beside.outputs)
        report = analyze_io(tiny, 10, recomputation={"y": True})
        run = replay(tiny, None, 10, report.candidate_trace("recompute"), report.recomputation)
        self.assertEqual((run.traffic, run.updates), (37, tiny.work))

    def test_both_operand_maps_determine_whether_the_uncut_box_repeats_its_supply(self):
        # The second read can send the same x word to another box even though the first fixes i and j. The prescribed work is 36.
        for axes, updates, repeats in (("ijk", 36, False), ("jik", 44, True)):
            p = Program(dict(i=3, j=3, k=2), (
                Statement(Access("a", "ik"), Access("b", "kj"), Access("x", "ijk"), ""),
                Statement(Access("x", "ijk"), Access("x", axes), Access("u", "ij"), "k")), ("u",))
            for rule in (False, True):
                with self.subTest(second=axes, recomputation=rule):
                    report = analyze_io(p, 8, recomputation=rule)
                    group = report.groups[-1]
                    once = not repeats
                    premise = "makes each x once" if once else "requires permission to repeat x, " + ("granted" if rule else "denied")
                    self.assertIn(f"supplying x[i,j,k] and x[{','.join(axes)}]", group.explanation)
                    self.assertIn(f"the uncut box {premise}", group.explanation)
                    boxes = [o for o in report.strategies[-1].orders
                             if isinstance(o, BoxOrder) and o.supply == "x" and o.sides == {"i": 2, "j": 2}]
                    self.assertEqual(len(boxes), int(once or rule))
                    if boxes:
                        self.assertEqual(replay(p, None, 8, boxes[0].trace(p), rule).updates, updates)

    def test_the_certificate_checks_the_mixed_count_by_arithmetic(self):
        # Listed on the certificate: each supply class's accesses in the consumer's coordinates, the certified cover kept and
        # its floor at the budget, then the phases and the marks. A checker covers the axes from the accesses and weights and
        # multiplies; nothing is derived again.
        proof = analyze_io(mttkrp(8, 8, 8, 8), capacity=8).certificate.groups[1]
        mixed = proof.mixed
        made, arriving = mixed.classes
        self.assertEqual((made.roles, made.cover.weights, made.cap, made.correspondence),
                         ((Access("t", "ijk"), Access("v", "jl"), Access("w", "kl"), Access("u", "il")),
                          (Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)), 14, (("j", "j"), ("k", "k"), ("l", "l"))))
        self.assertEqual((arriving.roles, arriving.cover.weights, arriving.cap),
                         ((Access("t", "ijk"), Access("x", "jkl"), Access("u", "il")), (Fraction(1, 2),) * 3, 15))
        for charged in mixed.classes:  # Every consumer axis is covered to at least one by the accesses that read it.
            self.assertTrue(all(sum(weight for access, weight in zip(charged.roles, charged.cover.weights) if axis in access.axes) >= 1
                                for axis in "ijkl"), charged.roles)
        self.assertEqual((sum(charged.cap for charged in mixed.classes), mixed.cap, mixed.cap * mixed.full_phases + mixed.last_phase, proof.work),
                         (29, 29, 4096, 4096))
        self.assertEqual((mixed.budget - mixed.capacity) * mixed.full_phases - mixed.artificial, mixed.value)
        group = analyze_io(mttkrp(8, 8, 8, 8), 8).groups[1]
        self.assertIn(made.cover, group.covers)
        self.assertIn("weights 2/3, 1/3, 1/3, 1/3 on (t, v, w, u)", group.explanation)
        self.assertIn("exponent 5/3", group.explanation)

    def test_tiny_mttkrp_selection_misses_the_ten_word_optimum_but_attains_the_eleven_word_floor(self):
        # tests/test_exact.py rules out 20 at ten words even with recomputation.
        # tests/test_mttkrp.py replays the separate 21- and 20-transfer witnesses.
        program = mttkrp(2, 2, 2, 2)
        inputs = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]],
                  "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
        for capacity, optimum, excess in ((10, 21, 3), (11, 20, 0)):
            for rule in (False, True):
                with self.subTest(capacity=capacity, recomputation=rule):
                    report = analyze_io(program, capacity, recomputation=rule)
                    chosen = report.candidate()
                    self.assertIsInstance(chosen, Candidate)
                    run = replay(program, inputs, capacity, report.candidate_trace(), rule)
                    self.assertEqual(run.outputs, {"u": [[58, 39], [67, 49]]})
                    self.assertEqual(report.lower_bound, 20)
                    self.assertEqual(chosen.counted.cost, run.cost)
                    self.assertEqual(run.cost, (optimum + excess, capacity, 24))

    @extended
    def test_an_order_boxing_each_member_fits_where_one_boxed_statement_does_not(self):
        # RI-TJ at three and four words. An order boxing one statement runs the other whole, and either whole needs 64 words, so
        # nothing of that family fits. V in single-p boxes and then J in single-point boxes fits three words under either rule
        # and replays the declared J; at four words six such orders fit and the best moves 1,608: p by 2 halves the reads of D
        # and a J box of two halves the reads of V, the tie with i by 2, j by 1 going to the earlier order.
        ones = [[1] * 8 for _ in range(8)]
        for capacity, rule, traffic, peak, label in (
                (3, True, 2120, 3, "V in boxes of p by 1, then J in boxes of i by 1, j by 1"),
                (3, False, 2120, 3, "V in boxes of p by 1, then J in boxes of i by 1, j by 1"),
                (4, True, 1608, 4, "V in boxes of p by 2, then J in boxes of i by 1, j by 2"),
                (4, False, 1608, 4, "V in boxes of p by 2, then J in boxes of i by 1, j by 2")):
            with self.subTest(capacity=capacity, recomputation=rule):
                report = analyze_io(ritj(8, 8), capacity=capacity, recomputation=rule)
                chosen = report.candidate()
                self.assertIsInstance(chosen, Candidate)
                self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak, chosen.counted.updates),
                                 (label, traffic, peak, 1024))
                self.assertEqual(replay(ritj(8, 8), {"E": [ones for _ in range(8)], "D": ones}, capacity, report.candidate_trace(),
                                        recomputation=report.recomputation).outputs, {"J": [[512] * 8 for _ in range(8)]})

    def test_an_unread_intermediate_is_created_and_never_stored(self):
        # An intermediate that no statement reads is created and dropped: no order of the report stores it, under either rule
        # and either statement order, and the group producing it says so.
        unread = Program({"i": 2, "k": 2}, [Statement(Access("A", "ik"), Access("B", "k"), Access("h", "i"), "k"),
                                           Statement(Access("v", "k"), Access("w", "k"), Access("y", "k"), "")], ("y",))
        for release in (True, False):
            for rule in (True, False):
                trace = trace_in_statement_order(unread, release=release)
                run = replay(unread, None, unread.total_words, trace, recomputation=rule)
                self.assertEqual((run.writes, run.traffic), (unread.tensors["y"].size, unread.compulsory))  # Only y is stored.
        report = analyze_io(unread, capacity=4)
        self.assertIn("Projected words: A and B are inputs, loaded; h is created here and read by no statement, so no order of "
                      "the report stores it.", report.groups[0].explanation)

    def test_an_output_read_inside_a_group_still_requires_a_final_store(self):
        # A final output that a later statement also reads joins both statements in a group that produces and reads it. The
        # group must still store it, so the fused statement's data keeps it and no box can remake it as a supply.
        joined = Program({"i": 2, "k": 2, "j": 2}, [Statement(Access("A", "ik"), Access("B", "ki"), Access("C", "i"), "k"),
                                                   Statement(Access("C", "i"), Access("D", "ij"), Access("E", "i"), "j")], ("C", "E"))
        report = analyze_io(joined, capacity=4)
        self.assertIsNone(report.groups[2].tile)
        self.assertIn("Projected words: A and B are inputs, loaded; C is created here and read by E later and is a final output, "
                      "stored at least once.", report.groups[0].explanation)
        self.assertIn("Projected words: D is an input, loaded; C is incoming, a final output made outside this group and retained or loaded "
                      "here; E is a final output, stored at least once.", report.groups[1].explanation)
        self.assertIn("Projected words: A, B and D are inputs, loaded; C is created by C and read by E inside this group and is "
                      "a final output, stored at least once; E is a final output, stored at least once.", report.groups[2].explanation)
        self.assertIn("its data omits nothing the group produces, its work is the product of all the axes, and no box of a member "
                      "is derived from its tile", report.groups[2].explanation)
        self.assertEqual(report.soap_reference[2].required_data, "i*k + k*i + i + i*j + i")  # C stays: the group stores it.
        self.assertEqual(report.soap_reference[2].recorded_data, "2*i*k + 2*i + i*j")  # One entry for C, which E reads and C accumulates.
        self.assertIn("Data i*k + k*i + i counts every projection outside the group; the pinned code's simplification keeps the "
                      "same terms.", report.groups[0].explanation)
        self.assertIn("Data i + i*j + i counts every projection outside the group; the pinned code's degree rule on it keeps the "
                      "same terms; the pinned pass may carry a loop of E on its read of C, counting it beyond its size.",
                      report.groups[1].explanation)
        self.assertEqual(report.groups[2].explanation.count("the pinned pass"), 1)
        self.assertIn("Data i*k + k*i + i + i*j + i counts every projection outside the group; the pinned code's degree rule on "
                      "it keeps the same terms; the pinned pass counts C at nothing or at its size, by the loops of E, so its "
                      "data may differ.", report.groups[2].explanation)
        self.assertIn("reads each word of A, B and D at least once and stores each word of C and E at least once: 16 transfers",
                      report.certificate.explanation)
        inputs = {"A": [[1, 2], [-1, 0]], "B": [[2, 1], [3, -1]], "D": [[3, -1], [1, 2]]}
        run = replay(joined, inputs, 4, report.candidate_trace(), report.recomputation)
        self.assertEqual((run.outputs, run.writes), ({"C": [8, -1], "E": [16, -3]}, 4))

    def test_an_intermediate_read_outside_the_group_stays_in_its_fused_reference(self):
        report = analyze_io(fan_out(), capacity=4)
        producer = next(group for group in report.groups if group.statements == ("h", "y"))
        fused = next(reference for reference in report.soap_reference if reference.statements == ("h", "y"))
        self.assertEqual(fused.required_data, "i*k + k*j + i*j + j + i")  # z still needs h.
        self.assertIsNone(producer.tile)
        self.assertIn("h is created by h and read by y inside this group and by z outside it", producer.explanation)
        self.assertIn("h may be remade", producer.explanation)
        self.assertIn("Data i*k + k*j + i*j + j + i counts every projection outside the group; the pinned code's simplification "
                      "keeps the same terms.", producer.explanation)  # Every loop of y indexes h[i,j], so no dimension can be carried.

    def test_repeated_projections_are_recorded_by_occurrence_and_charged_by_address(self):
        # Three occurrences of i*j: a twice, then the reduction-free output x. The pinned data keeps just one a.
        p = Program(dict(i=2, j=3), [Statement(Access("a", "ij"), Access("a", "ij"), Access("x", "ij"), "")], ("x",))
        report = analyze_io(p, 3)
        reference, = report.soap_reference
        group, = report.groups
        self.assertEqual((reference.required_data, reference.recorded_data), ("i*j + i*j + i*j", "i*j"))
        self.assertIn("keeps i*j, dropping i*j for a and i*j for x", group.explanation)
        self.assertEqual(group.bound.charged, (("a", Fraction(2, 3)), ("x", Fraction(1, 3))))
        self.assertIn("union of addresses", group.explanation)

    def test_an_external_term_does_not_count_an_internal_product_of_the_same_size(self):
        p = Program(dict(i=2, k=3), (
            Statement(Access("A", "ik"), Access("B", "k"), Access("x", "ik"), ""),
            Statement(Access("x", "ik"), Access("A", "ik"), Access("U", "i"), "k")), ("U",))
        report = analyze_io(p, 3)
        self.assertEqual(report.soap_reference[-1].recorded_data, "i*k + k + i")
        self.assertIn("Data i*k + k + i counts every projection outside the group; the pinned code's simplification "
                      "keeps the same terms.", report.groups[-1].explanation)

    def test_where_the_declaration_does_not_settle_the_pinned_data_the_report_names_what_the_pass_may_state(self):
        # The pinned pass attaches dimensions to a read from its SDFG's loops, which the declaration does not settle. Where it
        # could state a data other than the package's, a reference attributes its own to the degree rule alone and names what
        # the pass may state; where the declaration settles every access, it says the pinned code's simplification keeps them.
        chain = Program({"i": 2, "k": 3, "j": 2}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
                                                    Statement(Access("h", "i"), Access("w", "ij"), Access("y", "i"), "j")], ("y",))
        report = analyze_io(chain, capacity=4)
        self.assertIn("Data i*k + k + i counts every projection outside the group; the pinned code's simplification keeps the "
                      "same terms.", report.groups[0].explanation)
        self.assertIn("Data i + i*j + i counts every projection outside the group; the pinned code's degree rule on it keeps the "
                      "same terms; the pinned pass may carry a loop of y on its read of h, counting it beyond its size.",
                      report.groups[1].explanation)  # The pass itself states 2*i*j + 2*i for y alone: the reproduction drives it.
        self.assertIn("Data i*k + k + i*j + i counts every projection outside the group; the pinned code's degree rule on it keeps "
                      "i*k + k + 2*i + i*j, counting h at its output size; the pinned pass counts h at nothing or at its size, by "
                      "the loops of y, so its data may differ.", report.groups[2].explanation)
        # A scalar output: the pass builds no statement for it, so a reference of it, or of a group holding it, attributes
        # nothing to the pinned code.
        report = analyze_io(weighted, capacity=5)
        self.assertIn("Data i + i + 1 counts every projection outside the group; the pinned code's degree rule on it keeps the "
                      "same terms; the pinned pass states no data for a statement with a scalar output.", report.groups[1].explanation)
        self.assertIn("the pinned pass states no data for a statement with a scalar output", report.groups[2].explanation)

    def test_a_group_all_of_whose_accesses_are_its_own_intermediate_records_nothing_and_says_the_pass_may_state_no_data(self):
        # x[i] = x[i]·x[i] from the free zero, then y[i] = x[i] + x[i]: no array is read from slow memory, and the group of both
        # makes and reads x inside it, no member reducing, so the pinned pass has no entry to sum for it. The reference once
        # raised on the empty maximum of its recorded data; it now records nothing for the group and says the pass may state
        # no data for it, as it does for a scalar output, and the report's explanation carries the phrases that say so. Each
        # statement alone is read as before, and the candidate replays y = 0.
        square = Statement(output=Access("x", "i"), operands=(Access("x", "i"), Access("x", "i")), reduction="", function=lambda a, b: a * b)
        double = Statement(output=Access("y", "i"), operands=(Access("x", "i"),), reduction="", function=lambda a: a + a)
        p = Program({"i": 3}, [square, double], ("y",))
        report = analyze_io(p, capacity=2)
        self.assertEqual([group.statements for group in report.groups], [("x",), ("y",), ("x", "y")])
        self.assertEqual([(r.required_data, r.recorded_data) for r in report.soap_reference], [("i + i + i", "i"), ("i + i", "i"), ("i", "0")])
        self.assertEqual(report.soap_reference[2].beyond, "the pinned pass has no entry to sum for a group whose every access is to an intermediate it "
                                                          "makes and reads inside, so it may state no data for it")
        for phrase in ("Data i counts every projection outside the group", "keeps 0", "dropping i for y", "no entry to sum", "may state no data"):
            self.assertIn(phrase, report.groups[2].explanation)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (3, "compulsory floor", 3))
        self.assertEqual(replay(p, {}, 2, report.candidate_trace(), report.recomputation).outputs, {"y": [0, 0, 0]})

    def test_a_program_with_no_input_answers_with_its_stores_alone(self):
        # x = x·x from the free zero, a program with no input: every array is written inside and none is read from slow memory.
        # The report once raised on the joined name of the empty input list; it now claims the floor, x's one store, says at both
        # seams that no word is read, and its candidate replays the output 0 in one word. With an axis the floor is the stores of
        # x alone, 3.
        square = Statement(output=Access("x", ""), operands=(Access("x", ""), Access("x", "")), reduction="", function=lambda a, b: a * b)
        report = analyze_io(Program({}, [square], ("x",)), capacity=1)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.input_words, report.certificate.output_words),
                         (1, "compulsory floor", 0, 1))
        self.assertIn("No array is read, and every legal trace stores each word of x at least once: 1 transfer is compulsory.",
                      report.certificate.explanation)
        self.assertIn("Compulsory floor 1: read no word and store each final output once (x 1 word).", report.groups[0].explanation)
        self.assertIn("Projected words: x is a final output, stored at least once.", report.groups[0].explanation)
        chosen = report.candidate()
        self.assertEqual((chosen.counted.cost, replay(Program({}, [square], ("x",)), {}, 1, report.candidate_trace()).outputs), ((1, 1, 1), {"x": 0}))
        squares = Statement(output=Access("x", "i"), operands=(Access("x", "i"),), reduction="", function=lambda a: a * a)
        report = analyze_io(Program({"i": 3}, [squares], ("x",)), capacity=1)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.input_words, report.certificate.output_words),
                         (3, "compulsory floor", 0, 3))
        self.assertIn("No array is read, and every legal trace stores each word of x at least once: 3 transfers are compulsory.",
                      report.certificate.explanation)

    def test_a_reducing_statement_without_a_free_axis_gets_its_reference_and_no_box(self):
        # s = sum_{k,l} A[k] B[l]: the exponent is two, but the scalar needs a word even with weight zero.
        # Nothing is cut, both lengths streaming in the reduction's order, so no box is derived or offered and the report
        # answers with a no-fit below six words, where the statement orders hold A and B from first to last touch, and with the
        # statement order at six.
        outer = Program({"k": 4, "l": 4}, [Statement(Access("A", "k"), Access("B", "l"), Access("s", ""), "kl")], ("s",))
        report = analyze_io(outer, capacity=6)
        self.assertIsInstance(analyze_io(outer, capacity=5).candidate(), NoFit)
        # Where nothing generated fits, a candidate trace is refused, naming each order's peak and the words resident there.
        with self.assertRaisesRegex(ValueError, r"no candidate trace at 5 words: no generated order fits: statement order, store and "
                                                r"release peaks at 6 words with A\[0\], B\[0\], B\[1\], B\[2\], B\[3\], s\[\] resident; "):
            analyze_io(outer, capacity=5).candidate_trace()
        self.assertEqual((report.soap_reference[0].branch, report.groups[0].tile), ("solver", None))
        self.assertIn("no certified attaining tile", report.groups[0].explanation)
        self.assertIn("no box is derived, the statement having no free axis to cut", report.groups[0].explanation)
        self.assertFalse(any(isinstance(order, BoxOrder) for order in candidate_orders(outer, "reuse")))
        self.assertEqual((report.candidate().order.label, report.candidate().counted.traffic), ("statement order, store and release", outer.compulsory))
        run = replay(outer, {"A": [1, 2, 3, 4], "B": [1, -1, 2, 0]}, 6, report.candidate_trace())
        self.assertEqual((run.outputs, run.traffic), ({"s": 10 * 2}, outer.compulsory))

    def test_the_fallback_is_replayed_beside_the_selection_at_the_same_capacity(self):
        # The tiny fusion optimum is 14 transfers at six words; under either rule the report claims 14 and its selection attains it,
        # while the fallback, which stores h and loads it back, costs 22. Where no derived order fits, the fallback's replay says why.
        for rule in (True, False):
            report = analyze_io(fusion(2, 2, 2), capacity=6, recomputation=rule)
            self.assertEqual((report.lower_bound, report.certificate.claimed, report.candidate().counted.cost), (14, "compulsory floor", (14, 6, 12)))
        fallback = report.fallback
        self.assertIsInstance(fallback, Candidate)
        self.assertEqual((fallback.order.label, fallback.counted.traffic, fallback.counted.peak), ("statement order, store and release", 22, 4))
        report = analyze_io(gemm(8, 8, 8), capacity=8)
        self.assertIsInstance(report.fallback, Miss)
        self.assertEqual((report.fallback.order.label, report.fallback.counted.peak), ("statement order, store and release", 73))
        self.assertFalse(hasattr(report.fallback.counted, "traffic"))  # No cost from a larger memory.
        self.assertEqual(report.candidate().order.label, "C in boxes of i by 2, j by 2")
        self.assertIsInstance(analyze_io(fan_out(), capacity=4).fallback, Miss)  # It misses four words too; a subgroup order fits.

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
            self.assertEqual((run.outputs, run.traffic, run.peak), ({"score": 15}, 16, 4))
        self.assertIs(report.candidate(), report.candidate())  # Selected once, then kept.

    def test_an_update_that_cannot_fit_is_proved_infeasible_and_named(self):
        # tests/test_bounds.py holds this GEMM's phase count: cap one at X=3. No order can run its update at one word.
        tiny = analyze_io(gemm(1, 1, 1), capacity=1)
        self.assertEqual(tiny.candidate(), Infeasible(
            Point("C", (0, 0, 0)), (Word("A", (0, 0)), Word("B", (0, 0)), Word("C", (0, 0)))))
        empty = analyze_io(gemm(2, 2, 2), capacity=0)
        self.assertEqual(empty.candidate(), Infeasible(
            Point("C", (0, 0, 0)), (Word("A", (0, 0)), Word("B", (0, 0)), Word("C", (0, 0)))))
        self.assertIsNone(empty.soap_reference[0].intensity)
        self.assertIsNone(empty.soap_reference[0].branch)
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        report = analyze_io(Program(dict(i=2, j=2, k=2), [square], ("C",)), capacity=2)
        self.assertEqual(report.candidate(), Infeasible(
            Point("C", (0, 0, 1)), (Word("A", (0, 1)), Word("A", (1, 0)), Word("C", (0, 0)))))
        with self.assertRaisesRegex(ValueError, r"update C\[0,0,1\] needs A\[0,1\], A\[1,0\], C\[0,0\]: 3 words"):
            report.candidate_trace()
        # Two tensor names can be two words: the scalar square fits where the matrix square cannot. It has no axis, so no
        # cover bounds its one update and the reference takes upstream's no_free_symbols return; a reduction axis that no
        # access depends on leaves the budget a free parameter, upstream's free_parameter return.
        scalar = Program({}, [Statement(Access("a", ""), Access("a", ""), Access("x", ""), "")], ("x",))
        report = analyze_io(scalar, capacity=2)
        empty = analyze_io(scalar, capacity=0)
        self.assertEqual((empty.certificate.capacity, report.certificate.capacity), (0, 2))
        self.assertIn(empty.soap_reference[0].beyond, empty.groups[0].explanation)
        self.assertIsInstance(report.candidate(), Candidate)
        self.assertEqual((report.soap_reference[0].branch, report.certificate.groups[0].counts), ("no_free_symbols", ()))
        self.assertIn("Compulsory traffic only for x: it has no axis, so no cover bounds the work of a phase. Continuous reference: "
                      "no free symbol, so there is no intensity, budget or tile.", report.groups[0].explanation)
        repeated = Program({"n": 3}, [Statement(Access("a", ""), Access("b", ""), Access("score", ""), "n")], ("score",))
        report = analyze_io(repeated, capacity=4)
        self.assertEqual((report.soap_reference[0].branch, report.soap_reference[0].intensity, report.certificate.groups[0].counts),
                         ("free_parameter", None, ()))
        self.assertIn("Compulsory traffic only for score: no access depends on axis 'n', so no cover bounds the work of a phase. "
                      "Continuous reference: no certified cover of least exponent, so the budget is a free parameter and no tile "
                      "is derived.", report.groups[0].explanation)

    def test_a_capacity_the_statement_orders_miss_is_served_by_a_one_word_box(self):
        p = gemm(2, 2, 2)
        report = analyze_io(p, capacity=3)
        chosen = report.candidate()
        self.assertIsInstance(chosen, Candidate)  # A one-word output box fits three words, so infeasibility is not proved.
        self.assertEqual((chosen.order.label, chosen.counted.traffic, chosen.counted.peak),
                         ("C in boxes of i by 1, j by 1", 20, 3))
        # Both statement orders peak at six words: in loop order i, j, k the update (0, 1, 0) finds these six resident.
        misses = tuple(Miss(order, replay(p, None, p.total_words, order.trace(p))) for order in candidate_orders(p, "reuse")[:2])
        self.assertEqual([(miss.order.label, miss.counted.peak) for miss in misses],
                         [("statement order, store and release", 6), ("statement order, retain intermediates", 6)])
        self.assertEqual((misses[0].counted.resident_at_peak, misses[0].counted.peak_at),
                         ((Word("A", (0, 0)), Word("A", (0, 1)), Word("B", (0, 0)), Word("B", (0, 1)), Word("B", (1, 0)),
                           Word("C", (0, 1))), Point("C", (0, 1, 0))))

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
                # The compute-once family is counted under the strict rule, with the premise that carries its bound to the
                # report's rule; the permitted family's certificate is the report's own, which covers every trace.
                reuse, again = report.strategies
                self.assertEqual((reuse.certificate.rule, reuse.hypotheses), ({"h": False}, (
                    "traces of this family make each h once, so the strict rule's counts cover them under the report's rule",)))
                self.assertEqual((again.certificate.rule, again.hypotheses), ({"h": True}, ()))
                self.assertIs(again.certificate, report.certificate)
        # Two statements mark x, so its premise is stated once; it carries a bound the report's rule alone does not give.
        report = analyze_io(mttkrp(8, 8, 8, 8), capacity=8)
        reuse, again = report.strategies
        self.assertEqual((len(reuse.hypotheses), reuse.lower_bound, again.lower_bound), (1, 2498, 1551))
        (only,) = strict.strategies
        self.assertEqual((only.lower_bound, only.hypotheses), (12, ()))
        self.assertEqual([order.label for order in only.orders], ["statement order, store and release",
                                                                  "statement order, retain intermediates", "h in boxes of i by 1",
                                                                  "h in boxes of i by 2"])  # score has no free axis to box.
        self.assertEqual(list(only.orders[-1].trace(weighted)), list(strict.candidate_trace()))  # An order reaches its trace.

    def test_reuse_lists_each_permitted_intermediate_once_across_overlapping_groups(self):
        chain = Program(dict(i=2, j=2, k=2), (
            Statement(Access("A", "ik"), Access("b", "k"), Access("x", "i"), "k"),
            Statement(Access("x", "i"), Access("C", "ij"), Access("y", "j"), "i"),
            Statement(Access("y", "j"), Access("w", "j"), Access("z", ""), "j")), ("z",))
        for rule, names in ((True, ("x", "y")), ({"x": True}, ("x",))):
            report = analyze_io(chain, 8, recomputation=rule)
            self.assertEqual(report.strategies[0].hypotheses, tuple(
                f"traces of this family make each {name} once, so the strict rule's counts cover them under the report's rule"
                for name in names))
            self.assertEqual(replay(chain, None, 8, report.candidate_trace("reuse"), False).updates, chain.work)

    def test_the_report_alone_does_not_enumerate_the_declaration(self):
        report = analyze_io(mttkrp(10**6, 10**6, 10**6, 10**6), capacity=8)  # t has 10**18 words.
        # The mixed count needs no premise and is claimed in place of the floor: 14 local and 15 incoming updates a phase at
        # X = 19, so eleven marks in each of the ceil(10**24 / 29) - 1 full phases.
        self.assertEqual((report.lower_bound, report.certificate.claimed), (11 * ((10**24 + 6) // 29 - 1), "mixed count of u"))
        self.assertIn("t 1000000000000000000 words", report.groups[0].explanation)

    def test_a_negative_capacity_is_refused(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            analyze_io(weighted, capacity=-1)

    def test_where_an_update_cannot_fit_the_report_claims_the_floor_from_construction_naming_the_update(self):
        # GEMM 2^3 at one and two words: the update C[0,0,0] needs A[0,0], B[0,0] and C[0,0], so no legal trace exists, and
        # the report once claimed its phase count, 21 then 14, above the floor of 12. The declaration alone shows it, so the
        # floor is claimed from construction, before any candidate is counted, and the certificate names the update, the
        # outcome candidate() gives. The phase counts stay on bounds, the counts' certificate, as bounds for the capacities
        # where a trace exists: at three words a one-word box fits and the report answers as before. GEMM 3^3 claims 27 below
        # its update's three words and 39, its phase count, from three words, where its first trace fits.
        update = Infeasible(Point("C", (0, 0, 0)), (Word("A", (0, 0)), Word("B", (0, 0)), Word("C", (0, 0))))
        for capacity, term in ((1, 21), (2, 14)):
            with self.subTest(capacity=capacity):
                report = analyze_io(gemm(2, 2, 2), capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace, report.certificate.compulsory),
                                 (12, "compulsory floor", update, 12))
                self.assertEqual((report.bounds.lower_bound, report.bounds.claimed, report.bounds.no_trace), (term, "phase count of C", None))
                self.assertEqual(report.candidate(), update)
                for phrase in (f"Selected lower bound: 12 transfers (compulsory floor); regime: compulsory traffic at this capacity (S={capacity}).",
                               f"No legal trace exists at {capacity} word{'s' if capacity > 1 else ''}: the update C[0,0,0] needs A[0,0], B[0,0], "
                               "C[0,0]: 3 words.", f"The largest applicable capacity term is {term} transfers at X=4 (phase count of C), a bound for "
                               "the capacities where a trace exists."):
                    self.assertIn(phrase, report.certificate.explanation)
                # The count stays the bound of a strategy's traces, beside the report's claim, and the strategy's never moves.
                self.assertEqual((report.strategies[0].certificate.claimed, report.strategies[0].lower_bound, report.strategies[0].certificate.no_trace),
                                 ("phase count of C", term, None))
        report = analyze_io(gemm(2, 2, 2), capacity=3)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace, type(report.candidate()).__name__),
                         (12, "compulsory floor", None, "Candidate"))
        below = analyze_io(gemm(3, 3, 3), capacity=2)
        self.assertEqual((below.lower_bound, below.certificate.claimed, below.certificate.no_trace), (27, "compulsory floor", update))
        self.assertEqual((below.bounds.lower_bound, below.bounds.claimed), (52, "phase count of C"))
        at = analyze_io(gemm(3, 3, 3), capacity=3)
        self.assertEqual((at.lower_bound, at.certificate.claimed, at.certificate.no_trace, type(at.candidate()).__name__), (39, "phase count of C", None, "Candidate"))

    def test_where_no_order_of_the_family_fits_the_report_claims_the_floor_once_the_candidates_are_counted(self):
        # LU at N = 5 in five words: the declaration shows nothing, every update fitting in three words, and no order of the
        # family fits, none being proved impossible. Until the candidates are counted the certificate is the counts', here the
        # floor, with no evidence named; once candidate() has counted every strategy, the floor is claimed with the miss of
        # least peak, 17 words, as the evidence, and bounds, the counts' certificate, names none. From three to sixteen words
        # the same; from seventeen a candidate fits and no evidence is named. The least peak is read off the misses, not
        # recomputed: two orders, 17 and 17.
        report = analyze_io(lu(5), capacity=5)
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace, type(report.fallback).__name__),
                         (40, "compulsory floor", None, "Miss"))
        outcome = report.candidate()
        self.assertIsInstance(outcome, NoFit)
        self.assertEqual([(miss.order.label, miss.counted.peak) for miss in outcome.misses], [("statement order, store and release", 17), ("statement order, retain intermediates", 17)])
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace.order.label, report.certificate.no_trace.counted.peak),
                         (40, "compulsory floor", "statement order, store and release", 17))
        for phrase in ("No trace of the report's family fits 5 words: the smallest peak its 2 orders reach is 17 words, in statement order, "
                       "store and release; this proves nothing of a trace outside the family.", "No evaluated phase count covers every trace under this rule."):
            self.assertIn(phrase, report.certificate.explanation)
        self.assertEqual((report.bounds.no_trace, report.bounds.lower_bound), (None, 40))
        for capacity, kind in ((3, "NoFit"), (16, "NoFit"), (17, "Candidate")):
            with self.subTest(capacity=capacity):
                report = analyze_io(lu(5), capacity)
                self.assertEqual(type(report.candidate()).__name__, kind)
                self.assertEqual(report.lower_bound, 40)
                self.assertEqual(type(report.certificate.no_trace).__name__, {"NoFit": "Miss", "Candidate": "NoneType"}[kind])

    @extended
    def test_the_same_report_answers_the_counts_before_the_candidates_are_counted_and_the_floor_after(self):
        # The band between the widest update and the least peak, where feasibility is a fact about the family's orders and
        # no lemma the spec states fixes it at construction: C += A·B with C a final output, beside LU's update on D in
        # place reading C over i, j > k in the nest kij, at N = 5. Each number's provenance: the floor, 111, is the walk's
        # (floor_by_walk) as well as the package's; the widest update, three words, is found by enumerating D's points; the
        # peaks of the family's eighteen orders are read from replays of those orders at the program's words, thirteen at 15
        # and the others at 16, 17, 21, 31 and 37, the two statement orders among the last; and the phase counts of C from
        # three to fourteen words, 186, 124, 112, 104, 96, 88, 84, 80, 76, 72, 69 and 66, are the package's own, a
        # fingerprint no walk or replay can supply. At three, four and five words the count stands above the floor, D's not
        # being derived: before the counting the report answers the count, naming no evidence; candidate("reuse"), a named
        # strategy, answers NoFit and leaves the evidence unset, since only the family's exhaustion proves that nothing fits;
        # after candidate() has counted every strategy the report answers the floor, naming as evidence the miss of least
        # peak, which is the family's first of the thirteen that tie at 15, so its label is the tie's result; bounds keeps
        # the count. From six to fourteen, at every capacity, the counts are under the floor: 111 before and after, the
        # evidence alone moving. Both rules answer alike, there being no intermediate, the strict rule held at three words,
        # where the number moves, and at fourteen, where it does not. Below three words the declaration alone shows that
        # nothing runs; from fifteen a candidate fits. A4 will derive counts for LU-like statements, where today "no count"
        # hides the band: it inherits this boundary.
        product = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
        update = Statement(Access("C", "ik"), Access("D", "kj"), Access("D", "ij"), "k", order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")})
        p = Program({"i": 5, "j": 5, "k": 5}, [product, update], ("C", "D"), in_place=("D",))
        self.assertEqual((p.compulsory, floor_by_walk(p)), (111, 111))
        widest = max(p.points("D"), key=lambda q: len(set(p.words(q))))
        self.assertEqual((widest, len(set(p.words(widest)))), (Point("D", (0, 1, 1)), 3))
        counts = {3: 186, 4: 124, 5: 112, 6: 104, 7: 96, 8: 88, 9: 84, 10: 80, 11: 76, 12: 72, 13: 69, 14: 66}  # The package's own phase counts of C, a fingerprint.
        peaks = None
        for rule, capacities in ((True, range(3, 15)), (False, (3, 14))):
            for capacity in capacities:
                with self.subTest(rule=rule, capacity=capacity):
                    report = analyze_io(p, capacity, recomputation=rule)
                    self.assertEqual(dict(report.recomputation), {})
                    count = counts[capacity]
                    self.assertEqual((report.bounds.groups[0].counts[0].term, report.bounds.lower_bound, report.bounds.claimed, report.bounds.no_trace),
                                     (count, max(count, 111), "phase count of C" if count > 111 else "compulsory floor", None))
                    before = (report.bounds.lower_bound, report.bounds.claimed, None)
                    self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace), before)
                    self.assertIsInstance(report.candidate("reuse"), NoFit)
                    self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace), before)
                    outcome = report.candidate()
                    self.assertIsInstance(outcome, NoFit)
                    if peaks is None:  # Each miss's peak is its order's, replayed at the program's words; the orders depend on neither the capacity nor the rule.
                        peaks = [replay(p, None, p.total_words, miss.order.trace(p)).peak for miss in outcome.misses]
                        self.assertEqual((len(peaks), peaks.count(15), sorted(set(peaks)), peaks[:2]), (18, 13, [15, 16, 17, 21, 31, 37], [31, 37]))
                    self.assertEqual([miss.counted.peak for miss in outcome.misses], peaks)
                    least = next(miss for miss in outcome.misses if miss.counted.peak == min(peaks))  # The family's first at the least peak: the tie's result.
                    self.assertIs(report.certificate.no_trace, least)
                    self.assertEqual((least.order.label, report.lower_bound, report.certificate.claimed), ("C in boxes of i by 1, j by 1", 111, "compulsory floor"))
                    for phrase in (f"No trace of the report's family fits {capacity} words: the smallest peak its 18 orders reach is 15 words, in C in boxes of i by 1, j by 1; "
                                   "this proves nothing of a trace outside the family.", f"The largest applicable capacity term is {count} transfers at X=",
                                   "(phase count of C), a bound for the capacities where a trace exists."):
                        self.assertIn(phrase, report.certificate.explanation)
        for rule in (True, False):
            report = analyze_io(p, 2, recomputation=rule)
            self.assertEqual((report.lower_bound, report.certificate.claimed, type(report.certificate.no_trace).__name__, type(report.candidate()).__name__),
                             (111, "compulsory floor", "Infeasible", "Infeasible"))
            report = analyze_io(p, 15, recomputation=rule)
            self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.no_trace, type(report.candidate()).__name__),
                             (111, "compulsory floor", None, "Candidate"))

    def test_renaming_and_permuting_change_no_result(self):
        renamed = Program({"a": 2, "b": 3}, (
            Statement(Access("M", "ab"), Access("q", "b"), Access("g", "a"), "b"),
            Statement(Access("g", "a"), Access("r", "a"), Access("total", ""), "a")), ("total",))
        report = analyze_io(renamed, capacity=5)
        self.assertEqual((report.lower_bound, report.candidate().counted.traffic), (12, 16))
        run = replay(renamed, {"M": [[1, 2, 3], [4, 0, 1]], "q": [2, -1, 1], "r": [-1, 2]}, 5,
                     report.candidate_trace(), recomputation=report.recomputation)
        self.assertEqual((run.outputs, run.traffic, run.peak), ({"total": 15}, 16, 4))
        transposed = Program({"i": 2, "k": 3}, (
            Statement(Access("A", "ki"), Access("v", "k"), Access("h", "i"), "k"),
            Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
        report = analyze_io(transposed, capacity=5)
        run = replay(transposed, {"A": [[1, 4], [2, 0], [3, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5, report.candidate_trace())
        self.assertEqual((report.lower_bound, run.outputs, run.traffic, run.peak), (12, {"score": 15}, 16, 4))


class GeneralStatementTests(unittest.TestCase):
    def test_a_statement_of_one_operand_is_not_counted_either_and_names_its_count(self):
        # C[i] = A[i] + 1: the capacity term is derived for a statement of exactly two operands, so a statement of
        # another count is named by it. The floor reads A 2 and stores C 2, 4.
        single = Program({"i": 2}, [Statement(output=Access("C", "i"), operands=(Access("A", "i"),), reduction="", function=lambda a: a + 1)], ("C",))
        report = analyze_io(single, 2)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (4, "compulsory floor"))
        self.assertIn("No capacity term is derived for one operand (C), so no phase count is taken of C.", report.certificate.explanation)
        self.assertEqual(replay(single, {"A": [3, 5]}, 2, report.candidate_trace()).outputs, {"C": [4, 6]})

    def test_a_statement_with_offset_accesses_claims_the_floor_and_names_its_features_in_the_specs_order(self):
        # C[i] = A[i] + A[i+1] over i < 2, A of stated shape (3,): two operands, but one access is shifted, and no
        # capacity term is derived for an access with offsets. The floor reads A 3 and stores C 2, 5, and the
        # selected order's fresh trace replays to the plain-loop result.
        p = Program({"i": 2}, [Statement(output=Access("C", "i"), operands=(Access("A", "i"), Access("A", "i", offsets=(1,))),
                                           reduction="", function=lambda a, b: a + b)], ("C",), shapes={"A": (3,)})
        for capacity in (3, p.total_words):
            with self.subTest(capacity=capacity):
                report = analyze_io(p, capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (5, "compulsory floor", 5))
                self.assertIn("No evaluated phase count covers every trace under this rule. No capacity term is derived for an access "
                              "with offsets (A), so no phase count is taken of C.", report.certificate.explanation)
                (group,) = report.groups
                self.assertEqual((group.bound, group.tile), (None, None))
                self.assertIn("Compulsory traffic only for C: an access with offsets (A), whose capacity term is not derived, so no "
                              "phase count is taken.", group.explanation)
                run = replay(p, {"A": [3, 5, 7]}, capacity, report.candidate_trace(), report.recomputation)
                self.assertEqual(run.outputs, {"C": [8, 12]})
        self.assertEqual(analyze_io(p, 2).candidate(), Infeasible(Point("C", (0,)), (Word("A", (0,)), Word("A", (1,)), Word("C", (0,)))))
        # Several features of one statement are named in the spec's order: offsets, several operands, a ruled domain, an update in
        # place, a same-statement read. A[i] = A[i] + A[i-1] + A[i] over 1 <= i < 2, in place on the input A of three words: the
        # read A[i-1] names the input word A[0], which no update writes, and the floor reads A[0] and A[1] and stores A[1], 3.
        # A read of A[i+1] instead, as this test once declared, is produced by the update at i+1, after its reader, and is refused.
        every = Program({"i": 2}, [Statement(output=Access("A", "i"), operands=(Access("A", "i"), Access("A", "i", offsets=(-1,)), Access("A", "i")),
                                         reduction="", function=lambda a, b, c: a + b + c, bounds={"i": (1, "I")})],
                        ("A",), in_place=("A",), shapes={"A": (3,)})
        report = analyze_io(every, 2)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (3, "compulsory floor"))
        self.assertIn("No capacity term is derived for an access with offsets (A), several operands (A), a ruled domain (A), an "
                      "update in place (A) and a same-statement read (A), so no phase count is taken of A.", report.certificate.explanation)
        (group,) = report.groups
        self.assertIn("Compulsory traffic only for A: an access with offsets (A), several operands (A), a ruled domain (A), an update "
                      "in place (A) and a same-statement read (A), whose capacity term is not derived, so no phase count is taken.",
                      group.explanation)
        self.assertEqual(replay(every, {"A": [3, 5, 7]}, 2, report.candidate_trace(), report.recomputation).outputs, {"A": [3, 13, 7]})

    def test_a_function_that_accumulates_lists_its_output_and_is_named_several_operands(self):
        # C[i,j] = C[i,j] + A[i,k]·B[k,j] through a function: it lists its output, which makes a third operand, so
        # the GEMM-shaped statement is named by several operands and not counted, where the positional form is
        # counted; its floor is gemm's 27, the bound claimed, and the selected order replays the product.
        accumulate = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), reduction="k",
                               function=lambda a, b, previous: previous + a * b)
        p = Program({"i": 3, "j": 3, "k": 3}, [accumulate], ("C",))
        report = analyze_io(p, 3)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (27, "compulsory floor"))
        self.assertIn("No capacity term is derived for several operands (C)", report.certificate.explanation)
        self.assertEqual(replay(p, {"A": [[1] * 3] * 3, "B": [[2] * 3] * 3}, 3, report.candidate_trace()).outputs, {"C": [[6] * 3] * 3})

    def test_a_two_operand_assignment_with_a_function_is_counted_as_before(self):
        # C[i,j] = f(A[i,j], B[i,j]) is an assignment of two operands: counted under its own cover as any
        # two-operand statement is, with no feature named, and its selected order replays the sum.
        assigned = Program({"i": 3, "j": 3}, [Statement(output=Access("C", "ij"), operands=(Access("A", "ij"), Access("B", "ij")), reduction="",
                                                  function=lambda a, b: a + b)], ("C",))
        report = analyze_io(assigned, 3)
        self.assertTrue(report.certificate.groups[0].counts)
        self.assertIn(report.certificate.claimed, ("compulsory floor", "phase count of C"))
        self.assertNotIn("No capacity term is derived", report.certificate.explanation)
        self.assertEqual(replay(assigned, {"A": [[1] * 3] * 3, "B": [[2] * 3] * 3}, 3, report.candidate_trace()).outputs, {"C": [[3] * 3] * 3})

    def test_a_supplied_box_runs_the_supply_updates_no_box_reads(self):
        # x[i,k] = A[i,k], then C[i,j] += x[i,k]·B[k,j] over k <= i: a ruled consumer that leaves x[0,1], x[0,2] and x[1,2]
        # unread. A supplied box makes each word of x once before its first reader, so a word no point reads was never made
        # and the order left the program unfinished, raising at every capacity from three up where the rectangular analogue
        # answers a Candidate. Every prescribed update must execute: the supply's statement now runs in its own place for the
        # words no other statement reads, made and dropped unstored, and the boxes make the rest, a read word again in each box that
        # reads it. Each candidate replays to its counts, which finishes only once every chain reached its final version, and
        # gives the triangular products.
        copy = Statement(output=Access("x", "ik"), operands=(Access("A", "ik"),), reduction="", function=lambda a: a)
        consume = Statement(Access("x", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        p = Program({"i": 3, "j": 3, "k": 3}, [copy, consume], ("C",))
        self.assertEqual((p.work, p.uses_of(Word("x", (0, 0))), p.uses_of(Word("x", (0, 1)))), (27, 3, 0))
        order = BoxOrder("C", {"i": 1, "j": 1}, supply="x", within_step="ij")
        supplied = [op for op in order.trace(p) if isinstance(op, Point)]
        self.assertEqual(len({op for op in supplied if op.statement == "x"}), 9)  # Each of x's nine updates at least once; the read words again per j box.
        self.assertEqual(replay(p, None, 3, order.trace(p)).updates, len(supplied))
        data = {"A": [[i + k + 1 for k in range(3)] for i in range(3)], "B": [[k - j for j in range(3)] for k in range(3)]}
        expected = {"C": [[sum(data["A"][i][k] * data["B"][k][j] for k in range(i + 1)) for j in range(3)] for i in range(3)]}
        for capacity in (3, 4, 6, p.total_words):
            with self.subTest(capacity=capacity):
                report = analyze_io(p, capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed), (27, "compulsory floor"))
                chosen = report.candidate()
                self.assertIsInstance(chosen, Candidate)
                self.assertGreaterEqual(chosen.counted.updates, 27)  # Replay's finish check: every chain reached its final version.
                run = replay(p, data, capacity, report.candidate_trace(), report.recomputation)
                self.assertEqual((run.outputs, run.cost), (expected, chosen.counted.cost))

    def test_a_supply_that_lists_its_output_counts_no_reader_of_its_own_and_runs_in_its_own_place(self):
        # A supply whose statement lists its output and whose reader has no point, its domain cut away by the extent: the listed
        # output's read is the chain's own, not a consumer's, so readers_of counts x's own statement alone and every word of x
        # is made in x's own place, the empty boxes making nothing. Found by the report's census; the candidate replays, y
        # keeping its input value: two updates, one transfer, the supplied order running x twice and y never.
        listed = Statement(output=Access("x", ""), operands=(Access("a", ""), Access("x", "")), reduction="i", function=lambda a, previous: previous + a)
        nobody = Statement(output=Access("y", "j"), operands=(Access("x", ""), Access("y", "j")), reduction="i", function=lambda s, previous: previous + s,
                           bounds={"j": (1, "J+1")})
        q = Program({"i": 2, "j": 1}, [listed, nobody], ("y",), in_place=("y",))
        self.assertEqual((q.work_of("y"), dict(q.readers_of(Word("x", ()))), q.uses_of(Word("x", ()))), (0, {"x": 2}, 2))
        report = analyze_io(q, capacity=2)
        self.assertIsInstance(report.candidate(), Candidate)
        run = replay(q, {"a": 3, "y": [5]}, 2, report.candidate_trace(), report.recomputation)
        self.assertEqual((run.outputs, run.updates, run.traffic), ({"y": [5]}, 2, 1))
        self.assertEqual([op.statement for op in BoxOrder("y", {"j": 1}, supply="x").trace(q) if isinstance(op, Point)], ["x", "x"])


class InPlaceUpdateTests(unittest.TestCase):
    def test_an_in_place_declaration_claims_its_floor_counting_the_array_both_ways_and_names_the_update(self):
        # A[i,j] += u[i]·v[j] in place on the input A: the floor reads u 2, v 2 and A 4 and stores A 4, 12, so A is
        # counted as an input and as an output. No capacity term is derived for an update in place, so no phase
        # count is taken and the floor is the bound, whatever the capacity; the certificate then says that no
        # evaluated count covers every trace under the rule, as it does for any program without one.
        for capacity in (3, 8):
            with self.subTest(capacity=capacity):
                report = analyze_io(rank_one_in_place(), capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (12, "compulsory floor", 12))
                self.assertEqual((report.certificate.input_words, report.certificate.output_words), (8, 4))
                self.assertIn("Every legal trace reads each word of u, v and A at least once and stores each word of A at least "
                              "once: 12 transfers are compulsory.", report.certificate.explanation)
                self.assertIn("regime: compulsory traffic", report.certificate.explanation)
                self.assertIn("No evaluated phase count covers every trace under this rule. No capacity term is derived for an "
                              "update in place (A), so no phase count is taken of A.", report.certificate.explanation)
                self.assertNotIn("phase count of A", report.certificate.explanation)
                (group,) = report.groups
                self.assertEqual((group.statements, group.bound, group.tile), (("A",), None, None))
                self.assertIn("Compulsory traffic only for A: an update in place (A), whose capacity term is not derived, so no phase "
                              "count is taken.", group.explanation)

    def test_a_group_holding_an_in_place_statement_is_not_counted_while_the_other_statements_are(self):
        # y[i] = Σⱼ A[i,j]·w[j], then A += u·v in place: the floor reads A 4, w 2, u 2 and v 2 and stores y 2 and A 4, 16.
        # y alone is counted as before; A and y with A hold the update in place and get no count. A is no product
        # y consumes but an input the later statement updates, so y's count is its own and its explanation names
        # no mixed supply.
        report = analyze_io(read_then_update_in_place(), capacity=4)
        self.assertEqual([group.statements for group in report.groups], [("y",), ("A",), ("y", "A")])
        self.assertEqual([bool(proof.counts) for proof in report.certificate.groups], [True, False, False])
        self.assertEqual([group.tile for group in report.groups][1:], [None, None])
        self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (16, "compulsory floor", 16))
        self.assertIn("No capacity term is derived for an update in place (A), so no phase count is taken of A and y with A.",
                      report.certificate.explanation)
        self.assertIn("Compulsory traffic only for y with A: an update in place (A), whose capacity term is not derived, so no "
                      "phase count is taken.", report.groups[2].explanation)
        self.assertNotIn("update in place", report.groups[0].explanation)
        self.assertIsNone(report.certificate.groups[0].mixed)
        self.assertNotIn("Mixed supply", report.groups[0].explanation)
        self.assertIn("A and w are inputs, loaded", report.groups[0].explanation)

    def test_an_in_place_declaration_offers_its_fallback_and_candidate(self):
        # One statement without a reduction: the family is the two statement orders, one group either way, so the
        # fallback is the candidate, the emitted trace of reads 8, writes 4 and peak 4. At three words no generated
        # order fits, each holding u[i] from its first to its last j; the update itself needs three words, so the
        # outcome is a NoFit of two misses and not Infeasible.
        report = analyze_io(rank_one_in_place(), capacity=4)
        self.assertEqual((report.fallback.order.label, report.fallback.counted.traffic, report.fallback.counted.peak),
                         ("statement order, store and release", 12, 4))
        chosen = report.candidate()
        self.assertEqual((chosen.order.label, chosen.counted), ("statement order, store and release", Replay(None, 8, 4, 4, 4)))
        outcome = analyze_io(rank_one_in_place(), capacity=3).candidate()
        self.assertEqual((isinstance(outcome, NoFit), [miss.counted.peak for miss in outcome.misses]), (True, [4, 4]))

    def test_a_read_before_the_update_in_place_selects_the_released_order_and_then_the_retained_one(self):
        # y then A += u·v: at four words the released statement order fits, A being read once by y and loaded again
        # by its update, reads 14 and writes 6, 20, and it is the candidate; at six the retained order wins with the
        # floor, 16, each A word staying from y's read to its update.
        report = analyze_io(read_then_update_in_place(), capacity=4)
        self.assertEqual((report.fallback.order.label, report.fallback.counted.traffic, report.fallback.counted.peak),
                         ("statement order, store and release", 20, 4))
        self.assertEqual(report.candidate().order.label, "statement order, store and release")
        self.assertEqual(analyze_io(read_then_update_in_place(), capacity=6).candidate().counted.traffic, 16)
        self.assertEqual(analyze_io(read_then_update_in_place(), capacity=6).candidate().order.label, "statement order, retain intermediates")

    def test_the_projected_words_name_an_array_updated_in_place_as_an_input_loaded_and_a_final_output_stored(self):
        # A group updating A in place says of A both roles the floor counts: its words are inputs, loaded, and the
        # group writes A, a final output stored at least once. With y reading A's first version beside it, y is a
        # final output stored at least once and A is still said of both.
        (group,) = analyze_io(rank_one_in_place(), capacity=4).groups
        self.assertIn("Projected words: u, v and A are inputs, loaded; A is updated in place here and is a final output, "
                      "stored at least once.", group.explanation)
        report = analyze_io(read_then_update_in_place(), capacity=4)
        self.assertIn("Projected words: u, v and A are inputs, loaded; A is updated in place here and is a final output, "
                      "stored at least once.", report.groups[1].explanation)
        self.assertIn("Projected words: A, w, u and v are inputs, loaded; A is updated in place here and is a final output, "
                      "stored at least once; y is a final output, stored at least once.", report.groups[2].explanation)

    def test_a_declaration_leaving_addresses_unread_or_unwritten_claims_a_floor_no_replayed_trace_undercuts(self):
        # O[i+1] = I[i] over i < 4 on the input O of five words, then P[j] = O[j] + 1 over j < 5: the floor is 14, the
        # 5 addresses read at version 0 (I[0..3] and O[0]) plus the 9 addresses of final outputs an update writes (O[1..4]
        # and P[0..4]), where charging every word of every input and output gave 19. Released between statements, the
        # fallback reads I 4 and O 5 and stores O[1..4] 4 and P 5, 18, in two words; at total_words one group passes
        # O[1..4] to P in fast memory and the traffic is 14. At the fallback's peak and at total_words the report claims
        # the floor, counts 5 input words and 9 output words, never more than the replayed traffic, and its explanations
        # count O's addresses each way.
        shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        later = Statement(output=Access("P", "j"), operands=(Access("O", "j"),), reduction="", function=lambda a: a + 1)
        p = Program({"i": 4, "j": 5}, [shifted, later], ("P", "O"), in_place=("O",), shapes={"O": (5,)})
        released = replay(p, None, p.total_words, trace_in_statement_order(p, release=True))
        self.assertEqual((released.reads, released.writes, released.peak), (9, 9, 2))
        retained = replay(p, None, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained.traffic, 14)
        for capacity, replayed in ((released.peak, released), (p.total_words, retained)):
            with self.subTest(capacity=capacity):
                report = analyze_io(p, capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.input_words, report.certificate.output_words),
                                 (14, "compulsory floor", 5, 9))
                self.assertLessEqual(report.lower_bound, replayed.traffic)
                self.assertIn("Every legal trace reads at least 5 words of I and O, the addresses a read names before any update "
                              "overwrites them, and stores at least 9 words of P and O, the addresses an update writes: "
                              "14 transfers are compulsory.", report.certificate.explanation)
                self.assertIn("Compulsory floor 14: read the addresses of each input that a read names before any update "
                              "overwrites them once (I 4 words, O 1 of 5 words) and store each written address of each final "
                              "output once (P 5 words, O 4 of 5 words).", report.groups[2].explanation)

    def test_a_box_of_an_output_written_at_an_offset_runs_only_the_written_addresses(self):
        # O[j+1] += Σᵢ A[i]·A[j] in place on the input O of four words: O[0] keeps its input value and no update writes it. A box
        # over j once took the loop's coordinates for the output's words, so it asked for the update of O[0] and raised at every
        # capacity from three words up, where the statement order replays the floor. The box's words are the output access's,
        # O[j+1] at j in the box. Each A[i] is touched at step i alone, so a box of j by 1 holds A[j], A[i] and O[j+1], three
        # words, and moves 15, A read again in each box; by 2, five words and 12; the whole statement's nine transfers in six
        # words, the floor: A read 3, O[1..3] read at their first step and stored. Below three words the update cannot fit.
        shifted = Statement(Access("A", "i"), Access("A", "j"), Access("O", "j", offsets=(1,)), "i")
        p = Program({"i": 3, "j": 3}, [shifted], ("O",), in_place=("O",), shapes={"O": (4,)})
        self.assertEqual((p.compulsory, p.written("O"), p.total_words), (9, (range(1, 4),), 7))
        self.assertEqual([q.indices for q in box_updates(p, "O", {"j": range(2)})], [(i, j) for i in range(3) for j in range(2)])
        for capacity, label, cost in ((3, "O in boxes of j by 1", (15, 3, 9)), (4, "O in boxes of j by 1", (15, 3, 9)),
                                      (5, "O in boxes of j by 2", (12, 5, 9)), (6, "statement order, store and release", (9, 6, 9)),
                                      (7, "statement order, store and release", (9, 6, 9))):
            with self.subTest(capacity=capacity):
                report = analyze_io(p, capacity)
                self.assertEqual((report.lower_bound, report.certificate.claimed), (9, "compulsory floor"))
                chosen = report.candidate()
                self.assertEqual((chosen.order.label, chosen.counted.cost), (label, cost))
                run = replay(p, {"A": [1, 2, 3], "O": [7, 0, 0, 0]}, capacity, report.candidate_trace(), report.recomputation)
                self.assertEqual((run.outputs, run.cost), ({"O": [7, 6, 12, 18]}, cost))
        for capacity in (1, 2):
            with self.subTest(capacity=capacity):
                report = analyze_io(p, capacity)
                self.assertEqual((report.lower_bound, report.fallback.counted.peak, report.candidate()), (9, 6, Infeasible(
                    Point("O", (0, 1)), (Word("A", (0,)), Word("A", (1,)), Word("O", (2,))))))


class SameStatementReadTests(unittest.TestCase):
    def test_each_control_claims_its_floor_and_names_the_same_statement_read(self):
        # A statement reading its own array through another access has no derived capacity term, so the report claims the
        # compulsory floor and names the same-statement read among the features it lacks, in the spec's order after the ruled
        # domain and the update in place; no count and no tile is derived. Example 1 (5, 3): floor 12; LU (5): 40;
        # Cholesky (5): 34. soap_reference's work_counts is None on each: the record carries the pin's count only where it
        # differs from the package's, and at these extents the two agree, 4, 30 and 20 (Example 1's window closes at T = N,
        # where a test above records the difference).
        A = entries((5, 5), 1)
        A1, B = entries((5, 4), 1), entries((5,), 2)
        factorization = "several operands (A), a ruled domain (A), an update in place (A) and a same-statement read (A)"
        for p, inputs, outputs, floor, words, features in (
            (example_one(5, 3), {"A": A1, "B": B}, {"A": stencil_reference(A1, B)}, 12, (8, 4),
             "an access with offsets (A), several operands (A), a ruled domain (A), an update in place (A) and a same-statement read (A)"),
            (lu(5), {"A": A}, {"A": factorization_reference(A, True)}, 40, (24, 16), factorization),
            (right_looking_cholesky(5), {"A": A}, {"A": factorization_reference(A, False)}, 34, (24, 10), factorization),
        ):
            with self.subTest(statements=tuple(p.statements), bounds=p.statements[p.outputs[0]].bounds):
                report = analyze_io(p, p.total_words)
                self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (floor, "compulsory floor", floor))
                self.assertEqual((report.certificate.input_words, report.certificate.output_words), words)
                self.assertIn(f"No capacity term is derived for {features}, so no phase count is taken of A.", report.certificate.explanation)
                self.assertIn("regime: compulsory traffic", report.certificate.explanation)
                (group,) = report.groups
                self.assertEqual((group.statements, group.bound, group.tile), (("A",), None, None))
                self.assertIn(f"Compulsory traffic only for A: {features}, whose capacity term is not derived, so no phase count is taken.", group.explanation)
                self.assertIsNone(report.soap_reference[0].work_counts)
                self.assertEqual(report.candidate().order.label, "statement order, store and release")
                self.assertEqual(report.candidate().counted.traffic, floor)
                run = replay(p, inputs, p.total_words, report.candidate_trace(), report.recomputation)
                self.assertEqual((run.outputs, run.traffic), (outputs, floor))

    def test_the_floor_never_exceeds_a_replayed_trace_of_lu_or_cholesky_at_any_capacity(self):
        # LU and Cholesky at N = 5 at every capacity to the array's twenty-five words: the report claims the floor, 40 and
        # 34, throughout, with no count and no box. At one and two words the update (0, 1, 1) cannot hold its three words
        # and the candidate is Infeasible; from three to sixteen, and from three to ten, no order of the family fits and the
        # fallback and the candidate are misses of peak 17 and 11; from seventeen, and from eleven, the fallback is the
        # candidate, statement order at the floor, and its fresh trace replays to the reference at that capacity.
        A = entries((5, 5), 1)
        for build, upper, floor, fitting in ((lu, True, 40, 17), (right_looking_cholesky, False, 34, 11)):
            p = build(5)
            for capacity in range(1, p.total_words + 1):
                with self.subTest(statement=build.__name__, capacity=capacity):
                    report = analyze_io(p, capacity)
                    self.assertEqual((report.lower_bound, report.certificate.claimed), (floor, "compulsory floor"))
                    self.assertEqual([(group.bound, group.tile) for group in report.groups], [(None, None)])
                    fallback, chosen = report.fallback, report.candidate()
                    if capacity <= 2:
                        self.assertEqual((isinstance(fallback, Miss), isinstance(chosen, Infeasible), chosen.point), (True, True, Point("A", (0, 1, 1))))
                    elif capacity < fitting:
                        self.assertEqual((isinstance(fallback, Miss), fallback.counted.peak, isinstance(chosen, NoFit), [miss.counted.peak for miss in chosen.misses]),
                                         (True, fitting, True, [fitting, fitting]))
                    else:
                        self.assertEqual((fallback.order.label, fallback.counted.traffic, chosen.order.label, chosen.counted.traffic),
                                         ("statement order, store and release", floor, "statement order, store and release", floor))
                        run = replay(p, {"A": A}, capacity, report.candidate_trace(), report.recomputation)
                        self.assertEqual((run.outputs, run.traffic, run.peak), ({"A": factorization_reference(A, upper)}, floor, fitting))

    def test_the_report_answers_on_every_accepted_declaration_that_reads_its_own_array(self):
        # A census over the random declarations of the model's census, accumulating and assigning, at three capacities each: the fewest
        # words an update needs, half the array's words and all of them. Before the reads named their producers the report raised on about a
        # tenth of such programs, at the fallback or at a candidate's out-of-order read. Now every report claims the floor,
        # which is the walk of the updates, names the same-statement read, and answers at both seams: a Candidate whose
        # traffic is at least the floor and whose order replays to its counts, a Miss whose peak exceeds the capacity, a
        # NoFit of misses or an Infeasible update. Nothing is claimed of a refused declaration.
        random = Random(37)
        accepted = 0
        outcomes = Counter()
        while accepted < 150:
            assign = random.random() < 0.5
            try:
                p, read, order, extents, bounds = own_array_reader(random, assign)
            except ValueError:
                continue
            accepted += 1
            fewest = len(p.update_with_most_words("s")[1])
            for capacity in sorted({fewest, p.total_words, max(fewest, p.total_words // 2)}):
                with self.subTest(output=p.statements["s"].output, read=read, order=order, extents=extents, bounds=bounds, capacity=capacity, assign=assign):
                    report = analyze_io(p, capacity)
                    self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (p.compulsory, "compulsory floor", p.compulsory))
                    self.assertEqual(report.lower_bound, floor_by_walk(p))
                    self.assertIn("a same-statement read (s)", report.certificate.explanation)
                    fallback, chosen = report.fallback, report.candidate()
                    outcomes["fallback", type(fallback).__name__] += 1
                    outcomes["candidate", type(chosen).__name__] += 1
                    if isinstance(fallback, Candidate):
                        self.assertLessEqual(report.lower_bound, fallback.counted.traffic)
                        self.assertEqual(replay(p, None, capacity, fallback.order.trace(p), report.strategies[0].certificate.rule), fallback.counted)
                    else:
                        self.assertGreater(fallback.counted.peak, capacity)
                    if isinstance(chosen, Candidate):
                        self.assertLessEqual(report.lower_bound, chosen.counted.traffic)
                        self.assertEqual(replay(p, None, capacity, report.candidate_trace(), report.recomputation), chosen.counted)
                    elif isinstance(chosen, NoFit):
                        self.assertTrue(all(miss.counted.peak > capacity for miss in chosen.misses))
        self.assertEqual(accepted, 150)
        self.assertGreater(outcomes["fallback", "Candidate"], 0)
