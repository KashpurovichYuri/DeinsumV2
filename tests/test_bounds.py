"""Compare analytic phase bounds against replayed costs, which need not attain them."""

from dataclasses import replace
from fractions import Fraction
from math import ceil, isqrt
import unittest

from deinsum import (
    Access, BoxOrder, EVERY_TRACE, Move, PhaseBound, PhaseLocal, Point, Program, Scope, Statement, StatementOrder, Word, WorkCap,
    emit_moves_for_grouped_updates, fusion, gemm,
    group_counts, min_capacity_at_compulsory_traffic, mttkrp, phase_bound, phase_bounds, phase_local_holds,
    recompute_x_in_box, replay, trace_in_statement_order, store_x_then_tile_u, three_projection_bound, tile_gemm_output,
)
from papers.notes.control_declarations import ritj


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


def g(budget):
    """Return floor((budget/3)^(3/2)) as an independent integer control."""
    return isqrt(budget**3 // 27)


def mttkrp_then_dot(outputs):
    """Return MTTKRP followed by a statement reading u, which is a final output only when ``outputs`` names it."""
    x, u = mttkrp(8, 8, 8, 8).statements.values()
    dot = Statement(Access("u", "il"), Access("s", "il"), Access("z", ""), "il")
    return Program(dict(i=8, j=8, k=8, l=8), (x, u, dot), outputs=outputs)


def f(budget):
    """Return floor((2·budget/5)^(2/3)(budget/5)), the fused cap, by integer bisection."""
    low, high = 0, budget * budget + 1
    while low < high:
        middle = (low + high + 1) // 2
        if 3125 * middle**3 <= 4 * budget**5:
            low = middle
        else:
            high = middle - 1
    return low


def count(budget, work, cap, artificial=0, floor=0, capacity=8):
    """Evaluate the phase count at one budget by its definition, independently of the package."""
    full = max(0, -(-work // cap(budget)) - 1)
    return max(floor, (budget - capacity) * full - artificial)


class PhaseCountTests(unittest.TestCase):
    def test_supply_mapping_refuses_unchecked_producer_offsets(self):
        p = mttkrp(8,8,8,8)
        x,u = p.statements.values()
        shifted = replace(x,operands=(Access("v","jl",offsets=(1,0)),x.operands[1]))
        q = Program(p.extents,(shifted,u),p.outputs,shapes={"v":(9,8)})
        counts = phase_bounds(q,"u",8)
        self.assertEqual(len(counts),1)
        self.assertEqual(counts[0].scope.made_once,("x",))

    def test_strongest_integer_budget_agrees_with_an_exhaustive_scan(self):
        # Every budget from S+1 up to one past the point where the cap covers the work, scanned directly.
        p = mttkrp(8, 8, 8, 8)
        for bound, cap, artificial, floor, work in [
            (phase_bounds(p, "u", 8)[0], g, 512, 704, 4096), (phase_bounds(p, "u", 8)[1], lambda x: f(x) + g(x), 0, 704, 4096),
            (phase_bounds(p, "u", 8)[2], f, 0, 704, 4096), (phase_bounds(gemm(8, 8, 8), "C", 8)[0], g, 0, 192, 512),
        ]:
            with self.subTest(scope=bound.scope):
                best = max(range(9, 700), key=lambda x: (count(x, work, cap, artificial, floor), -x))
                self.assertEqual((bound.value, bound.budget, bound.artificial, bound.compulsory),
                                 (count(best, work, cap, artificial, floor), best, artificial, floor))
        self.assertEqual([(b.value, b.budget) for b in phase_bounds(p, "u", 8)], [(2498, 22), (1551, 19), (3212, 19)])
        # The stopping rule against the full scan, on the matrix square, MTTKRP's compute-once count, its mixed sum of two caps
        # and a linear cap: the scan agrees in value and, where its maximum is unique, in budget, and the rule stops far short.
        square = WorkCap.from_weights((Fraction(1), Fraction(1, 2)))  # 2 (X/3)^(3/2)
        fused = WorkCap.from_weights((Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))
        half = WorkCap.from_weights((Fraction(1, 2),) * 3)
        linear = WorkCap.from_weights((Fraction(1, 2), Fraction(1, 2)))  # X / 2
        for bound, cap, artificial, work, rule, expected in [
            (phase_bound(8, 512, (square,), floor=128), square.floor, 0, 512, "envelope", None),
            (phase_bounds(p, "u", 8)[0], g, 512, 4096, "envelope", (2498, 22)),
            (phase_bound(8, 4096, (fused, half)), lambda x: f(x) + g(x), 0, 4096, "envelope", (1551, 19)),
            (phase_bound(8, 512, (linear,)), linear.floor, 0, 512, "closed form", (1015, 1023)),
        ]:
            with self.subTest(rule=rule, work=work):
                scanned = [(count(x, work, cap, artificial), x) for x in range(9, 2000)]
                top = max(value for value, _ in scanned)
                winners = [x for value, x in scanned if value == top]
                end = next(x for value, x in scanned if x > winners[-1] and cap(x) >= work)
                self.assertEqual((bound.value, bound.stop.rule), (top, rule))
                self.assertIn(bound.budget, winners)  # A strongest budget: the first the rule reaches.
                if len(winners) == 1:
                    self.assertEqual(bound.budget, winners[0])
                if expected:
                    self.assertEqual((bound.value, bound.budget), expected)
                self.assertLess(bound.stop.evaluated, (end - 8) // 4)  # Far short of the full scan.
                if rule == "envelope":
                    self.assertLessEqual(bound.stop.estimate[0], bound.stop.estimate[1])
                    self.assertLessEqual(bound.stop.estimate[1], bound.value)  # The enclosed estimate has fallen to the count.
        # A compulsory floor may mask the entire curve. It must not change its maximizer.
        below = phase_bound(32, 512, (half,), floor=192)
        values = {x: count(x, 512, g, capacity=32) for x in range(33, 193)}
        self.assertEqual((below.term, below.budget, below.value), (max(values.values()), max(values, key=values.get), 192))

    def test_a_right_end_used_only_to_stop_is_not_an_evaluated_term(self):
        # With c(X) = floor(X/2), the right ends for 1, 2, 3 and 4 full phases are 19, 9, 7 and 5, found here from the cap alone.
        # At X=5 the affine upper bound 2(10 + 4) - 3*4 = 16 already ties the best term, so the walk stops there without a term.
        def phases(x):
            """Count the full phases the cap leaves before the last one at budget x."""
            return -(-10 // (x // 2)) - 1

        ends = [max(x for x in range(4, 21) if phases(x) == full) for full in (1, 2, 3, 4)]
        self.assertEqual(ends, [19, 9, 7, 5])
        # The charge rides on both sides of the comparison: the tie at X=5 survives it.
        linear = WorkCap.from_weights((Fraction(1, 2), Fraction(1, 2)))
        for charge in (0, 17):
            with self.subTest(artificial=charge):
                bound = phase_bound(3, 10, (linear,), artificial=charge, scope=Scope(made_once=("x",)))
                self.assertEqual((bound.term, bound.budget, bound.value), (16 - charge, 19, max(0, 16 - charge)))
                self.assertEqual((bound.stop.rule, bound.stop.evaluated, bound.stop.through), ("right ends", len(ends) - 1, ends[-1]))

    def test_counts_at_one_budget_compare_before_the_budget_changes(self):
        p = mttkrp(8, 8, 8, 8)
        for budget, values in {19: (2491, 1551, 3212), 20: (2368, 1488, 3060), 22: (2498, 1540, 3178), 24: (2464, 1520, 3120)}.items():
            with self.subTest(budget=budget):
                bounds = phase_bounds(p, "u", 8, budget=budget)
                self.assertEqual([b.value for b in bounds], list(values))
                self.assertEqual([b.budget for b in bounds], [budget] * 3)
        self.assertEqual([b.cap for b in phase_bounds(p, "u", 8, budget=20)], [17, 33, 16])
        self.assertEqual([phase_bounds(gemm(8, 8, 8), "C", 8, budget=b)[0].value for b in (19, 24)], [374, 368])

    def test_a_group_counts_its_members_points_under_the_sum_of_their_caps(self):
        # A group's work cap at one budget is the sum of its members' caps there, each under a certified cover, so a shared
        # input is charged to every member that reads it; the phase's marks charge it once. The strongest count agrees with a
        # scan of that formula, and it bounds every replayed trace that makes each intermediate once at the same capacity.
        program = ritj(8, 8)
        counts = group_counts(program, ("V", "J"), 3)
        best = counts[0]
        self.assertEqual((best.cover, len(best.covers), [cover.incidence == program.incidence(name) for cover, name in zip(best.covers, ("V", "J"))]),
                         (None, 2, [True, True]))
        self.assertEqual((best.compulsory, best.artificial, best.cap, best.budget), (640, 8, 4, 6))  # 3 marks in each of 255 phases.
        work = sum(program.work_of(name) for name in ("V", "J"))
        self.assertEqual(work, 1024)  # V: 64 steps for each of 8 words; J: 8 steps for each of 64 words.
        scanned = []
        for x in range(4, 300):
            cap = sum(cover.cap(program.statements[name].accesses).floor(x) for cover, name in zip(best.covers, ("V", "J")))
            scanned.append((max(640, (x - 3) * (max(0, -(-work // cap) - 1)) - 8) if cap else 640, x, cap))
        top = max(value for value, _, _ in scanned)
        self.assertEqual((best.value, best.cap), (top, dict((x, cap) for _, x, cap in scanned)[best.budget]))  # cap is the members' sum at X.
        self.assertIn(best.budget, [x for value, x, _ in scanned if value == top])
        self.assertEqual(best.scope, Scope(made_once=("V",)))
        self.assertEqual(top, 757)  # V alone counts the same: J has its work and its cap, so joining them changes nothing.
        self.assertEqual(group_counts(program, ("V", "J"), 3, budget=6)[0].cap,
                         sum(cover.cap(program.statements[name].accesses).floor(6) for cover, name in zip(counts[0].covers, ("V", "J"))))
        # Lower bound: every replayed trace of the declared points that makes V once and fits the capacity pays at least the count.
        # The fallback stores V and loads it back, and E is read twice; J's 64 accumulators stay resident through its statement.
        run = replay(program, None, program.total_words, trace_in_statement_order(program, release=True))
        self.assertEqual((run.traffic, run.peak, run.updates), (1168, 66, program.work))
        self.assertLessEqual(group_counts(program, ("V", "J"), run.peak)[0].value, run.traffic)
        large = mttkrp(8, 8, 8, 8)
        for order in (BoxOrder("u", {"i": 2, "l": 2}), StatementOrder(release=False)):  # Stored in boxes; all retained.
            run = replay(large, None, large.total_words, order.trace(large))
            self.assertEqual(run.updates, large.work)  # Nothing made twice: inside the group's scope.
            self.assertLessEqual(group_counts(large, ("x", "u"), run.peak)[0].value, run.traffic)
        # Tiny exact optima: the group's count never exceeds the least traffic any legal strict trace attains. The exact
        # search's attaining order at the compulsory-traffic threshold is replayed as that witness, under the strict rule.
        matrix, tensor = [[1, 2], [3, 4]], [[[1, 2], [3, 4]], [[1, 2], [3, 4]]]
        for p, group, data in [(fusion(2, 2, 2), ("h", "y"), {"T": tensor, "v": [1, 2], "w": [3, 4]}),
                               (mttkrp(2, 2, 2, 2), ("x", "u"), {"t": tensor, "v": matrix, "w": matrix}),
                               (ritj(2, 2), ("V", "J"), {"E": tensor, "D": matrix})]:
            with self.subTest(group=group):
                threshold = min_capacity_at_compulsory_traffic(p)
                run = replay(p, data, threshold.capacity, emit_moves_for_grouped_updates(p, [threshold.order]), recomputation=False)
                self.assertEqual((run.updates, run.traffic), (p.work, p.compulsory))
                self.assertLessEqual(group_counts(p, group, threshold.capacity)[0].value, run.traffic)
        # A member without a certified cover leaves the group nothing to count it with.
        uncovered = Program({"n": 3}, [
            Statement(Access("a", ""), Access("b", ""), Access("score", ""), "n"),
            Statement(Access("score", ""), Access("c", ""), Access("total", ""), ""),
        ], ("total",))
        self.assertEqual((group_counts(uncovered, ("score", "total"), 4), group_counts(uncovered, ("total",), 4)), ((), ()))

    def test_bounds_name_the_traces_they_cover(self):
        once, mixed, local = phase_bounds(mttkrp(8, 8, 8, 8), "u", 8)
        # The scope is data: the tensors a trace outside the strict rule must make once, and any phase-local premise with its budget.
        self.assertEqual((once.scope, mixed.scope, local.scope),
                         (Scope(made_once=("x",)), EVERY_TRACE, Scope(phase_local=PhaseLocal("x", 19))))
        # Against a rule: permitting x to repeat leaves the compute-once count off every trace and no rule admits the local one.
        self.assertEqual([scope.covers(frozenset({"x"})) for scope in (once.scope, mixed.scope, local.scope)], [False, True, False])
        self.assertEqual([scope.covers(frozenset()) for scope in (once.scope, mixed.scope, local.scope)], [True, True, False])
        self.assertEqual([str(scope) for scope in (once.scope, mixed.scope, local.scope)], [
            "every legal trace under the strict rule, and elsewhere only a trace that makes each x once",
            "every legal trace under every rule",
            "only a trace whose every consumed x is made in its consumer's counting phase at this budget, as phase_local_holds checks"])
        self.assertGreater(local.value, once.value)  # Stronger, and conditional on that premise.
        # The last counting phase holds the work the full phases leave: 8^4 updates in each case.
        self.assertEqual([(b.cap, b.full_phases, b.last_phase) for b in (once, mixed, local)], [(19, 215, 11), (29, 141, 7), (14, 292, 8)])
        self.assertEqual([b.cap * b.full_phases + b.last_phase for b in (once, mixed, local)], [4096] * 3)
        self.assertEqual([b.scope for b in phase_bounds(gemm(8, 8, 8), "C", 8)], [EVERY_TRACE])

    def test_premises_are_read_from_the_declaration(self):
        chained = Program(dict(i=2, j=2, k=2, l=2), (
            Statement(Access("v", "jl"), Access("w", "kl"), Access("c", "jkl"), ""),
            Statement(Access("c", "jkl"), Access("s", "jkl"), Access("x", "jkl"), ""),
            Statement(Access("t", "ijk"), Access("x", "jkl"), Access("u", "il"), "jk")), outputs=("u",))
        # A product reduced over several steps, with one declared step, or made from another product does not
        # charge all of its inputs in its phase.
        x, u = mttkrp(8, 8, 8, 8).statements.values()
        one_step = Program(dict(i=8, j=8, k=8, l=8, m=1), (replace(x, reduction="m"), u), ("u",))
        for program, statement, product in [(fusion(2, 2, 2), "y", "h"), (chained, "u", "x"), (one_step, "u", "x")]:
            with self.subTest(statement=statement, extents=dict(program.extents)):
                self.assertEqual(len(phase_bounds(program, statement, 8)), 1)
                self.assertEqual(phase_bounds(program, statement, 8)[0].scope, Scope(made_once=(product,)))
                with self.assertRaisesRegex(ValueError, "has no phase-local count"):
                    phase_local_holds(program, statement, [], 8, 19)
        # Dropping that axis of extent one is the only change that forms the factor counts.
        self.assertEqual(len(phase_bounds(Program(dict(i=8, j=8, k=8, l=8), (x, u), ("u",)), "u", 8)), 3)
        # A product that is also a final output is computed once under every rule, and its final store pays its own mark.
        once = phase_bounds(Program(dict(i=8, j=8, k=8, l=8), (x, u), outputs=("u", "x")), "u", 8)[0]
        self.assertEqual((once.value, once.budget, once.artificial, once.scope), (3010, 22, 0, EVERY_TRACE))
        # A destination created at step zero is a mark only when its final store pays for it: an intermediate destination
        # is created without a transfer, so the counts that use the factors are not formed for it.
        (three,) = phase_bounds(mttkrp_then_dot(outputs=("z",)), "u", 8)
        self.assertEqual((three.value, three.artificial), (2434, 576))  # Both x and u are made once, 3010 - 512 - 64.
        self.assertEqual(three.scope, Scope(made_once=("x", "u")))
        self.assertEqual([b.value for b in phase_bounds(mttkrp_then_dot(outputs=("u", "z")), "u", 8)], [2498, 1551, 3212])

    def test_composed_factors_cover_the_consumer_after_permuting_the_product(self):
        # y[c,a,b] read as y[l,j,k] makes p[j,l] and q[k,l] the two consumer projections.
        maker = Statement(Access("p", "ac"), Access("q", "bc"), Access("y", "cab"), "")
        consumer = Statement(Access("y", "ljk"), Access("r", "ijk"), Access("z", "il"), "jk")
        for i, j, k, l, capacity, budget, expected in [
            (2, 2, 3, 4, 3, 6, [(45, 6), (40, 6), (69, 6)]),
            (8, 8, 8, 8, 8, 20, [(2368, 20), (1488, 20), (3060, 20)]),
            (8, 8, 8, 8, 8, None, [(2498, 22), (1551, 19), (3212, 19)]),
        ]:
            p = Program(dict(i=i, j=j, k=k, l=l, a=j, b=k, c=l), (maker, consumer), ("z",))
            with self.subTest(extents=p.extents, budget=budget):
                bounds = phase_bounds(p, "z", capacity, budget=budget)
                self.assertEqual([(b.value, b.budget) for b in bounds], expected)
        # Each supply class is listed as the accesses it charges in the consumer's coordinates, so that a checker maps the
        # factors through the correspondence, the producer's dimension paired with the axis of the read that selects it.
        p = Program(dict(i=8, j=8, k=8, l=8, a=8, b=8, c=8), (maker, consumer), ("z",))
        made, arriving = phase_bounds(p, "z", 8)[1].classes
        self.assertEqual((made.roles, made.correspondence, made.cap),
                         ((Access("r", "ijk"), Access("p", "jl"), Access("q", "kl"), Access("z", "il")), (("c", "l"), ("a", "j"), ("b", "k")), 14))
        self.assertEqual((arriving.roles, arriving.correspondence, arriving.cap),
                         ((Access("y", "ljk"), Access("r", "ijk"), Access("z", "il")), (), 15))

    def test_shared_factor_storage_is_charged_once_after_checking_the_role_cover(self):
        base = mttkrp(2, 2, 2, 32)
        maker, consumer = base.statements.values()
        shared = replace(maker, operands=(maker.left, Access(maker.left.name, "kl")))
        p = Program(base.extents, (shared, consumer), base.outputs)
        # Two factor roles on v: the least cover's tensor weights in thirds are (2, 2, 1), capping at 58; the equal weights
        # of the family cap at 136 there and are not kept.
        bounds = phase_bounds(p, "u", 13, budget=33)
        self.assertEqual([(b.cap, b.value) for b in bounds], [(36, 136), (94, 136), (58, 136)])
        made, incoming = bounds[1].classes
        self.assertEqual(made.charged, (("t", Fraction(2, 3)), ("v", Fraction(2, 3)), ("u", Fraction(1, 3))))
        self.assertEqual(bounds[1].charged, made.charged + incoming.charged)
        self.assertEqual(bounds[2].charged, made.charged)

        # The direct operand can share storage with a factor too: each cover sums A's two roles to one. The least cover is
        # (1/2, 1/2, 0, 0), capping at X, and the equal weights (1, 1/2, 1/2) by tensor cap at X^2/8: both 8 at X = 8, where
        # the thirds fixed before this family, an interior point of this program's cover polytope, gave 6.
        p = Program(dict(i=2, k=3), (
            Statement(Access("A", "ik"), Access("B", "k"), Access("x", "ik"), ""),
            Statement(Access("x", "ik"), Access("A", "ik"), Access("U", "i"), "k"),
        ), ("U",))
        self.assertEqual([b.cap for b in phase_bounds(p, "U", 3, budget=8)], [4, 12, 8])

    def test_a_stated_budget_must_exceed_the_capacity(self):
        half = WorkCap.from_weights((Fraction(1, 2),) * 3)
        with self.assertRaisesRegex(ValueError, "greater than capacity"):
            phase_bound(8, 4096, (half,), budget=8)
        with self.assertRaisesRegex(ValueError, "capacity of at least three"):
            phase_bounds(mttkrp(8, 8, 8, 8), "u", 2)
        with self.assertRaisesRegex(ValueError, "capacity of at least three"):
            phase_local_holds(mttkrp(8, 8, 8, 8), "u", [], 2, 5)

    def test_a_budget_holding_no_update_cannot_certify_the_last_phase(self):
        for weights in ((Fraction(1, 2),) * 3, (Fraction(1, 3),) * 3):
            cap = WorkCap.from_weights(weights)
            bound = phase_bound(1, 1, (cap,))
            self.assertEqual((bound.budget, bound.cap, bound.last_phase), (3, 1, 1))
            self.assertEqual((bound.stop.rule, bound.stop.through, bound.stop.evaluated), ("work fits one phase", 3, 1))
            with self.assertRaisesRegex(ValueError, "zero work cap"):
                phase_bound(1, 1, (cap,), budget=2)

    def test_the_envelope_counts_only_budgets_holding_an_update(self):
        # g(2) = 0. Scan to the first budget fitting all eight updates, independently of the stopping test.
        terms = {x: count(x, 8, g, capacity=1) for x in range(2, 13) if g(x)}
        self.assertEqual(g(12), 8)
        bound = phase_bound(1, 8, (WorkCap.from_weights((Fraction(1, 2),) * 3),))
        self.assertEqual((bound.term, bound.budget), (max(terms.values()), max(terms, key=terms.get)))
        self.assertEqual((bound.stop.rule, bound.stop.through), ("envelope", 7))
        self.assertEqual(bound.stop.evaluated, sum(x <= 7 for x in terms))  # 3 through 7; winner at 4.

    def test_half_power_class_floors_sum_and_optimizer_matches_scan(self):
        from deinsum.covers import HalfPowerWorkCap
        # At X=4 first term is 2/3 and second is 1: flooring
        # before summing happens to agree. At X=3 both are <1,
        # but their sum is >1: it is one integer work class.
        mixed = HalfPowerWorkCap(((2, Fraction(1, 6)), (3, Fraction(1, 8))))
        self.assertEqual(mixed.floor(3), 1)
        self.assertEqual(mixed.floor(4), 1)
        # Independent exact comparison for A+B sqrt(X) >= n.
        for x in range(1, 100):
            a,b = Fraction(x,6), Fraction(x,8)
            n = mixed.floor(x)
            self.assertTrue(n <= a or (n-a)**2 <= b*b*x)
            self.assertTrue(n+1 > a and (n+1-a)**2 > b*b*x)
        base = WorkCap.from_weights((Fraction(1,2),)*3)
        for caps in ((mixed,), (base,mixed), (HalfPowerWorkCap(((2,Fraction(1,3)),)),)):
            for capacity in (3,7,11):
                for work in (31,113,517):
                    with self.subTest(caps=caps, capacity=capacity, work=work):
                        terms = {}
                        for x in range(capacity+1, 2000):
                            size = sum(c.floor(x) for c in caps)
                            if size:
                                terms[x] = (x-capacity)*((work-1)//size)
                            if size >= work:
                                break
                        best = phase_bound(capacity, work, caps)
                        self.assertEqual(best.term, max(terms.values()))
                        self.assertEqual(terms[best.budget], best.term)
        with self.assertRaises(ValueError):
            HalfPowerWorkCap(((3,0.5),))

    def test_face_sum_uses_exact_radicals_and_integer_boundaries(self):
        from deinsum.covers import FaceSumWorkCap
        # Exact but non-dyadic summands 1/3 and 2/3 at X=4.
        exact = FaceSumWorkCap(((2, Fraction(1,6)), (4, Fraction(2,3))))
        self.assertEqual(exact.floor(4), 1)
        cap = FaceSumWorkCap(((4, Fraction(1,3)), (5, Fraction(1,6)), (7,Fraction(1,8))))
        # Independent high precision evaluation on these small budgets.
        from decimal import Decimal, localcontext
        with localcontext() as ctx:
            ctx.prec = 80
            for x in range(1,101):
                expected = sum(Decimal(c.numerator)/c.denominator *
                               (Decimal(x)/d)**(Decimal(d)/2) for d,c in cap.terms)
                self.assertEqual(cap.floor(x), int(expected))
        base = WorkCap.from_weights((Fraction(1,2),)*3)
        for capacity in (3,8,13):
            for work in (30,300,3000):
                terms = {}
                for x in range(capacity+1,2000):
                    size = base.floor(x)+cap.floor(x)
                    if size:
                        terms[x] = (x-capacity)*((work-1)//size)
                    if size >= work:
                        break
                count = phase_bound(capacity,work,(base,cap))
                self.assertEqual(count.term,max(terms.values()))

    def test_a_count_with_artificial_charges_must_name_a_justified_marking_rule(self):
        # Either protect all executions or name the selected-lineage proof.
        linear = WorkCap.from_weights((Fraction(1, 2), Fraction(1, 2)))
        with self.assertRaisesRegex(ValueError, "artificial charges needs a scope"):
            phase_bound(3, 10, (linear,), artificial=17)
        charged = phase_bound(3, 10, (linear,), artificial=17, scope=Scope(made_once=("x",)))
        self.assertEqual((charged.scope.covers(frozenset({"x"})), charged.scope.covers(frozenset())), (False, True))
        selected = phase_bound(3,10,(linear,),artificial=17,lineage_marks=("x",))
        self.assertEqual(selected.lineage_marks,("x",))
        self.assertTrue(selected.scope.covers(frozenset({"x"})))
        with self.assertRaisesRegex(ValueError,"distinct tensors"):
            phase_bound(3,10,(linear,),artificial=17,lineage_marks=("x","x"))
        terminal = phase_bound(3,10,(linear,),artificial=17,terminal_marks=("x",))
        self.assertEqual(terminal.terminal_marks,("x",))
        self.assertTrue(terminal.scope.covers(frozenset({"x"})))
        with self.assertRaisesRegex(ValueError,"outside other marking premises"):
            phase_bound(3,10,(linear,),artificial=17,lineage_marks=("x",),terminal_marks=("x",))


class PhaseLocalPremiseTests(unittest.TestCase):
    def test_a_mixed_tie_keeps_the_least_covers_even_when_compute_once_prefers_half_weights(self):
        program = Program(dict(i=2, k=4), (
            Statement(Access("a", "k"), Access("b", "k"), Access("x", "k"), ""),
            Statement(Access("d", "ik"), Access("x", "k"), Access("u", "i"), "k"),
        ), ("u",))
        # Half weights cap the consumer at four rather than eight. In
        # the mixed count the local cap alone holds all eight updates.
        once, mixed, _ = phase_bounds(program, "u", 3, budget=8)
        self.assertEqual((once.cap, once.term, mixed.term), (4, 1, 0))
        self.assertEqual([part.cover.exponent for part in mixed.classes], [1, 1])

    def test_each_supply_class_takes_its_weights_from_the_covers_of_its_roles(self):
        # Roles the fixed thirds left uncovered take certified covers, the strongest term of the family kept. With an output of
        # one axis, l is covered by v and w alone: the optimal vertices of (t, v, w, u) are (1/2, 1/2, 1/2, 1/2), (1, 1, 0, 0)
        # and (1, 0, 1, 0), whose centroid (5/6, 1/2, 1/2, 1/6) caps at X^2 (5/12)^(5/6) / 4 (1/12)^(1/6), 28 at X = 19; the
        # equal weights cover too and, of the same exponent and the smaller constant, cap at X^2/16, 22. (t, x, u) takes
        # (1/2, 1, 1/2), X^2/8, 45, its equal weights not covering l.
        narrow = Program(dict(i=8, j=8, k=8, l=8), (
            Statement(Access("v", "jl"), Access("w", "kl"), Access("x", "jkl"), ""),
            Statement(Access("t", "ijk"), Access("x", "jkl"), Access("u", "i"), "jkl")), ("u",))
        once, mixed, local = phase_bounds(narrow, "u", 8, budget=19)
        self.assertEqual((once.cap, mixed.cap, local.cap), (45, 22 + 45, 22))
        self.assertEqual((once.scope, mixed.scope, local.scope),
                         (Scope(made_once=("x",)), EVERY_TRACE, Scope(phase_local=PhaseLocal("x", 19))))
        self.assertTrue(phase_local_holds(narrow, "u", [], 8, 19))  # Where the count exists, its premise is checkable on a trace.

    def test_roles_the_thirds_left_uncovered_take_certified_covers(self):
        # Only B[j,i] and U[i,j] cover j, at 2/3 under thirds on (T, B, D, U); the roles' own covers are taken instead, 1/2 on
        # each role, summed to 1 on B when it takes both factor roles. x alone covers i, j and k, so the incoming cap is X.
        for right, n, k, compulsory, local_cap in [("D", 64, 24, 11264, 1024), ("B", 2, 2, 12, 2048)]:
            p = Program(dict(i=n, j=n, k=k), (
                Statement(Access("B", "ij"), Access(right, "jk"), Access("x", "ikj"), ""),
                Statement(Access("T", "ik"), Access("x", "jki"), Access("U", "ij"), "k"),
            ), ("U",))
            with self.subTest(factor=right):
                bounds = phase_bounds(p, "U", 51, budget=128)
                self.assertEqual([b.value for b in bounds], [compulsory] * 3)  # A large capacity: every count stays at its floor.
                self.assertEqual([b.cap for b in bounds], [128, local_cap + 128, local_cap])

    def test_a_cut_between_product_and_consumer_breaks_the_premise(self):
        p = mttkrp(8, 1, 1, 1)
        trace = [Move("load", Word("v", (0, 0))), Move("load", Word("w", (0, 0)))]
        for row in range(8):  # Load t, make x, update a fresh u, store it and release u, t.
            trace += [Move("load", Word("t", (row, 0, 0))), Point("x", (0, 0, 0)), Point("u", (row, 0, 0, 0)),
                      Move("store", Word("u", (row, 0))), Move("drop", Word("u", (row, 0))), Move("drop", Word("t", (row, 0, 0)))]
        run = replay(p, {"t": [[[row]] for row in range(8)], "v": [[1]], "w": [[1]]}, 8, trace)
        self.assertEqual((run.updates, run.traffic), (16, 18))
        # At X=19 a phase holds eleven marks: row four loads t on the eleventh and its u starts the next phase.
        self.assertEqual([phase_local_holds(p, "u", trace, 8, x) for x in (19, 20, 22)], [False, True, True])
        self.assertEqual(run.traffic, phase_bounds(p, "u", 8, budget=20)[2].value)  # Covered there: 18 is its bound.
        with self.assertRaisesRegex(ValueError, "exactly one product"):
            phase_local_holds(gemm(2, 2, 2), "C", [], 8, 19)

    def test_no_verdict_where_no_conditional_count_exists(self):
        # A verdict could certify a trace only against a count that exists: h is reduced over steps, and u here
        # writes an intermediate. Neither statement has the conditional count.
        for program, statement in [(fusion(2, 2, 2), "y"), (mttkrp_then_dot(outputs=("z",)), "u")]:
            with self.subTest(statement=statement):
                self.assertEqual(len(phase_bounds(program, statement, 8)), 1)
                with self.assertRaisesRegex(ValueError, "has no phase-local count"):
                    phase_local_holds(program, statement, [], 8, 19)
        # An axis of the product that no factor, direct input or output indexes leaves the roles without a cover.
        loose = Program(dict(i=2, j=2, k=2, m=2), (
            Statement(Access("v", "j"), Access("w", "k"), Access("x", "jkm"), ""),
            Statement(Access("t", "ij"), Access("x", "jkm"), Access("u", "i"), "jkm")), ("u",))
        self.assertEqual(len(phase_bounds(loose, "u", 8)), 1)
        with self.assertRaisesRegex(ValueError, "has no phase-local count"):
            phase_local_holds(loose, "u", [], 8, 19)

    def test_the_compared_schedules_do_not_satisfy_the_premise(self):
        p = mttkrp(8, 8, 8, 8)
        ones = [[1] * 8 for _ in range(8)]
        inputs = {"t": [[[1] * 8 for _ in range(8)] for _ in range(8)], "v": ones, "w": ones}
        once, mixed, local = phase_bounds(p, "u", 8)
        stored = replay(p, inputs, 8, store_x_then_tile_u(p, 2, 2))
        again = replay(p, inputs, 8, recompute_x_in_box(p, 4, 1, hold={"w": "jk"}))
        self.assertEqual((stored.traffic, again.traffic), (5248, 5312))
        self.assertGreaterEqual(stored.traffic, max(once.value, mixed.value))  # It makes each x once.
        self.assertGreaterEqual(again.traffic, mixed.value)  # It makes x again: only the count for every trace covers it.
        for schedule in (lambda: store_x_then_tile_u(p, 2, 2), lambda: recompute_x_in_box(p, 4, 1, hold={"w": "jk"})):
            self.assertEqual([phase_local_holds(p, "u", schedule(), 8, x) for x in (19, 20, 22)], [False, False, False])

    def test_every_swept_capacity_bounds_the_schedules_that_fit_it(self):
        p = mttkrp(8, 8, 8, 8)
        ones = [[1] * 8 for _ in range(8)]
        inputs = {"t": [[[1] * 8 for _ in range(8)] for _ in range(8)], "v": ones, "w": ones}
        stored = replay(p, inputs, 8, store_x_then_tile_u(p, 2, 2))  # Fits every capacity from seven; makes each x once.
        again = replay(p, inputs, 8, recompute_x_in_box(p, 4, 1, hold={"w": "jk"}))  # Makes x again.
        for capacity, bounds in {8: (2498, 1551), 9: (2283, 1430), 10: (2128, 1330), 11: (2008, 1254),
                                 12: (1903, 1188), 13: (1802, 1128), 16: (1535, 1000), 26: (1100, 742)}.items():
            with self.subTest(capacity=capacity):
                once, mixed = phase_bounds(p, "u", capacity)[:2]
                self.assertEqual((once.value, mixed.value), bounds)
                self.assertGreaterEqual(stored.traffic, max(once.value, mixed.value))
                self.assertGreaterEqual(again.traffic, mixed.value)
