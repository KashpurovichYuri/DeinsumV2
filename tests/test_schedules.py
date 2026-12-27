"""Check schedule construction, candidate comparison and replay when domain and reduction orders differ."""

from collections import Counter
from itertools import chain
import unittest

from deinsum import (
    Access, BoxOrder, BoxSequence, Candidate, Move, Point, Program, Replay, Statement, Word, analyze_io, best_feasible_candidate_by_replay,
    box_spans, box_supplies, box_updates, candidate_orders, consume_each_h, emit_moves_for_grouped_updates, fusion, gemm, mttkrp,
    recompute_h_in_place, recompute_x_in_box, replay, replay_candidates, reuse_each_x_across_rows, schedule_in_statement_order,
    trace_in_statement_order, store_x_then_tile_u,
)
from papers.notes.control_declarations import ritj
from tests.declarations import fan_out


def points(trace):
    """Keep only the updates of a trace, dropping its memory moves."""
    return [op for op in trace if isinstance(op, Point)]


def stores(trace):
    """Count the stores of a trace."""
    return sum(isinstance(op, Move) and op.action == "store" for op in trace)


def stores_of(array, trace):
    """Count the stores of one tensor's words in a trace."""
    return moves_of(array, "store", trace)


def moves_of(array, action, trace):
    """Count the moves of one kind on one tensor's words in a trace."""
    return sum(isinstance(op, Move) and op.action == action and op.word.array == array for op in trace)


class ScheduleTests(unittest.TestCase):
    def test_candidate_comparison_measures_a_recompute_only_under_permission(self):
        p = mttkrp(2, 2, 2, 2)
        data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}

        def recompute():
            """Make x[0,0,0] again after the stored statement order has finished."""
            stored = trace_in_statement_order(p, release=True)
            return chain(stored, (Move("load", Word("v", (0, 0))), Move("load", Word("w", (0, 0))),
                                  p.point("x", j=0, k=0, l=0)))

        # The prescribed order transfers 24 + 12 words in 24 updates; the recompute adds two reads and one update.
        self.assertEqual(best_feasible_candidate_by_replay(p, data, 10, [("recompute", recompute())]),
                         ("recompute", Replay({"u": [[58, 39], [67, 49]]}, 26, 12, 10, 25)))
        with self.assertRaisesRegex(ValueError, "out-of-order or repeated update"):
            best_feasible_candidate_by_replay(p, data, 10, [("recompute", recompute())], recomputation=False)
        with self.assertRaisesRegex(ValueError, "out-of-order or repeated update"):  # Illegal even after exceeding S.
            replay_candidates(p, data, 2, [("stored", trace_in_statement_order(p, release=True)),
                                           ("recompute", recompute())], recomputation=False)

    def test_traffic_and_peak_tie_is_broken_by_fewer_updates(self):
        p = fusion(2, 2, 2)
        data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}

        self.assertEqual(replay(p, data, 7, recompute_h_in_place(p)), Replay({"y": [-4, 0]}, 12, 2, 7, 14))
        self.assertEqual(replay(p, data, 7, consume_each_h(p)), Replay({"y": [-4, 0]}, 12, 2, 7, 12))
        for inputs, outputs in [(data, {"y": [-4, 0]}), (None, None)]:  # The same choice with and without values.
            for names in [("consume", "recompute"), ("recompute", "consume")]:
                traces = {"consume": consume_each_h, "recompute": recompute_h_in_place}
                with self.subTest(inputs=inputs, first=names[0]):
                    candidates = [(name, traces[name](p)) for name in names] + [("another consume", consume_each_h(p))]
                    best = best_feasible_candidate_by_replay(p, inputs, 7, candidates)
                    self.assertEqual(best, ("consume", Replay(outputs, 12, 2, 7, 12)))

    def test_an_illegal_candidate_is_an_error_without_values_never_a_miss_or_a_winner(self):
        p = gemm(1, 1, 2)
        unstored = (op for op in trace_in_statement_order(p) if not (isinstance(op, Move) and op.word.array == "C"))
        # Without the final store the trace moves fewer words, so a checker that skipped it would prefer it.
        with self.assertRaisesRegex(ValueError, "unstored output"):
            best_feasible_candidate_by_replay(p, None, 3, [("unstored", unstored), ("complete", trace_in_statement_order(p))])

    def test_candidate_orders_make_a_fresh_trace_in_a_stable_tie_breaking_order(self):
        p = fusion(2, 2, 2)
        for strategy in ("reuse", "recompute"):
            with self.subTest(strategy=strategy):
                release, retain = candidate_orders(p, strategy)[:2]  # The statement orders come first; the boxes follow.
                self.assertEqual((release.label, retain.label),
                                 ("statement order, store and release", "statement order, retain intermediates"))
                released = list(release.trace(p))
                self.assertEqual(released, list(release.trace(p)))  # A fresh trace on each request.
                # Released: y reads four stored h words back. Retained: each h is consumed where it was made.
                self.assertEqual((stores_of("h", released), moves_of("h", "load", released)), (4, 4))
                self.assertEqual((stores_of("h", list(retain.trace(p))), moves_of("h", "load", list(retain.trace(p)))), (0, 0))
        with self.assertRaisesRegex(ValueError, "strategy"):
            candidate_orders(p, "spill")

    def test_a_family_has_one_rule_even_if_a_later_candidate_changes_the_mapping(self):
        p, data = fusion(1, 1, 1), {"T": [[[2]]], "v": [3], "w": [5]}
        h, y = p.point("h", i=0, j=0, k=0), p.point("y", i=0, j=0)

        def candidates(rule):
            """Offer a fitting strict trace, then try to enable a repeated h."""
            yield "once", emit_moves_for_grouped_updates(p, [[h, y]])
            rule["h"] = True
            yield "repeat", emit_moves_for_grouped_updates(p, [[h, h, y]])

        for compare in (best_feasible_candidate_by_replay, replay_candidates):
            rule = {"h": False}
            with self.subTest(compare=compare.__name__):
                with self.assertRaisesRegex(ValueError, "repeated update"):
                    compare(p, data, 3, candidates(rule), recomputation=rule)
                with self.assertRaisesRegex(ValueError, "final output"):
                    compare(p, data, 3, [], recomputation={"y": True})

    def test_named_schedules_ignore_extent_dictionary_order(self):
        for original, data, candidate, expected in [
            (fusion(1, 2, 3), {"T": [[[1, 2, 3], [4, 5, 6]]], "v": [1, -2, 0], "w": [2, 5]},
             consume_each_h, {"y": [-36]}),
            (mttkrp(1, 2, 3, 1), {"t": [[[1, 2, 3], [4, 5, 6]]], "v": [[2], [5]], "w": [[1], [-2], [0]]},
             lambda p: reuse_each_x_across_rows(p, 1), {"u": [[-36]]}),
            (mttkrp(1, 2, 3, 1), {"t": [[[1, 2, 3], [4, 5, 6]]], "v": [[2], [5]], "w": [[1], [-2], [0]]},
             lambda p: store_x_then_tile_u(p, 1, 1), {"u": [[-36]]}),
            (mttkrp(1, 2, 3, 1), {"t": [[[1, 2, 3], [4, 5, 6]]], "v": [[2], [5]], "w": [[1], [-2], [0]]},
             lambda p: recompute_x_in_box(p, 1, 1, hold={"w": "jk"}), {"u": [[-36]]}),
        ]:
            p = Program(dict(reversed(original.extents.items())), original.statements.values(), original.outputs)
            for schedule in (candidate, trace_in_statement_order):
                with self.subTest(outputs=p.outputs, schedule=schedule):
                    self.assertEqual(replay(p, data, 32, schedule(p)).outputs, expected)

    def test_trace_in_statement_order_keeps_the_old_name_as_an_alias_under_its_former_release_flag(self):
        # The old name stays an alias until the milestone's review: it gives the same trace as trace_in_statement_order
        # and takes the flag under its former spelling only; the new spelling belongs to the new name.
        p = fusion(1, 1, 1)
        retained = list(trace_in_statement_order(p))
        released = list(trace_in_statement_order(p, release=True))
        self.assertNotEqual(retained, released)
        self.assertEqual(list(schedule_in_statement_order(p)), retained)
        self.assertEqual(list(schedule_in_statement_order(p, release_between_statements=True)), released)
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'release'"):
            schedule_in_statement_order(p, release=True)

    def test_release_policy_changes_memory_moves_but_not_the_arithmetic(self):
        weighted_sum = Program(
            {"i": 2, "k": 3},
            [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), reduction="k"),
             Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), reduction="i")],
            outputs=("score",),
        )
        for p, data in [
            (fusion(2, 3, 2), {"T": [[[1 + (i * 3 + j) * 2 + k for k in range(2)] for j in range(3)] for i in range(2)],
                               "v": [2, -1], "w": [3, -2, 4]}),
            (mttkrp(2, 2, 2, 2), {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]],
                                 "w": [[-2, 1], [5, 2]]}),
            (weighted_sum, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}),
        ]:
            with self.subTest(outputs=p.outputs):
                retained = list(trace_in_statement_order(p))
                released = list(trace_in_statement_order(p, release=True))
                self.assertEqual(points(retained), points(released))
                self.assertGreater(stores(released), stores(retained))
                capacity = sum(t.size for t in p.tensors.values())
                self.assertEqual(replay(p, data, capacity, retained).outputs, replay(p, data, capacity, released).outputs)


    def test_a_supplied_box_makes_each_word_once_before_its_first_read_in_any_operand(self):
        # x[j] = a[j]·b[j], then y[i] = Σⱼ t[i,j]·x[j]·x[j]: a consumer of three operands reads the intermediate
        # through two of them. A box of one row making x again makes each x[j] once, at its first read in either
        # operand, and once more in the other row's box, so the rule must permit x. In each box: x(0) loads a[0]
        # and b[0] and makes x[0], dropped unsaved after y's first read; y(·,0) loads t[·,0] and holds y; x(1) loads
        # a[1] and b[1], four words resident with y and x[1]; y(·,1) loads t[·,1], and y is stored and released.
        # Reads per box: a 2, b 2, t 2; writes y once; peak 4, first at x(1) of the first box; work 4 per box.
        maker = Statement(output=Access("x", "j"), operands=(Access("a", "j"), Access("b", "j")), reduction="")
        consumer = Statement(output=Access("y", "i"), operands=(Access("t", "ij"), Access("x", "j"), Access("x", "j")), reduction="j")
        p = Program({"i": 2, "j": 2}, [maker, consumer], ("y",))
        self.assertEqual(box_supplies(p, "y"), ("x",))
        self.assertEqual([order.label for order in candidate_orders(p, "reuse")[:2]], ["statement order, store and release", "statement order, retain intermediates"])
        data = {"a": [2, 3], "b": [5, 7], "t": [[1, -1], [2, 1]]}
        order = BoxOrder("y", {"i": 1}, supply="x")
        run = replay(p, data, p.total_words, order.trace(p), {"x": True})
        y = [sum(t * (a * b) ** 2 for t, a, b in zip(row, data["a"], data["b"])) for row in data["t"]]
        self.assertEqual(run, Replay({"y": y}, reads=2 * (2 + 2 + 2), writes=2, peak=4, updates=2 * 4))
        self.assertEqual((run.resident_at_peak, run.peak_at), ((Word("a", (1,)), Word("b", (1,)), Word("x", (1,)), Word("y", (0,))), Point("x", (1,))))
        with self.assertRaisesRegex(ValueError, "cannot drop unsaved live word: Word\\(array='x', indices=\\(0,\\)"):
            replay(p, data, p.total_words, order.trace(p), False)  # The box's moves drop each x unsaved: the strict rule refuses.

    def test_the_family_offers_a_sequence_for_each_connected_group_whose_members_reduce(self):
        # One sequence per combination of the members' sides, the members in declaration order, offered after the single boxes.
        # RI-TJ's p, i and j by one to four give 64, of which exactly one fits three words; fusion's h and y give 8 at 2^3 and 64
        # at 8^3. A group with a member that has no reduction, as MTTKRP's x, or no free axis to tile, gets none: that member
        # runs whole, which a box of the other already does.
        program = ritj(8, 8)
        orders = candidate_orders(program, "reuse")
        self.assertEqual([isinstance(order, BoxSequence) for order in orders], [False] * 22 + [True] * 64)
        fitting = [order.label for order in orders[22:] if replay(program, None, program.total_words, order.trace(program)).peak <= 3]
        self.assertEqual(fitting, ["V in boxes of p by 1, then J in boxes of i by 1, j by 1"])
        self.assertEqual(candidate_orders(program, "recompute")[-1].label, "V in boxes of p by 4, then J in boxes of i by 4, j by 4")
        first = next(order for order in candidate_orders(fusion(2, 2, 2), "reuse") if isinstance(order, BoxSequence))
        self.assertEqual(first.label, "h in boxes of i by 1, j by 1, then y in boxes of i by 1")
        self.assertEqual([len([order for order in candidate_orders(p, "reuse") if isinstance(order, BoxSequence)])
                          for p in (fusion(2, 2, 2), fusion(8, 8, 8), mttkrp(8, 8, 8, 8))], [8, 64, 0])
        uncut = Program({"i": 2, "k": 2, "j": 2}, [Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k"),
                                                  Statement(Access("C", "ij"), Access("W", "ij"), Access("s", ""), "ij")], ("s",))
        self.assertFalse(any(isinstance(order, BoxSequence) for order in candidate_orders(uncut, "reuse")))

    def test_subgroup_sequences_run_nonmembers_in_declaration_order(self):
        # Boxing (h,y) still owes z; boxing (h,z) must run y between them.
        p = fan_out()
        inputs = {"A": [[1, 2], [-1, 0]], "B": [[2, 1], [3, -1]], "w": [1, 2], "v": [2, -1]}
        pairs = [order for order in candidate_orders(p, "reuse") if isinstance(order, BoxSequence) and len(order.members) == 2
                 and all(set(member.sides.values()) == {1} for member in order.members)]
        self.assertEqual([tuple(member.statement for member in order.members) for order in pairs], [("h", "y"), ("h", "z")])
        for order in pairs:
            with self.subTest(order=order.label):
                trace = list(order.trace(p))
                self.assertEqual([op.statement for op in points(trace)], ["h"] * 8 + ["y"] * 4 + ["z"] * 4)
                self.assertEqual(replay(p, inputs, 4, trace, False).outputs, {"y": [6, -4], "z": [18, -1]})

    def test_a_supplied_box_takes_sides_near_both_its_own_tile_and_the_fused_tile(self):
        # MTTKRP at 8^4, with u's own tile 8 by 8 and the pair's fused tile 4 by 8 on u's free axes. A stored box tries one to
        # four, seven and eight, as near u's own tile; a supplied box, making x again, tries those and the fused tile's
        # neighbourhood, one to five on i. A reference adds sides and removes none: no order leaves when either tile is added,
        # and the reuse family keeps every box that makes x once, i by 8.
        p = mttkrp(8, 8, 8, 8)
        own, fused = BoxOrder("u", {"i": 8, "l": 8}), BoxOrder("u", {"i": 4, "l": 8}, supply="x")

        def sides(orders, supplied):
            """Keep the side pairs of the box orders of one kind, supplied or stored."""
            return {(o.sides["i"], o.sides["l"]) for o in orders if isinstance(o, BoxOrder) and bool(o.supply) == supplied}

        def named(orders):
            """Identify each order by its label and the nesting its label leaves out."""
            return {(order.label, getattr(order, "within_step", None)) for order in orders}

        near_own = {(i, l) for i in (1, 2, 3, 4, 7, 8) for l in (1, 2, 3, 4, 7, 8)}
        plain, alone, both = (candidate_orders(p, "recompute", tiles) for tiles in (None, (own,), (own, fused)))
        self.assertEqual((sides(plain, True), sides(alone, True), sides(both, True)),
                         ({(i, l) for i in range(1, 5) for l in range(1, 5)}, near_own, near_own | {(5, l) for l in (1, 2, 3, 4, 7, 8)}))
        self.assertEqual((sides(plain, False), sides(alone, False), sides(both, False)),
                         ({(i, l) for i in range(1, 5) for l in range(1, 5)}, near_own, near_own))
        self.assertTrue(named(plain) <= named(alone) <= named(both))
        self.assertEqual(len(named(plain)), len(plain))  # Labels and nestings identify the orders, so nothing hides in the comparison.
        self.assertEqual(sides(candidate_orders(p, "reuse", (own, fused)), True), {(8, l) for l in (1, 2, 3, 4, 7, 8)})

    def test_the_family_offers_one_cut_box_per_tile_that_cuts_the_reduction(self):
        # A reference box that cuts the reduction gives the family one order of that shape beside the supplied boxes its free
        # sides reference, with no span variant. It belongs to both strategies when no point repeats and otherwise to recompute:
        # i by 2 makes x again in each i-block, i by 8 makes every x once.
        p = mttkrp(8, 8, 8, 8)
        tile = BoxOrder("u", {"i": 2, "l": 2}, supply="x", reduction_sides={"k": 2})

        def cuts(orders):
            """Name the box orders that cut the reduction."""
            return [order.label for order in orders if isinstance(order, BoxOrder) and order.reduction_sides]

        both = candidate_orders(p, "recompute", (tile,))
        self.assertEqual(cuts(both), ["u in boxes of i by 2, l by 2, x made in the block, k in blocks of 2"])
        self.assertEqual(cuts(candidate_orders(p, "reuse", (tile,))), [])
        self.assertEqual(len([order for order in both if isinstance(order, BoxOrder) and order.supply and not order.reduction_sides]), 16 * 4)
        whole = BoxOrder("u", {"i": 8, "l": 2}, supply="x", reduction_sides={"k": 2})
        for strategy in ("reuse", "recompute"):
            self.assertEqual(cuts(candidate_orders(p, strategy, (whole,))), ["u in boxes of i by 8, l by 2, x made in the block, k in blocks of 2"])

    def test_reuse_requires_every_read_of_a_word_in_the_same_box_and_reduction_block(self):
        # A square reads a word through two different axes. Even if both
        # slots index i and j, swapping them can put the word in another box.
        for axes, left, right in (("ij", "ik", "kj"), ("ijk", "ijk", "jik")):
            p = Program(dict(i=2, j=2, k=2), (
                Statement(Access("a", axes), Access("b", axes), Access("x", axes), ""),
                Statement(Access("x", left), Access("x", right), Access("y", "ij"), "k")), ("y",))
            supplied = [o for o in candidate_orders(p, "reuse") if isinstance(o, BoxOrder) and o.supply]
            with self.subTest(reads=(left, right)):
                self.assertEqual([o.sides for o in supplied], [{"i": 2, "j": 2}])
                self.assertEqual(replay(p, None, p.total_words, supplied[0].trace(p), False).updates, p.work)

        # Cutting k even at its full extent starts another block at each j.
        # x[k,l] repeats across j; x[j,l] repeats only on a proper k cut.
        for axes, side, once in (("kl", 3, False), ("jl", 2, False), ("jl", 3, True)):
            p = Program(dict(j=2, k=3, l=2), (
                Statement(Access("a", axes), Access("b", axes), Access("x", axes), ""),
                Statement(Access("t", "jk"), Access("x", axes), Access("u", "l"), "jk")), ("u",))
            tile = BoxOrder("u", {"l": 1}, supply="x", reduction_sides={"k": side})
            with self.subTest(read=axes, side=side):
                run = replay(p, None, p.total_words, tile.trace(p), True)
                self.assertEqual(run.updates == p.work, once)
                for strategy, rule in (("reuse", True), ("recompute", {}), ("recompute", True)):
                    orders = candidate_orders(p, strategy, (tile,), recomputation=rule)
                    self.assertEqual(any(isinstance(o, BoxOrder) and o.reduction_sides for o in orders),
                                     once or (strategy == "recompute" and rule is True))


class BoxUpdatesTest(unittest.TestCase):
    def test_box_overrunning_an_edge_is_clipped_and_stays_a_legal_order(self):
        p = mttkrp(3, 2, 2, 2)  # u[i,l]: three rows, two columns and four (j,k) steps each; all ones give 4 everywhere.
        ones = [[1] * 2 for _ in range(2)]
        data = {"t": [[[1] * 2 for _ in range(2)] for _ in range(3)], "v": ones, "w": ones}
        corner = list(box_updates(p, "u", {"i": range(2, 5), "l": range(1, 4)}))  # Past both edges: only u[2,1].
        self.assertEqual([(q.indices[0], q.indices[3]) for q in corner], [(2, 1)] * 4)
        self.assertEqual([p.reduction_step(q) for q in corner], [0, 1, 2, 3])
        rest = [q for q in p.points("u") if (q.indices[0], q.indices[3]) != (2, 1)]
        for rule in (True, False):
            with self.subTest(rule=rule):
                trace = emit_moves_for_grouped_updates(p, [p.points("x"), rest, corner])  # Fresh for each replay.
                self.assertEqual(replay(p, data, 64, trace, rule).outputs, {"u": [[4, 4]] * 3})
        self.assertEqual([(q.indices[0], q.indices[3]) for q in box_updates(p, "u", {"i": (0, 1), "l": (0, 1)}, within_step="li")],
                         [(0, 0), (1, 0), (0, 1), (1, 1)] * 4)  # Columns nest outside rows within a step.

    def test_box_refuses_what_the_declaration_does_not_have(self):
        p = mttkrp(2, 2, 2, 2)
        for name, box, within, message in [
            ("v", {"i": (0,), "l": (0,)}, None, "unknown statement 'v'"),
            ("u", {"i": (0,)}, None, "expected a box over the free axes 'il' of u"),
            ("u", {"i": (0,), "l": (0,)}, "i", "expected a permutation of the free axes 'il' of u"),
            ("u", {"i": (0.0,), "l": (0,)}, None, "expected integer indices for axis 'i'"),
        ]:
            with self.subTest(statement=name, box=box, within_step=within), self.assertRaisesRegex(ValueError, message):
                list(box_updates(p, name, box, within_step=within))


    def test_a_sequence_boxes_each_member_in_turn(self):
        # Dense RI-TJ: V in single-p boxes, then J in single-point boxes. Each box is one group, so V is stored once at the end
        # of its boxes and read back by J's. The order needs three words where either statement as one group needs 64, repeats
        # nothing, and so belongs to both strategies.
        program = ritj(8, 8)
        order = BoxSequence((BoxOrder("V", {"p": 1}), BoxOrder("J", {"i": 1, "j": 1})))
        self.assertEqual(order.label, "V in boxes of p by 1, then J in boxes of i by 1, j by 1")
        ones = [[1] * 8 for _ in range(8)]
        run = replay(program, {"E": [ones for _ in range(8)], "D": ones}, 3, order.trace(program))
        self.assertEqual((run.outputs, run.traffic, run.peak, run.updates),
                         ({"J": [[8 * 64] * 8 for _ in range(8)]}, 2120, 3, 1024))  # V[p] sums 64 ones; J sums eight of them.
        self.assertEqual(stores_of("V", order.trace(program)), 8)  # Each V word once, not once per box that reads it.
        # A member is a plain box: one that makes a supply again, runs lines or holds a span recomposes the statements around
        # its boxes, and a sequence boxes at least two distinct statements.
        with self.assertRaisesRegex(ValueError, "at least two statements"):
            BoxSequence((BoxOrder("V", {"p": 1}),))
        with self.assertRaisesRegex(ValueError, "each statement once"):
            BoxSequence((BoxOrder("V", {"p": 1}), BoxOrder("V", {"p": 2})))
        for member, other in ((BoxOrder("J", {"i": 1, "j": 1}, supply="V"), BoxOrder("V", {"p": 1})),
                              (BoxOrder("J", {"i": 1, "j": 1}, lines={"V": "p"}), BoxOrder("V", {"p": 1})),
                              (BoxOrder("V", {"p": 1}, hold={"E": "ij"}), BoxOrder("J", {"i": 1, "j": 1}))):
            with self.subTest(member=member.label), self.assertRaisesRegex(ValueError, "plain boxes"):
                BoxSequence((member, other))

    def test_a_box_cut_on_a_reduction_axis_runs_consecutive_blocks(self):
        # u in boxes of i by 2, l by 2 making x in the block, with k cut by 2 at 8^4: each box runs its steps in 32 blocks of two
        # k in each j, each block a group, so a partial u is stored at a block's end and loaded by the next. Sixteen boxes read
        # 10 words a block and 4 partials a block but the first, and store 4: 16 * (32 * 14 + 4) = 9152 transfers for 6144
        # updates, x made again in each of the four i-blocks, in 8 words where the uncut box needs 25 and moves 2,624: the cut
        # trades traffic for peak. The steps of a word stay in order, so the cut is legal.
        p = mttkrp(8, 8, 8, 8)
        order = BoxOrder("u", {"i": 2, "l": 2}, supply="x", reduction_sides={"k": 2})
        self.assertEqual(order.label, "u in boxes of i by 2, l by 2, x made in the block, k in blocks of 2")
        run = replay(p, None, p.total_words, order.trace(p))
        self.assertEqual((run.traffic, run.updates, run.peak), (9152, 6144, 8))
        stored = BoxOrder("u", {"i": 2, "l": 2}, supply="x")
        whole = replay(p, None, p.total_words, stored.trace(p))
        self.assertEqual((whole.traffic, whole.peak), (2624, 25))
        # At unequal extents the last block of k is clipped: k by 2 over five values gives blocks of two, two and one in each j,
        # the first box's u updates reading (j, k) as below, and the result is the statement order's.
        q = mttkrp(2, 2, 5, 2)
        cut = BoxOrder("u", {"i": 1, "l": 1}, supply="x", reduction_sides={"k": 2})
        data = {"t": [[[n, 2 * n, 3 * n, -n, n + 1] for n in range(2)] for _ in range(2)],
                "v": [[1, -2], [3, 1]], "w": [[2, 1], [-1, 4], [0, 3], [5, -2], [1, 1]]}
        self.assertEqual(replay(q, data, q.total_words, cut.trace(q)).outputs,
                         replay(q, data, q.total_words, trace_in_statement_order(q)).outputs)
        self.assertEqual([point.indices[1:3] for point in points(cut.trace(q)) if point.statement == "u"][:10],
                         [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)])
        # A block is a run of consecutive steps of the declared order, so one axis is cut at a time: with j and k both cut in
        # blocks of two, or k cut as the outer loop, a word's steps would come 0, 2, 1, 3. A free axis is no reduction axis.
        with self.assertRaisesRegex(ValueError, "one reduction axis"):
            BoxOrder("u", {"i": 2, "l": 2}, reduction_sides={"j": 2, "k": 2})
        with self.assertRaisesRegex(ValueError, "positive integers"):
            BoxOrder("u", {"i": 2, "l": 2}, reduction_sides={"k": 0})
        with self.assertRaisesRegex(ValueError, "reduction axis"):
            list(BoxOrder("u", {"i": 2, "l": 2}, reduction_sides={"i": 2}).trace(p))


class RuledBoxOrderTest(unittest.TestCase):
    def test_a_box_order_on_a_ruled_statement_visits_exactly_the_domains_points_once_each(self):
        # A box order streams reduction steps across the box, and over a ruled domain each address's chain has its own
        # length: C[i,j] takes i+1 steps, so the second and third steps reach only the addresses whose row allows them.
        # The order visits each point of the domain exactly once, is legal wherever the box lies, and replays to the
        # plain-loop product; the whole domain in one box visits the statement's points.
        trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        p = Program({"i": 5, "j": 3, "k": 5}, [trmm], ("C",))
        A = [[1 + 3 * i + k for k in range(5)] for i in range(5)]
        B = [[2 * k - j for j in range(3)] for k in range(5)]
        expected = [[sum(A[i][k] * B[k][j] for k in range(i + 1)) for j in range(3)] for i in range(5)]
        for order in (BoxOrder("C", {"i": 2, "j": 2}), BoxOrder("C", {"i": 1, "j": 1}), BoxOrder("C", {"i": 4, "j": 3})):
            with self.subTest(order=order.label):
                visited = [op for op in order.trace(p) if isinstance(op, Point)]
                self.assertEqual(Counter(visited), Counter(p.points("C")))
                self.assertEqual(len(visited), len(set(visited)))
                run = replay(p, {"A": A, "B": B}, p.total_words, order.trace(p))
                self.assertEqual((run.outputs, run.updates), ({"C": expected}, p.work))
        self.assertEqual(Counter(box_updates(p, "C", {"i": range(5), "j": range(3)})), Counter(p.points("C")))
        # The family offers the boxes and the statement orders on a ruled declaration, and its selection replays.
        report = analyze_io(p, capacity=6)
        chosen = report.candidate()
        self.assertIsInstance(chosen, Candidate)
        self.assertEqual(replay(p, {"A": A, "B": B}, 6, report.candidate_trace(), report.recomputation).outputs, {"C": expected})
        # A block is a run of consecutive steps counted alike at every address of a rectangular domain; a ruled domain
        # gives each address its own count, so a cut is refused there and the whole chains are streamed instead.
        with self.assertRaisesRegex(ValueError, "a box cuts a reduction axis into runs of consecutive steps counted alike at every address, which the ruled domain of C"):
            list(BoxOrder("C", {"i": 2, "j": 2}, reduction_sides={"k": 2}).trace(p))


class SplitAndSpanTest(unittest.TestCase):
    data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}

    def test_emitter_fixes_split_permissions_at_the_call(self):
        p = fusion(1, 1, 1)
        h, y = p.point("h", i=0, j=0, k=0), p.point("y", i=0, j=0)

        def groups(rule):
            """Change permission while supplying a group that starts h over."""
            yield [h]
            rule["h"] = True
            yield [h, y]

        for enable_before_iteration in (False, True):
            with self.subTest(enable_before_iteration=enable_before_iteration):
                rule = {"h": False}
                trace = emit_moves_for_grouped_updates(p, groups(rule), recomputation=rule)
                self.assertFalse(rule["h"])  # Group enumeration is still lazy.
                rule["h"] = enable_before_iteration
                self.assertEqual(stores_of("h", trace), 1)

    def test_split_stores_only_what_a_later_group_reads(self):
        p = mttkrp(2, 2, 2, 2)
        produced = list(p.points("x"))

        def boxes():
            """Yield each output's box of the order that makes x again inside it."""
            for i in range(2):
                for l in range(2):
                    yield [q for j in range(2) for k in range(2)
                           for q in (p.point("x", j=j, k=k, l=l), p.point("u", i=i, j=j, k=k, l=l))]

        read = list(trace_in_statement_order(p, release=True))  # The next group loads x.
        again = list(emit_moves_for_grouped_updates(p, [produced, *boxes()]))  # The next group defines x again.
        self.assertEqual((stores_of("x", read), stores_of("x", again)), (8, 0))
        self.assertFalse(any(isinstance(op, Move) and op.word.array == "x" and op.action != "drop" for op in again))
        self.assertEqual((replay(p, self.data, 12, read).writes, replay(p, self.data, 12, again).writes), (12, 4))
        strict = list(emit_moves_for_grouped_updates(p, [produced, *boxes()], recomputation=False))
        self.assertEqual(stores_of("x", strict), 16)  # Protected: the split, and each box whose x a later box defines again.
        with self.assertRaisesRegex(ValueError, "repeated"):
            replay(p, self.data, 12, strict, False)

    def test_a_stored_box_runs_its_producer_in_lines(self):
        # The statement that makes the boxed statement's intermediate runs before the boxes, in lines: its whole extent along
        # one free axis, one order per axis. It is how the retained hand schedule stores x, one group per (k, l) making
        # x[j, k, l] for all j in three words, where the whole statement as one group holds every w word at once.
        p = mttkrp(4, 3, 2, 2)
        lines = BoxOrder("u", {"i": 2, "l": 1}, lines={"x": "j"})
        self.assertEqual(lines.label, "u in boxes of i by 2, l by 1, x made in lines of j")
        self.assertEqual(list(lines.trace(p)), list(store_x_then_tile_u(p, 2, 1)))
        whole = replay(p, None, p.total_words, BoxOrder("u", {"i": 2, "l": 1}).trace(p))
        # No update repeats and the peak falls, from seven words to four: the whole statement holds v, w and x words across
        # all of x where a line holds one update's. An input that several lines read is loaded once per line: each v[j, l]
        # by one line per k, each w[k, l] by one line per j, so lines of j add 6 transfers, of k 8 and of l 14.
        self.assertEqual((whole.traffic, whole.updates, whole.peak), (102, p.work, 7))
        for axis, again in zip("jkl", (6, 8, 14), strict=True):
            run = replay(p, None, p.total_words, BoxOrder("u", {"i": 2, "l": 1}, lines={"x": axis}).trace(p))
            self.assertEqual((run.updates, run.traffic, run.peak), (p.work, whole.traffic + again, 4))
        with self.assertRaisesRegex(ValueError, "lines"):
            BoxOrder("u", {"i": 2, "l": 1}, supply="x", lines={"x": "j"}).trace(p)  # Made again in the box, not before it.
        with self.assertRaisesRegex(ValueError, "lines"):
            BoxOrder("u", {"i": 2, "l": 1}, lines={"x": "i"}).trace(p)  # x has no axis i.
        with self.assertRaisesRegex(ValueError, "lines"):
            BoxOrder("u", {"i": 2, "l": 1}, lines={"t": "j"}).trace(p)  # Not a statement.
        # The family offers each stored box whole and in a line per free axis of its producer, under either strategy.
        q = mttkrp(8, 3, 3, 3)
        stored = [order for order in candidate_orders(q, "reuse") if isinstance(order, BoxOrder) and order.supply is None]
        self.assertEqual(len(stored), 12 * 4)
        self.assertEqual([len(candidate_orders(q, strategy)) for strategy in ("reuse", "recompute")], [50, 98])
        self.assertEqual(candidate_orders(fusion(8, 8, 8), "reuse"), candidate_orders(fusion(8, 8, 8), "recompute"))
        self.assertEqual(sum(bool(order.lines) for order in candidate_orders(fusion(8, 8, 8), "reuse") if isinstance(order, BoxOrder)), 4 * 2)  # h[i, j] has two free axes.
        # A supply with one free axis has no line: a line along it would be the whole statement.
        one = Program({"i": 2, "k": 3, "j": 2}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
                                               Statement(Access("h", "i"), Access("W", "ij"), Access("z", "j"), "i")], ("z",))
        self.assertFalse(any(order.lines for strategy in ("reuse", "recompute")
                             for order in candidate_orders(one, strategy) if isinstance(order, BoxOrder)))


    def test_no_span_is_offered_where_a_statement_writing_the_tensor_lacks_its_axes(self):
        # The emitter holds every group of an order to a span, the statement that writes the spanned tensor included when it runs
        # as one group before the boxes. C[i] is read by E at every step of E's reduction j, but C's own statement has no axis
        # j: no span on C is offered, and every order of the family traces.
        joined = Program({"i": 2, "k": 2, "j": 2}, [Statement(Access("A", "ik"), Access("B", "ki"), Access("C", "i"), "k"),
                                                   Statement(Access("C", "i"), Access("D", "ij"), Access("E", "i"), "j")], ("C", "E"))
        self.assertEqual(box_spans(joined, "E"), ({},))
        self.assertEqual([order.label for order in candidate_orders(joined, "reuse") if isinstance(order, BoxOrder) and order.statement == "E"],
                         ["E in boxes of i by 1", "E in boxes of i by 2"])
        for strategy in ("reuse", "recompute"):
            for order in candidate_orders(joined, strategy):
                list(order.trace(joined))  # Every offered order traces.

    def test_span_rejects_what_the_declaration_does_not_have(self):
        p = mttkrp(2, 2, 2, 2)
        for hold, message in [("zzz", "j"), ("w", "z"), ("w", 7)]:
            with self.subTest(hold=hold), self.assertRaisesRegex(ValueError, "span of declared axes"):
                list(emit_moves_for_grouped_updates(p, [p.points("x")], hold={hold: message}))
        with self.assertRaisesRegex(ValueError, "span 'i' of w names an axis that statement 'x' does not have"):
            list(emit_moves_for_grouped_updates(p, [p.points("x")], hold={"w": "i"}))
        q = fusion(2, 2, 2)
        with self.assertRaisesRegex(ValueError, "span 'k' of h names an axis that statement 'y' does not have"):
            list(emit_moves_for_grouped_updates(q, [q.points("h"), q.points("y")], hold={"h": "k"}))
