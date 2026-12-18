"""Check residence, ordered value flow, final stores and value versions through replay."""

from dataclasses import replace
import unittest

from deinsum import (
    Access, Move, Point, Program, Replay, Statement, Word, emit_moves_for_grouped_updates, fusion, gemm, replay,
)


def move(action, array, *indices):
    """Address a load, store or release of one word."""
    return Move(action, Word(array, indices))


class DotProductTest(unittest.TestCase):
    a0, a1 = Word("A", (0, 0)), Word("A", (0, 1))
    b0, b1 = Word("B", (0, 0)), Word("B", (1, 0))
    c = Word("C", (0, 0))
    trace = (
        Move("load", a0), Move("load", b0), Point("C", (0, 0, 0)),
        Move("drop", a0), Move("drop", b0),
        Move("load", a1), Move("load", b1), Point("C", (0, 0, 1)), Move("store", c),
    )

    def run_trace(self, trace, capacity=3):
        """Run the same signed input against a supplied sequence of moves."""
        return replay(gemm(1, 1, 2), {"A": [[2, -3]], "B": [[4], [5]]}, capacity, trace)

    def test_first_update_creates_a_free_zero_and_final_store_is_charged(self):
        self.assertEqual(self.run_trace(self.trace), Replay({"C": [[-7]]}, 4, 1, 3, 2))

    def test_counts_agree_with_and_without_values(self):
        for inputs in ({"A": [[2, -3]], "B": [[4], [5]]}, None):
            with self.subTest(inputs=inputs):
                run = replay(gemm(1, 1, 2), inputs, 3, self.trace)
                self.assertEqual((run.reads, run.writes, run.peak, run.updates), (4, 1, 3, 2))
        self.assertIsNone(replay(gemm(1, 1, 2), None, 3, self.trace).outputs)

    def test_an_item_that_is_neither_a_point_nor_a_move_is_refused_in_both_modes(self):
        for inputs in ({"A": [[2, -3]], "B": [[4], [5]]}, None):
            for item in ("load", ("load", self.a0), 3):
                with self.subTest(inputs=inputs, item=item), self.assertRaisesRegex(ValueError, "Point or Move"):
                    replay(gemm(1, 1, 2), inputs, 3, (item, *self.trace))

    def test_an_unstored_output_is_refused_without_values_as_with_them(self):
        for trace, message in [
            (self.trace[:-1], "unstored output"),  # The final store of C is missing.
            ((*self.trace[:3], Move("store", self.c), *self.trace[3:-1]), "unstored output"),  # Stored at version one of two.
            (self.trace[:5], "unfinished program"),  # The chain itself is incomplete.
        ]:
            for inputs in ({"A": [[2, -3]], "B": [[4], [5]]}, None):
                with self.subTest(inputs=inputs, message=message), self.assertRaisesRegex(ValueError, message):
                    replay(gemm(1, 1, 2), inputs, 3, trace)

    def test_the_words_resident_at_the_peak_and_the_operation_reaching_it_are_named(self):
        run = self.run_trace(self.trace)
        self.assertEqual((run.resident_at_peak, run.peak_at), ((self.a0, self.b0, self.c), Point("C", (0, 0, 0))))
        self.assertEqual(Replay({"C": [[-7]]}, 4, 1, 3, 2), run)  # The peak words explain the result; they do not define it.

    def test_boolean_and_float_indices_do_not_alias_integer_addresses(self):
        for indices in [(False, 0), (0, 0.0)]:
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "out-of-range word"):
                self.run_trace((Move("load", Word("A", indices)), *self.trace[1:]))

    def test_two_slots_cannot_hold_both_operands_and_the_accumulator(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.run_trace(self.trace, 2)

    def test_update_rejects_an_evicted_operand(self):
        with self.assertRaisesRegex(ValueError, "nonresident operand"):
            self.run_trace((*self.trace[:2], Move("drop", self.a0), *self.trace[2:]))

    def test_second_reduction_step_cannot_run_first(self):
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            self.run_trace((*self.trace[:2], Point("C", (0, 0, 1))))

    def test_reloaded_partial_sum_needs_a_new_store_after_the_last_update(self):
        spill = (Move("store", self.c), Move("drop", self.c), Move("load", self.c))
        trace = (*self.trace[:5], *spill, *self.trace[5:])
        self.assertEqual(self.run_trace(trace), Replay({"C": [[-7]]}, 5, 2, 3, 2))
        with self.assertRaisesRegex(ValueError, "unstored output"):
            self.run_trace(trace[:-1])  # The stored partial sum is stale.

    def test_final_store_is_checked_by_version_even_when_the_partial_equals_the_result(self):
        data = {"A": [[1, 0]], "B": [[3], [4]]}  # C = 1*3 + 0*4 = 3 equals the stored partial 1*3.
        trace = (Move("load", self.a0), Move("load", self.b0), Point("C", (0, 0, 0)), Move("store", self.c),
                 Move("drop", self.a0), Move("drop", self.b0),
                 Move("load", self.a1), Move("load", self.b1), Point("C", (0, 0, 1)))
        for rule in (True, False):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "unstored output"):
                replay(gemm(1, 1, 2), data, 3, trace, recomputation=rule)
        self.assertEqual(replay(gemm(1, 1, 2), data, 3, (*trace, Move("store", self.c))),
                         Replay({"C": [[3]]}, 4, 2, 3, 2))


# fusion(1, 1, 2): h = 1*2 + 3*(-1) = -1 and y = h*3 = -3.  H0; store h; H1; drop h; load h;
# H1 lets the saved prefix feed a repeated suffix.
SAVED_PREFIX = (
    move("load", "T", 0, 0, 0), move("load", "v", 0), Point("h", (0, 0, 0)), move("store", "h", 0, 0),
    move("drop", "T", 0, 0, 0), move("drop", "v", 0),
    move("load", "T", 0, 0, 1), move("load", "v", 1), Point("h", (0, 0, 1)),
    move("drop", "T", 0, 0, 1), move("drop", "v", 1),
    move("drop", "h", 0, 0), move("load", "h", 0, 0),
    move("load", "T", 0, 0, 1), move("load", "v", 1), Point("h", (0, 0, 1)),
    move("drop", "T", 0, 0, 1), move("drop", "v", 1),
    move("load", "w", 0), Point("y", (0, 0)), move("store", "y", 0),
)
FIRST_PASS, CONSUME = SAVED_PREFIX[:11], SAVED_PREFIX[18:]


class SavedPrefixTest(unittest.TestCase):
    program = fusion(1, 1, 2)
    data = {"T": [[[1, 3]]], "v": [2, -1], "w": [3]}

    def test_saved_prefix_feeds_the_repeated_suffix_only_under_permission(self):
        for rule in (True, {"h": True}):
            with self.subTest(rule=rule):
                self.assertEqual(replay(self.program, self.data, 3, SAVED_PREFIX, recomputation=rule),
                                 Replay({"y": [-3]}, 8, 2, 3, 4))
        for rule in (False, {}, {"h": False}):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "cannot drop unsaved live word"):
                replay(self.program, self.data, 3, SAVED_PREFIX, recomputation=rule)
        both_outputs = Program(self.program.extents, self.program.statements.values(), outputs=("h", "y"))
        with self.assertRaisesRegex(ValueError, "cannot drop unsaved live word"):
            replay(both_outputs, self.data, 3, SAVED_PREFIX)

    def test_rule_is_validated_before_the_trace_is_consumed(self):
        class UnreadableTrace:
            """Refuse iteration, so a replay that reaches the trace fails the test."""
            def __iter__(self):
                raise AssertionError("the trace was consumed before the rule was validated")
        with self.assertRaisesRegex(ValueError, "recomputation rule"):
            replay(self.program, self.data, 3, UnreadableTrace(), recomputation={"h": 1})

    def test_caller_mapping_is_read_before_the_trace_is_consumed(self):
        rule = {"h": True}

        def edited_trace():
            """Change the caller's mapping after handing over the first operation."""
            yield SAVED_PREFIX[0]
            rule["h"] = False
            yield from SAVED_PREFIX[1:]

        self.assertEqual(replay(self.program, self.data, 3, edited_trace(), recomputation=rule),
                         Replay({"y": [-3]}, 8, 2, 3, 4))

    def test_repeated_pass_needs_a_complete_value_resident(self):
        # H0; store h; H1; store h; H0 leaves version one resident although version two is saved.
        restart = (move("store", "h", 0, 0), move("load", "T", 0, 0, 0), move("load", "v", 0), Point("h", (0, 0, 0)),
                   move("drop", "T", 0, 0, 0), move("drop", "v", 0))
        with self.assertRaisesRegex(ValueError, "out-of-order read of unfinished"):
            replay(self.program, self.data, 3, (*FIRST_PASS, *restart, *CONSUME))
        reloaded = (*restart, move("drop", "h", 0, 0), move("load", "h", 0, 0))
        self.assertEqual(replay(self.program, self.data, 3, (*FIRST_PASS, *reloaded, *CONSUME)),
                         Replay({"y": [-3]}, 8, 3, 3, 4))


class RecomputationRuleTest(unittest.TestCase):
    def test_only_validated_entries_can_grant_permission(self):
        class ChangingRule(dict):
            """Insert the final output after taking the snapshot returned by items."""

            def items(self):
                initial = tuple(super().items())
                self["C"] = True
                return initial

        p = gemm(1, 1, 1)
        point, = p.points("C")
        a, b, c = p.words(point)
        trace = (Move("load", a), Move("load", b), point, point, Move("store", c))
        with self.assertRaisesRegex(ValueError, "repeated update"):
            replay(p, {"A": [[2]], "B": [[3]]}, 3, trace, recomputation=ChangingRule())

    def test_invalid_rules_are_rejected(self):
        data = {"T": [[[1, 3]]], "v": [2, -1], "w": [3]}
        for rule in ({"y": False}, {"T": True}, {"zzz": False}, {"h": 1}, {"h": 0}, None, ["h"]):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "recomputation rule"):
                replay(fusion(1, 1, 2), data, 3, (), recomputation=rule)

    def test_program_without_intermediates_decides_the_same_under_equal_rules(self):
        program, data = gemm(1, 1, 2), {"A": [[2, -3]], "B": [[4], [5]]}
        runs = [replay(program, data, 3, DotProductTest.trace, recomputation=rule) for rule in ({}, True, False)]
        self.assertEqual(runs, [Replay({"C": [[-7]]}, 4, 1, 3, 2)] * 3)
        with self.assertRaisesRegex(ValueError, "recomputation rule"):
            replay(program, data, 3, DotProductTest.trace, recomputation={"C": False})


# At a=2: x=4, u=8, t=16 and y=64.  The first pass over x is discarded after u=x*a and
# a second pass feeds y=x*t; the compute-once order keeps x resident until y.
POWERS = Program({}, (
    Statement(Access("a", ""), Access("a", ""), Access("x", ""), ""),
    Statement(Access("x", ""), Access("a", ""), Access("u", ""), ""),
    Statement(Access("u", ""), Access("a", ""), Access("t", ""), ""),
    Statement(Access("x", ""), Access("t", ""), Access("y", ""), ""),
), outputs=("y",))
REMADE_X = (move("load", "a"), Point("x", ()), Point("u", ()), move("drop", "x"), Point("t", ()),
            move("drop", "u"), Point("x", ()), move("drop", "a"), Point("y", ()), move("store", "y"))
COMPUTE_ONCE = (move("load", "a"), Point("x", ()), Point("u", ()), Point("t", ()), move("drop", "u"),
                move("drop", "a"), Point("y", ()), move("store", "y"))

# x=a*b, y=x*c and dead=d*e, of which nothing reads dead.  With a=2, b=-3, c=5: y = -30.
DEAD_WORK = Program({}, (
    Statement(Access("a", ""), Access("b", ""), Access("x", ""), ""),
    Statement(Access("x", ""), Access("c", ""), Access("y", ""), ""),
    Statement(Access("d", ""), Access("e", ""), Access("dead", ""), ""),
), outputs=("y",))
DEAD_DATA = {"a": 2, "b": -3, "c": 5, "d": 7, "e": 11}


class ValueVersionTest(unittest.TestCase):
    def test_recomputing_x_fits_three_words_where_the_compute_once_order_needs_four(self):
        self.assertEqual(replay(POWERS, {"a": 2}, 3, REMADE_X, recomputation={"x": True}),
                         Replay({"y": 64}, 1, 1, 3, 5))
        for rule in (False, {}, {"u": True}):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "cannot drop unsaved live word"):
                replay(POWERS, {"a": 2}, 3, REMADE_X, recomputation=rule)
        self.assertEqual(replay(POWERS, {"a": 2}, 4, COMPUTE_ONCE, recomputation=False), Replay({"y": 64}, 1, 1, 4, 4))
        with self.assertRaisesRegex(ValueError, "capacity"):
            replay(POWERS, {"a": 2}, 3, COMPUTE_ONCE, recomputation=False)

    def test_repeated_work_does_not_replace_omitted_work(self):
        # Nothing is released: a, b, x, c and y fill five words; d, e and the accumulator of dead make eight.
        repeated = (move("load", "a"), move("load", "b"), Point("x", ()), Point("x", ()), move("load", "c"),
                    Point("y", ()), move("store", "y"))
        self.assertEqual(DEAD_WORK.work, 3)
        with self.assertRaisesRegex(ValueError, "unfinished program: Word\\(array='dead'"):
            replay(DEAD_WORK, DEAD_DATA, 5, repeated)  # Three executed, three prescribed, y correct.
        complete = (*repeated, move("load", "d"), move("load", "e"), Point("dead", ()))
        self.assertEqual(replay(DEAD_WORK, DEAD_DATA, 8, complete), Replay({"y": -30}, 5, 1, 8, 4))

    def test_discarded_value_is_not_recovered_by_the_checker(self):
        discarded = (move("load", "a"), move("load", "b"), Point("x", ()), move("drop", "x"), move("load", "c"),
                     Point("y", ()))
        with self.assertRaisesRegex(ValueError, "nonresident operand"):
            replay(DEAD_WORK, DEAD_DATA, 3, discarded)

    def test_repeated_consumer_does_not_discharge_another_consumer(self):
        # q=2*(-3)=-6, r=3*3=9, y=-54 and z=(-6)*5=-30; q is protected, y and r may repeat.
        program = Program({}, (
            Statement(Access("a", ""), Access("b", ""), Access("q", ""), ""),
            Statement(Access("e", ""), Access("e", ""), Access("r", ""), ""),
            Statement(Access("q", ""), Access("r", ""), Access("y", ""), ""),
            Statement(Access("q", ""), Access("d", ""), Access("z", ""), ""),
        ), outputs=("z",))
        data, rule = {"a": 2, "b": -3, "e": 3, "d": 5}, {"y": True, "r": True}
        twice = (move("load", "a"), move("load", "b"), Point("q", ()), move("drop", "a"), move("drop", "b"),
                 move("load", "e"), Point("r", ()), Point("y", ()), Point("r", ()), Point("y", ()))
        with self.assertRaisesRegex(ValueError, "cannot drop unsaved live word: Word\\(array='q'"):
            replay(program, data, 4, (*twice, move("drop", "r"), move("drop", "q")), recomputation=rule)
        other = (move("load", "d"), Point("z", ()), move("store", "z"))
        self.assertEqual(replay(program, data, 6, (*twice, *other, move("drop", "r"), move("drop", "q")),
                                recomputation=rule),
                         Replay({"z": -30}, 4, 1, 6, 6))


class IntermediateReplayTests(unittest.TestCase):
    def test_partial_intermediate_can_be_spilled_but_not_consumed_or_discarded_under_the_strict_rule(self):
        p = fusion(1, 1, 2)
        data = {"T": [[[1, 3]]], "v": [2, -1], "w": [3]}
        order = [*p.points("h"), *p.points("y")]
        trace = list(emit_moves_for_grouped_updates(p, [order]))
        first = trace[:trace.index(order[0]) + 1]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, data, 5, [*first, Move("load", Word("w", (0,))), order[-1]], recomputation=False)
        for point in order[:-1]:
            before_consumer = trace[:trace.index(point) + 1]
            with self.assertRaisesRegex(ValueError, "unsaved live"):
                replay(p, data, 5, [*before_consumer, Move("drop", Word("h", (0, 0)))], recomputation=False)
        split = emit_moves_for_grouped_updates(p, [[order[0]], order[1:]])
        self.assertEqual(replay(p, data, 5, split).outputs, {"y": [-3]})

    def test_produced_tensor_can_be_required_as_output_and_feed_two_statements(self):
        basic = fusion(1, 1, 1)
        h, y = basic.statements.values()
        z = replace(y, output=Access("z", "i"))
        p = Program(basic.extents, [h, y, z], outputs=("h", "y", "z"))
        data = {"T": [[[1]]], "v": [2], "w": [3]}
        order = [point for name in p.statements for point in p.points(name)]
        trace = list(emit_moves_for_grouped_updates(p, [order]))
        self.assertEqual(replay(p, data, 5, trace).outputs, {"h": [[2]], "y": [6], "z": [6]})
        internal = Program(p.extents, [h, y, z], outputs=("y", "z"))
        stop = trace.index(order[1]) + 1
        with self.assertRaisesRegex(ValueError, "unsaved live"):
            replay(internal, data, 5, [*trace[:stop], Move("drop", Word("h", (0, 0)))], recomputation=False)
