"""Check residence, ordered value flow, final stores and value versions through replay."""

from dataclasses import replace
from fractions import Fraction
from random import Random
import unittest

from deinsum import (
    Access, Move, Point, Program, Replay, Statement, Word, right_looking_cholesky, emit_moves_for_grouped_updates, example_one, fusion, gemm, lu, replay,
    trace_in_statement_order,
)
from papers.notes.random_declarations import random_bound
from tests.declarations import (
    BAND, INSIDE_OUT_TRIANGLE, SHORT_INNER, TRMM, TRIANGULAR_SUM, UNEVEN_SPLIT, entries, factorization_reference, rank_one_in_place,
    read_then_update_in_place, stencil_reference,
    triangular_product,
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

    def test_a_reloaded_partial_sum_feeds_the_next_step(self):
        # Storing C after its first step, dropping it and loading it back: the next step finds version one resident
        # and the chain completes; the spill costs a write and a read, 5 reads and 2 writes for 4 and 1.
        spill = (Move("store", self.c), Move("drop", self.c), Move("load", self.c))
        trace = (*self.trace[:5], *spill, *self.trace[5:])
        self.assertEqual(self.run_trace(trace), Replay({"C": [[-7]]}, 5, 2, 3, 2))

    def test_a_reloaded_partial_sum_needs_a_new_store_after_the_last_update(self):
        # The store on the way out holds version one of two: the final store must come after the last step.
        spill = (Move("store", self.c), Move("drop", self.c), Move("load", self.c))
        trace = (*self.trace[:5], *spill, *self.trace[5:])
        with self.assertRaisesRegex(ValueError, "unstored output"):
            self.run_trace(trace[:-1])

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
        with self.assertRaisesRegex(ValueError, r"unfinished program: Word\(array='dead'"):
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
        with self.assertRaisesRegex(ValueError, r"cannot drop unsaved live word: Word\(array='q'"):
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

    def test_an_intermediate_read_through_offsets_is_released_when_its_last_read_has_run(self):
        # I[k] = 2·a[k] over k < 3, then O[i] = I[i] + I[i+1] over i < 2 with I of three words: I[1] is read at O(0)
        # and O(1), I[0] and I[2] at one point each. One count per tensor, 2 // 3, named no read, so under the
        # strict rule no read ever discharged an I word and each unsaved drop was refused; per address, I[0] is
        # discharged at O(0) and I[1] only at O(1). Reads a 3, writes O 2, peak 6 at I's (2,), with a and I resident.
        maker = Statement(output=Access("I", "k"), operands=(Access("a", "k"),), reduction="", function=double)
        tap = Statement(output=Access("O", "i"), operands=(Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="", function=add)
        p = Program({"k": 3, "i": 2}, [maker, tap], ("O",), shapes={"I": (3,)})
        second = Point("O", (1,))
        trace = (move("load", "a", 0), move("load", "a", 1), move("load", "a", 2),
                 Point("I", (0,)), Point("I", (1,)), Point("I", (2,)), *(move("drop", "a", k) for k in range(3)),
                 Point("O", (0,)), move("drop", "I", 0), second, *(move("drop", "I", k) for k in (1, 2)),
                 move("store", "O", 0), move("store", "O", 1))
        self.assertEqual(replay(p, {"a": [3, 5, 7]}, 6, trace, recomputation=False), Replay({"O": [16, 24]}, reads=3, writes=2, peak=6, updates=5))
        early = (*trace[:trace.index(second)], move("drop", "I", 1), *trace[trace.index(second):])
        with self.assertRaisesRegex(ValueError, r"cannot drop unsaved live word: Word\(array='I', indices=\(1,\)\)"):
            replay(p, {"a": [3, 5, 7]}, 6, early, recomputation=False)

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


RANK_ONE_DATA = {"A": [[1, 2], [3, 4]], "u": [5, -1], "v": [2, 3]}  # A + u⊗v = [[11, 17], [1, 1]].


def rank_one_reference(A, u, v):
    """Update A by the outer product of u and v with plain nested loops."""
    return [[A[i][j] + u[i] * v[j] for j in range(len(v))] for i in range(len(u))]


class InPlaceUpdateTest(unittest.TestCase):
    def test_the_emitted_statement_order_loads_each_address_at_its_first_step_and_stores_the_result(self):
        # The emitter's statement order holds each u[i] from its first to its last j and each v[j] from its first
        # to its last i, so u and v are read once, and loads each A[i,j] at its update, the first step reading the
        # input value, then stores it with the update. Reads: v 2, u 2 and A 4, 8. Writes: A 4. The peak is 4,
        # first reached at the load of A[0,1]: u[0], v[0], v[1] and the A being updated, A[0,0] having been stored
        # and released, the most that first-to-last residency of u and v over a two by two needs.
        p = rank_one_in_place()
        run = replay(p, RANK_ONE_DATA, 4, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"A": rank_one_reference(*RANK_ONE_DATA.values())}, reads=8, writes=4, peak=4, updates=4))
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         ((Word("A", (0, 1)), Word("u", (0,)), Word("v", (0,)), Word("v", (1,))), move("load", "A", 0, 1)))
        self.assertEqual(replay(p, None, 4, trace_in_statement_order(p)), Replay(None, 8, 4, 4, 4))
        # One statement, so the release between statements changes nothing.
        self.assertEqual(replay(p, RANK_ONE_DATA, 4, trace_in_statement_order(p, release=True)), run)

    def test_an_in_place_first_step_needs_its_accumulator_resident_and_its_word_cannot_repeat_or_be_left_unstored(self):
        p, data = rank_one_in_place(), RANK_ONE_DATA
        emitted = tuple(trace_in_statement_order(p))
        without_load = tuple(op for op in emitted if op != move("load", "A", 0, 0))
        with self.assertRaisesRegex(ValueError, r"nonresident accumulator: Point\(statement='A', indices=\(0, 0\)"):
            replay(p, data, 4, without_load)
        first = emitted[:emitted.index(move("store", "A", 0, 0)) + 1]  # Up to the store of A[0,0].
        with self.assertRaisesRegex(ValueError, "repeated update"):
            replay(p, data, 4, (*first, Point("A", (0, 0))))
        unstored = tuple(op for op in emitted if op != move("store", "A", 1, 1))
        with self.assertRaisesRegex(ValueError, r"unsaved live word: Word\(array='A', indices=\(1, 1\)"):
            replay(p, data, 4, unstored)

    def test_no_rule_permits_an_array_updated_in_place_to_be_made_again(self):
        # A is an input and the output: the rule refuses to name it, as it refuses inputs and final outputs, and
        # under every rule the trace costs the same.
        p = rank_one_in_place()
        emitted = tuple(trace_in_statement_order(p))
        for rule in ({"A": True}, {"A": False}):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "recomputation rule names input 'A'"):
                replay(p, RANK_ONE_DATA, 4, emitted, recomputation=rule)
        for rule in (True, False):
            with self.subTest(rule=rule):
                self.assertEqual(replay(p, RANK_ONE_DATA, 4, emitted, recomputation=rule).outputs, {"A": [[11, 17], [1, 1]]})

    def test_an_in_place_array_a_later_statement_reads_is_held_to_that_read_or_stored_for_it(self):
        # An in-place array a later statement reads is an input too, never an intermediate a rule may permit, and the
        # later reader is no reader of its first version, the input value, so no update waits for it. Emitted in one
        # group, each A[i,j] stays resident and dirty from its update to s's read of it and is dropped after that read,
        # A being no output, so s reads the updated values and A is never stored. Reads: u 2, v 2, A 4 and z 2, 10.
        # Writes: s 2. The peak is 6, first reached at the load of A[1,0] in A's statement: A[0,*] 2, u[1], v[0], v[1]
        # and the A being loaded; s's (0, 0) and (0, 1) hold as many.
        p = rank_one_in_place()
        update, = p.statements.values()
        internal = Program(p.extents, [update, Statement(Access("A", "ij"), Access("z", "j"), Access("s", "i"), "j")], ("s",), in_place=("A",))
        # s, declared after A's update, is a reader of the updated values, not of the first version: no reader precedes
        # the update, so it waits for none, and A is no intermediate a rule may permit.
        self.assertEqual((internal.inputs, internal.intermediates, dict(internal.readers_of(Word("A", (0, 0))))), (("u", "v", "A", "z"), (), {"s": 1}))
        self.assertEqual([reader for reader in internal.readers_of(Word("A", (0, 0))) if internal.precedes(reader, "A")], [])
        data = {**RANK_ONE_DATA, "z": [1, 1]}
        a_words = Word("A", (0, 0)), Word("A", (0, 1)), Word("A", (1, 0)), Word("A", (1, 1))
        run = replay(internal, data, 6, trace_in_statement_order(internal))
        self.assertEqual(run, Replay({"s": [28, 2]}, reads=10, writes=2, peak=6, updates=8))  # (11 + 17)·1 and (1 + 1)·1.
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         (a_words[:3] + (Word("u", (1,)), Word("v", (0,)), Word("v", (1,))), move("load", "A", 1, 0)))
        # Released between statements, A's group stores each word for s and s's group loads it back and drops it
        # after its read. Reads: A 4 for the updates, u 2, v 2, then A 4 and z 2 for s, 14. Writes: A 4 and s 2.
        # The peak is 4, first reached at A's load of A[0,1] before its update (0, 1): u[0], v[0], v[1] and the A
        # being updated; s's (0, 1) holds as many with z[0], z[1], s[0] and A[0,1].
        released = replay(internal, data, 4, trace_in_statement_order(internal, release=True))
        self.assertEqual(released, Replay({"s": [28, 2]}, reads=14, writes=6, peak=4, updates=8))
        self.assertEqual((released.resident_at_peak, released.peak_at),
                         (a_words[1:2] + (Word("u", (0,)), Word("v", (0,)), Word("v", (1,))), move("load", "A", 0, 1)))


READ_THEN_UPDATE_DATA = {"A": [[1, 2], [3, 4]], "w": [5, -1], "u": [2, 3], "v": [7, -2]}  # y = [3, 11]; A + u⊗v = [[15, -2], [24, -2]].


# An order interleaving the two statements: each A address is read by y and updated in place before the next
# address, so an update waits for its own address's reader, not for the whole statement y.
INTERLEAVED = (
    move("load", "A", 0, 0), move("load", "w", 0), Point("y", (0, 0)),
    move("load", "u", 0), move("load", "v", 0), Point("A", (0, 0)), move("store", "A", 0, 0), move("drop", "A", 0, 0), move("drop", "v", 0),
    move("load", "A", 0, 1), move("load", "w", 1), Point("y", (0, 1)), move("store", "y", 0), move("drop", "y", 0), move("drop", "A", 0, 1),
    move("load", "v", 1), move("load", "A", 0, 1), Point("A", (0, 1)), move("store", "A", 0, 1), move("drop", "A", 0, 1),
    move("drop", "v", 1), move("drop", "u", 0),
    move("load", "u", 1), move("load", "v", 0), move("load", "A", 1, 0), Point("y", (1, 0)), Point("A", (1, 0)),
    move("store", "A", 1, 0), move("drop", "A", 1, 0), move("drop", "v", 0),
    move("load", "v", 1), move("load", "A", 1, 1), Point("y", (1, 1)), move("store", "y", 1), move("drop", "y", 1),
    Point("A", (1, 1)), move("store", "A", 1, 1), move("drop", "A", 1, 1), move("drop", "v", 1), move("drop", "w", 0), move("drop", "w", 1),
    move("drop", "u", 1),
)
EARLY_UPDATE = (move("load", "u", 0), move("load", "v", 0), move("load", "A", 0, 0), Point("A", (0, 0)))


class ReaderBeforeInPlaceUpdateTest(unittest.TestCase):
    def test_statement_order_reads_a_then_updates_it_in_place_with_both_results_stored(self):
        p = read_then_update_in_place()
        # One group, so every word stays from its first to its last touch: each A[i,j] is loaded at y's read
        # and kept until A's update of it. Reads: A 4, w 2, u 2, v 2, each once, 10, the floor with A counted
        # once as an input. Writes: y 2 and A 4. The peak is 6, first reached at y(1,0): A[0,*], A[1,0],
        # w[0], w[1] and y[1], w[0] being released right after that update.
        run = replay(p, READ_THEN_UPDATE_DATA, 6, trace_in_statement_order(p))
        A, w, u, v = (READ_THEN_UPDATE_DATA[k] for k in "Awuv")
        y = [sum(A[i][j] * w[j] for j in range(2)) for i in range(2)]
        self.assertEqual(run, Replay({"y": y, "A": rank_one_reference(A, u, v)}, reads=10, writes=6, peak=6, updates=8))
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         (tuple(Word("A", (i, j)) for i, j in ((0, 0), (0, 1), (1, 0))) + (Word("w", (0,)), Word("w", (1,)), Word("y", (1,))),
                          Point("y", (1, 0))))
        self.assertEqual(replay(p, None, 6, trace_in_statement_order(p)), Replay(None, 10, 6, 6, 8))
        # Released between statements: y's group drops each A word right after its read without a store, the word
        # being clean and still in slow memory, and A's group loads each word again at its first step. Reads: A 4 for
        # y, w 2, then A 4, u 2 and v 2 for the update, 14, the floor plus A's second read. Writes: y 2 and A 4.
        # The peak is 4, first reached at y's load of w[1], before y(0,1): A[0,1], w[0], w[1] and y[0]; A's
        # group holds as many at its (0, 1) and (1, 0): u[i], v[0], v[1] and the A being updated.
        released = replay(p, READ_THEN_UPDATE_DATA, 4, trace_in_statement_order(p, release=True))
        self.assertEqual(released, Replay({"y": y, "A": rank_one_reference(A, u, v)}, reads=14, writes=6, peak=4, updates=8))
        self.assertEqual((released.resident_at_peak, released.peak_at),
                         ((Word("A", (0, 1)), Word("w", (0,)), Word("w", (1,)), Word("y", (0,))), move("load", "w", 1)))
        self.assertEqual(replay(p, None, 4, trace_in_statement_order(p, release=True)), Replay(None, 14, 6, 4, 8))

    def test_an_interleaved_order_updates_each_address_right_after_its_read(self):
        # A hand-written order interleaving the two statements: each A address is read by y and updated in place
        # before the next address, so an update waits for its own address's reader, not for the whole statement y.
        # Reads, 13: A 5, w 2, u 2 and v 4, v[0] and v[1] each loaded twice. Of A, A[0,0], A[1,0] and A[1,1] each
        # stay from y's read to their update, but A[0,1] is loaded for y(0,1)'s read, dropped right after it and
        # loaded again for its own first step, the in-place read: the fifth load of A. Writes: y 2 and A 4. The
        # peak is 6, at y(1,0), where w[0], w[1], u[1], v[0], A[1,0] and y[1] are resident, and again at y(1,1).
        p = read_then_update_in_place()
        A, w, u, v = (READ_THEN_UPDATE_DATA[k] for k in "Awuv")
        y = [sum(A[i][j] * w[j] for j in range(2)) for i in range(2)]
        self.assertEqual(replay(p, READ_THEN_UPDATE_DATA, 6, INTERLEAVED), Replay({"y": y, "A": rank_one_reference(A, u, v)}, 13, 6, 6, 8))

    def test_an_in_place_update_before_its_addresss_reader_is_refused_at_that_update(self):
        for inputs in (READ_THEN_UPDATE_DATA, None):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(
                    ValueError, r"in-place update Point\(statement='A', indices=\(0, 0\)\) overwrites Word\(array='A', indices=\(0, 0\)\) "
                               r"before y read it"):
                replay(read_then_update_in_place(), inputs, 6, (*EARLY_UPDATE, *INTERLEAVED))
        # The wait is for the address's own reader: y having read A[0,0] does not release A[0,1], whose reader y(0,1) is still to run.
        other_address = (*INTERLEAVED[:3], move("load", "u", 0), move("load", "v", 1), move("load", "A", 0, 1), Point("A", (0, 1)))
        with self.assertRaisesRegex(ValueError, r"in-place update Point\(statement='A', indices=\(0, 1\)\) overwrites "
                                                r"Word\(array='A', indices=\(0, 1\)\) before y read it"):
            replay(read_then_update_in_place(), READ_THEN_UPDATE_DATA, 6, other_address)

    def test_the_wait_counts_the_reads_of_the_address_through_each_offset(self):
        # y[i] = A[i] + A[i+1] over i < 3 reads A of four words, then A[k] += u[k]·v in place: A[1] and A[2] are read
        # at two points of y each, A[0] and A[3] at one. One count per tensor, 3 // 4, named no read, so an update
        # before y's reads passed; per address the update waits for both reads of A[1].
        reader = Statement(output=Access("y", "i"), operands=(Access("A", "i"), Access("A", "i", offsets=(1,))), reduction="", function=add)
        update = Statement(Access("u", "k"), Access("v", ""), Access("A", "k"), "")
        p = Program({"i": 3, "k": 4}, [reader, update], ("y", "A"), in_place=("A",), shapes={"A": (4,)})
        self.assertEqual([dict(p.readers_of(Word("A", (i,)))) for i in range(4)], [{"y": 1}, {"y": 2}, {"y": 2}, {"y": 1}])
        data = {"A": [1, 2, 3, 4], "u": [5, 6, 7, 8], "v": 2}  # y = [3, 5, 7]; A += u·v = [11, 14, 17, 20].
        early = (move("load", "u", 1), move("load", "v"), move("load", "A", 1), Point("A", (1,)))
        for inputs in (data, None):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(
                    ValueError, r"in-place update Point\(statement='A', indices=\(1,\)\) overwrites Word\(array='A', indices=\(1,\)\) before y read it"):
                replay(p, inputs, 4, early)
        # After y(0) alone A[1] still has a read to come, at y(1): the update of A[1] waits for it too.
        after_first = (move("load", "A", 0), move("load", "A", 1), Point("y", (0,)), move("load", "u", 1), move("load", "v"), Point("A", (1,)))
        with self.assertRaisesRegex(ValueError, r"overwrites Word\(array='A', indices=\(1,\)\) before y read it"):
            replay(p, data, 5, after_first)
        # Statement order in one group: each A word stays from y's first read of it to its update, read once, and
        # each y word is stored at its only point. Reads: A 4, u 4 and v 1, 9. Writes: y 3 and A 4. The peak is 6,
        # first reached at the load of v before A's (0,): A[0..3], u[0] and v resident, y's words being stored and
        # released at once.
        run = replay(p, data, 6, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"y": [3, 5, 7], "A": [11, 14, 17, 20]}, reads=9, writes=7, peak=6, updates=7))
        self.assertEqual((run.resident_at_peak, run.peak_at),
                          (tuple(Word("A", (i,)) for i in range(4)) + (Word("u", (0,)), Word("v", ())), move("load", "v")))


def outer_product(x, y):
    """Multiply two values, as the function of an outer product declared without a reduction."""
    return x * y


def double(x):
    """Double a value, as the function of a statement that scales an array."""
    return 2 * x


def add(x, y):
    """Add two values, as the function of an assignment."""
    return x + y


def double_and_add(a, previous):
    """Add twice the operand to the previous value, as the function of an accumulating statement."""
    return previous + 2 * a


class GeneralStatementTest(unittest.TestCase):
    def test_an_assignment_applies_its_function_and_loads_no_accumulator(self):
        # C[i,j] = a[i]·b[j] declared with a function: each point assigns, so C is never read; the emitter loads each
        # a[i] at its first j and holds it to its last, and each b[j] from i = 0 to i = 1. Reads: a 2 and b 3, 5.
        # Writes: C 6. The peak is 5, first reached at (0, 2), the last j of the first row: a[0], b[0], b[1], b[2]
        # and the C being assigned; (1, 0) holds as many.
        p = Program({"i": 2, "j": 3}, [Statement(output=Access("C", "ij"), operands=(Access("a", "i"), Access("b", "j")), reduction="",
                                        function=outer_product)], ("C",))
        data = {"a": [2, -3], "b": [5, 7, 11]}
        product = [[x * y for y in data["b"]] for x in data["a"]]
        run = replay(p, data, 5, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"C": product}, reads=5, writes=6, peak=5, updates=6))
        # The resident words are listed by array name, then by indices, as replay sorts them.
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         ((Word("C", (0, 2)), Word("a", (0,)), Word("b", (0,)), Word("b", (1,)), Word("b", (2,))), Point("C", (0, 2))))
        self.assertEqual(replay(p, None, 5, trace_in_statement_order(p)), Replay(None, 5, 6, 5, 6))

    def test_an_address_of_an_array_updated_in_place_that_no_update_writes_keeps_its_input_value(self):
        # O[i+1] = I[i] over i < 4 on the input O of five words, then P[j] = O[j] + 1 over j < 5: O[0] is written
        # by no update and keeps its input value, which P reads at j = 0 like any input word; replay asks for the
        # final store of the four written addresses only. O's statement assigns, so it reads none of O's input
        # values. In one group each written O stays resident from its update to P's read. Reads: I 4 and O[0] at
        # P(0), 5. Writes: O[1..4] 4 and P 5, 9. The peak is 6, first reached at P's (0,): O[0..4] with P[0].
        shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        later = Statement(output=Access("P", "j"), operands=(Access("O", "j"),), reduction="", function=lambda a: a + 1)
        p = Program({"i": 4, "j": 5}, [shifted, later], ("P", "O"), in_place=("O",), shapes={"O": (5,)})
        run = replay(p, {"I": [3, 5, 7, 11], "O": [100, 0, 0, 0, 0]}, 6, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"P": [101, 4, 6, 8, 12], "O": [100, 3, 5, 7, 11]}, reads=5, writes=9, peak=6, updates=9))
        self.assertEqual((run.resident_at_peak, run.peak_at), (tuple(Word("O", (j,)) for j in range(5)) + (Word("P", (0,)),), Point("P", (0,))))
        self.assertEqual(replay(p, None, 6, trace_in_statement_order(p)), Replay(None, 5, 9, 6, 9))

    def test_the_n_ary_multiply_accumulate_multiplies_every_operand_before_adding(self):
        # C[i] += a[i]·b[i]·d[i]: three operands, the accumulator read implicitly. One point per address, so the
        # emitter loads the three operands, writes C and releases all four at each point: reads 3·2, 6, writes 2,
        # peak 4 at every update.
        p = Program({"i": 2}, [Statement(output=Access("C", "i"), operands=(Access("a", "i"), Access("b", "i"), Access("d", "i")), reduction="")], ("C",))
        run = replay(p, {"a": [2, -3], "b": [5, 7], "d": [11, 13]}, 4, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"C": [110, -273]}, reads=6, writes=2, peak=4, updates=2))
        self.assertEqual(replay(p, None, 4, trace_in_statement_order(p)), Replay(None, 6, 2, 4, 2))

    def test_a_listed_output_reads_the_free_zero_at_the_first_step_and_the_previous_version_afterwards(self):
        # s = Σₖ (2·A[k] + previous) over a scalar reduction: the listed output is the accumulator. At the first step
        # its read is the free zero, so nothing is loaded; afterwards the previous version must be resident, in the
        # slot or reloaded from a store.
        p = Program({"k": 2}, [Statement(output=Access("s", ""), operands=(Access("A", "k"), Access("s", "")), reduction="k", function=double_and_add)], ("s",))
        trace = (move("load", "A", 0), Point("s", (0,)), move("drop", "A", 0), move("load", "A", 1), Point("s", (1,)), move("store", "s"))
        self.assertEqual(replay(p, {"A": [3, 5]}, 2, trace), Replay({"s": 16}, reads=2, writes=1, peak=2, updates=2))
        self.assertEqual(replay(p, None, 2, trace), Replay(None, 2, 1, 2, 2))
        spilled = (*trace[:4], move("store", "s"), move("drop", "s"), move("load", "s"), Point("s", (1,)), move("store", "s"))
        self.assertEqual(replay(p, {"A": [3, 5]}, 2, spilled), Replay({"s": 16}, reads=3, writes=2, peak=2, updates=2))
        released = (*trace[:4], move("store", "s"), move("drop", "s"), Point("s", (1,)))
        for inputs in ({"A": [3, 5]}, None):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, r"nonresident operand: Point\(statement='s', indices=\(1,\)"):
                replay(p, inputs, 2, released)
        with self.assertRaisesRegex(ValueError, r"out-of-order or repeated update: Point\(statement='s', indices=\(1,\)"):
            replay(p, {"A": [3, 5]}, 2, (move("load", "A", 1), Point("s", (1,))))

    def test_a_listed_output_updated_in_place_reads_the_input_value_at_its_first_step(self):
        # The same statement on an input s named in in_place: the first step reads s's input value, which the trace
        # loads before the update; the statement's own two reads of each address precede nothing, so its updates wait
        # for none.
        p = Program({"k": 2}, [Statement(output=Access("s", ""), operands=(Access("A", "k"), Access("s", "")), reduction="k", function=double_and_add)],
                    ("s",), in_place=("s",))
        self.assertEqual(dict(p.readers_of(Word("s", ()))), {"s": 2})
        self.assertEqual([reader for reader in p.readers_of(Word("s", ())) if p.precedes(reader, "s")], [])
        trace = (move("load", "A", 0), move("load", "s"), Point("s", (0,)), move("load", "A", 1), Point("s", (1,)), move("store", "s"))
        self.assertEqual(replay(p, {"A": [3, 5], "s": 100}, 3, trace), Replay({"s": 116}, reads=3, writes=1, peak=3, updates=2))
        without = tuple(op for op in trace if op != move("load", "s"))
        with self.assertRaisesRegex(ValueError, r"nonresident operand: Point\(statement='s', indices=\(0,\)"):
            replay(p, {"A": [3, 5], "s": 100}, 3, without)

    def test_an_intermediate_read_through_several_operands_is_held_or_stored_for_that_read(self):
        # C[i,j] = a[i]·b[j] with a function, then s = Σᵢⱼ (previous + C[i,j] + C[i,j]) through a function that lists
        # its output: the intermediate is read twice at each of s's four points through two operands, so the work
        # is 4 + 4. In one group each C stays resident from its assignment to that read and is never stored: reads
        # a 2 and b 2, 4; writes s 1. Each a[i] is released after its second j and each b[j] after its second i, so
        # the peak is 6, first reached at C's (1, 0): b[0], b[1], C[0,0], C[0,1] resident, a[1] loaded and C[1,0]
        # assigned; C's (1, 1) holds as many. Then s's points hold 5, 4, 3 and 2: with all four C and s, then one C
        # leaving after each of s's reads. Released between statements, each C is stored at its assignment and loaded
        # back at s's read: reads 4 + 4, 8; writes 4 + 1, 5; C's group holds at most 4, first at (0, 1), before a[0]
        # is released: a[0], b[0], b[1] and C[0,1]; s's group holds a C and s at each of its points, never more than 2.
        first = Statement(output=Access("C", "ij"), operands=(Access("a", "i"), Access("b", "j")), reduction="", function=outer_product)
        second = Statement(output=Access("s", ""), operands=(Access("C", "ij"), Access("C", "ij"), Access("s", "")), reduction="ij",
                           function=lambda x, y, previous: previous + x + y)
        p = Program({"i": 2, "j": 2}, [first, second], ("s",))
        data = {"a": [2, 3], "b": [5, 7]}
        total = 2 * sum(x * y for x in data["a"] for y in data["b"])
        run = replay(p, data, 6, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"s": total}, reads=4, writes=1, peak=6, updates=8))
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         ((Word("C", (0, 0)), Word("C", (0, 1)), Word("C", (1, 0)), Word("a", (1,)), Word("b", (0,)), Word("b", (1,))),
                          Point("C", (1, 0))))
        released = replay(p, data, 4, trace_in_statement_order(p, release=True))
        self.assertEqual(released, Replay({"s": total}, reads=8, writes=5, peak=4, updates=8))
        self.assertEqual((released.resident_at_peak, released.peak_at),
                         ((Word("C", (0, 1)), Word("a", (0,)), Word("b", (0,)), Word("b", (1,))), Point("C", (0, 1))))
        self.assertEqual(replay(p, None, 4, trace_in_statement_order(p, release=True)), Replay(None, 8, 5, 4, 8))


class RuledReplayTests(unittest.TestCase):
    def test_statement_order_replays_each_ruled_control_with_values_against_plain_loops(self):
        # Statement order is the canonical order of a ruled declaration too: each address receives the steps of its own
        # chain in loop order, an address whose chain is empty runs none, and the outputs equal plain loops over the
        # same nest. One group holds each input word from its first to its last read, so every input is read once and
        # the traffic is the floor of round four. TRMM (3 by 2): A 6 and B 6 read, C 6 stored; the peak of 7 is first
        # reached at the load of B[2,0] before C's (2, 0, 2), with the three A of row 2, B[0,1], B[1,1] and C[2,0], the
        # words of column 0 having been released at their last read. The triangular sum (5): a 15 and b 5 read, s 5
        # stored, peak 6 first at (3, 3) with b[0..3], a[3,3] and s[3]. The uneven split (5, 3): a 3+4+5+5+5 = 22 and b 5
        # read, s 5 stored, peak 7 at (2, 4) with every b, a[2,4] and s[2]. The short inner domain (6), in place: a
        # 1+2+3 = 6, b 3 and the input s[3..5] 3 read, s 3 stored, s[0..2] keeping their input value, peak 4 at (4, 1)
        # with b[0..1], a[4,1] and s[4].
        A, B = entries((3, 3), 1), entries((3, 2), 2)
        a5, b5 = entries((5, 5), 1), entries((5,), 2)
        a6, b6, s6 = entries((6, 6), 1), entries((6,), 2), [7, -3, 4, 1, 0, 5]
        for p, inputs, outputs, counted in [
            (Program({"i": 3, "j": 2, "k": 3}, [TRMM], ("C",)), {"A": A, "B": B},
             {"C": triangular_product(A, B)}, (12, 6, 7)),
            (Program({"i": 5, "j": 5}, [TRIANGULAR_SUM], ("s",)), {"a": a5, "b": b5},
             {"s": [sum(a5[i][j] * b5[j] for j in range(i + 1)) for i in range(5)]}, (20, 5, 6)),
            (Program({"i": 5, "j": 5, "w": 3}, [UNEVEN_SPLIT], ("s",)), {"a": a5, "b": b5},
             {"s": [sum(a5[i][j] * b5[j] for j in range(min(i + 3, 5))) for i in range(5)]}, (27, 5, 7)),
            (Program({"i": 6, "j": 6}, [SHORT_INNER], ("s",), in_place=("s",)), {"a": a6, "b": b6, "s": s6},
             {"s": [s6[i] + sum(a6[i][j] * b6[j] for j in range(max(i - 2, 0))) for i in range(6)]}, (12, 3, 4)),
        ]:
            with self.subTest(statements=tuple(p.statements), bounds=p.statements[p.outputs[0]].bounds):
                run = replay(p, inputs, p.total_words, trace_in_statement_order(p))
                self.assertEqual(run.outputs, outputs)
                self.assertEqual((run.reads, run.writes, run.peak), counted)
                self.assertEqual(run.updates, p.work)
                self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, *counted, p.work))
                self.assertEqual(replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True)).outputs, outputs)

    def test_replay_refuses_a_trace_that_runs_an_update_of_a_ruled_chain_before_its_predecessor_or_skips_one(self):
        # C[1,0]'s chain is k = 0, 1. A trace that runs (1, 0, 1) first is refused at that update; one that leaves (1, 0, 1)
        # out is refused as unfinished, where the chains of length one, at i = 0, need no second step.
        p = Program({"i": 2, "j": 2, "k": 2}, [TRMM], ("C",))
        with self.assertRaisesRegex(ValueError, "out-of-order or repeated update: Point\\(statement='C', indices=\\(1, 0, 1\\)\\)"):
            replay(p, None, p.total_words, [Move("load", Word("A", (1, 1))), Move("load", Word("B", (1, 0))), Point("C", (1, 0, 1))])
        order = list(p.points("C"))
        with self.assertRaisesRegex(ValueError, "unfinished program: Word\\(array='C', indices=\\(1, 0\\)\\)"):
            replay(p, None, p.total_words, emit_moves_for_grouped_updates(p, [order[:3] + order[4:]]))

    def test_statement_order_replays_a_chain_that_an_output_axis_cuts_with_values_against_plain_loops(self):
        # The reduction outermost and the output axis inside it, bounded by it: s[i] = Σ_{k>=i} a[k,i]·b[k], and a band,
        # y[i] = Σ_{|k-i|<W} a[k,i]·b[k]. Statement order runs each address's steps in loop order and the outputs are the
        # plain loops' over the same nests; one group reads each input address once and stores each output once, the
        # floor: a's 10 and b's 4 against s's 4, then a's 16 and b's 6 against y's 6.
        a4, b4 = entries((4, 4), 1), entries((4,), 2)
        a6, b6 = entries((6, 6), 1), entries((6,), 2)
        for p, inputs, outputs, counted in (
            (Program({"k": 4, "i": 4}, [INSIDE_OUT_TRIANGLE], ("s",)), {"a": a4, "b": b4}, {"s": [sum(a4[k][i] * b4[k] for k in range(i, 4)) for i in range(4)]}, (14, 4, 5)),
            (Program({"k": 6, "i": 6, "w": 1}, [BAND], ("y",)), {"a": a6, "b": b6}, {"y": [sum(a6[k][i] * b6[k] for k in range(6) if abs(k - i) < 2) for i in range(6)]}, (22, 6, 4)),
        ):
            with self.subTest(bounds=p.statements[p.outputs[0]].bounds):
                run = replay(p, inputs, p.total_words, trace_in_statement_order(p))
                self.assertEqual((run.outputs, run.updates, (run.reads, run.writes, run.peak)), (outputs, p.work, counted))
                self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, *counted, p.work))

    def test_statement_order_replays_every_accepted_random_declaration_without_raising(self):
        # A census over random tiny declarations: one ruled statement over two to four axes, its output axes and
        # reduction axes split at random, its loop order a random permutation, which may put an output axis inside a
        # chain axis, its bounds random, its output fresh or updated in place, and half the time a rectangular reader
        # of the output after it. Statement order is the canonical order of every accepted declaration, so each one's
        # replays without values and raises nothing: every update once, the traffic at least the floor. A declaration
        # is refused at construction, by a rule that cannot be ordered or a fresh output an address of which no update
        # writes, and nothing is claimed of it.
        random = Random(31)
        accepted = 0
        while accepted < 200:
            axes = "ijkl"[:random.randint(2, 4)]
            free = "".join(axis for axis in axes if random.random() < 0.6) or axes[0]
            reduction = "".join(axis for axis in axes if axis not in free)
            order = list(axes)
            random.shuffle(order)
            order = "".join(order)
            bounds = {axis: tuple(random_bound(random, order[:position], order) for _ in range(2)) for position, axis in enumerate(order) if random.random() < 0.7}
            statements = [Statement(Access("a", free), Access("b", free), Access("s", free), reduction, order=order, bounds=bounds)]
            if random.random() < 0.5:
                statements.append(Statement(Access("s", free), Access("c", ""), Access("t", free), ""))
            in_place = ("s",) if random.random() < 0.5 else ()
            try:
                p = Program({axis: random.randint(1, 3) for axis in axes}, statements, tuple(s.output.name for s in statements), in_place=in_place)
            except ValueError:
                continue
            accepted += 1
            with self.subTest(order=order, bounds=bounds, in_place=bool(in_place), readers=len(statements) - 1):
                run = replay(p, None, p.total_words, trace_in_statement_order(p))
                self.assertEqual((run.updates, run.traffic >= p.compulsory), (p.work, True))


class SameStatementReadTests(unittest.TestCase):
    def test_statement_order_replays_each_control_with_values_against_plain_loops(self):
        # Statement order is the canonical order of a statement that reads its own array: each read finds the version its
        # position names, an earlier update's or the input's, and the outputs equal plain loops over the same nests in exact
        # rationals. One group holds each word from its first to its last read, so every address read at version 0 is loaded
        # once and each written address stored once, the floor. Example 1 (5 by 4): A's column of the first step and B[1..3]
        # read, 8, four addresses stored, the peak of 8 first reached at (1, 3). LU (5): the first row and column and each
        # written address at its first step read, 24, sixteen stored, the peak of 17 first at the load of A[4,0] before
        # (0, 4, 1). Cholesky (5): twenty-four read, the upper triangle through A[k,j] included, ten stored, the peak of 11
        # first at the load of A[0,4] before (0, 4, 4). Value-free replay counts the same, and the trace fits its own peak.
        A = [[Fraction(value, 2) for value in row] for row in entries((5, 5), 1)]
        A1 = [[Fraction(value, 2) for value in row] for row in entries((5, 4), 1)]
        B = entries((5,), 2)
        for p, inputs, outputs, counted, peak_at in (
            (example_one(5, 3), {"A": A1, "B": B}, {"A": stencil_reference(A1, B)}, (8, 4, 8), Point("A", (1, 3))),
            (lu(5), {"A": A}, {"A": factorization_reference(A, True)}, (24, 16, 17), Move("load", Word("A", (4, 0)))),
            (right_looking_cholesky(5), {"A": A}, {"A": factorization_reference(A, False)}, (24, 10, 11), Move("load", Word("A", (0, 4)))),
        ):
            with self.subTest(statements=tuple(p.statements), bounds=p.statements[p.outputs[0]].bounds):
                run = replay(p, inputs, p.total_words, trace_in_statement_order(p))
                self.assertEqual((run.outputs, run.updates, (run.reads, run.writes, run.peak), run.peak_at), (outputs, p.work, counted, peak_at))
                self.assertEqual(run.traffic, p.compulsory)
                self.assertEqual(replay(p, None, counted[2], trace_in_statement_order(p)), Replay(None, *counted, p.work))
                self.assertEqual(replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True)).outputs, outputs)

    def test_replay_refuses_a_reader_that_runs_before_the_update_whose_value_it_reads(self):
        # Example 1 with t innermost, i outer: (1,1), (1,2), (2,2), (1,3). At (2, 2) the read A[3,2] names the update
        # (1, 3), not yet run, and the refusal names the word and its reader; A[1,2] and A[2,2] were made by (1, 1) and
        # (1, 2) and pass. LU and Cholesky with k from N-1 down: the first update is (3, 4, 4), the fourth step of
        # A[4,4]'s chain, whose sources, A[4,4] after (2, 4, 4), A[4,3] and A[3,4], no update has produced; it is refused
        # as the step it is, with values and without.
        p = example_one(5, 3)
        self.assertEqual([q.indices for q in p.points("A", traversal="it")], [(1, 1), (1, 2), (2, 2), (1, 3)])
        for inputs in (None, {"A": entries((5, 4), 1), "B": entries((5,), 2)}):
            with self.subTest(values=inputs is not None), self.assertRaisesRegex(
                    ValueError, r"out-of-order read of unfinished Word\(array='A', indices=\(3, 2\)\): Point\(statement='A', indices=\(2, 2\)\)"):
                replay(p, inputs, p.total_words, emit_moves_for_grouped_updates(p, [p.points("A", traversal="it")]))
        for build, upper in ((lu, True), (right_looking_cholesky, False)):
            p = build(5)
            down = [Point("A", (k, i, j)) for k in reversed(range(5)) for i in range(k + 1, 5) for j in range(k + 1, 5 if upper else i + 1)]
            self.assertEqual((sorted(down, key=lambda q: q.indices), down[0]), (sorted(p.points("A"), key=lambda q: q.indices), Point("A", (3, 4, 4))))
            for inputs in (None, {"A": entries((5, 5), 1)}):
                with self.subTest(statement=build.__name__, values=inputs is not None), self.assertRaisesRegex(
                        ValueError, r"out-of-order or repeated update: Point\(statement='A', indices=\(3, 4, 4\)\)"):
                    replay(p, inputs, p.total_words, emit_moves_for_grouped_updates(p, [down]))

    def test_a_trace_with_k_innermost_within_each_output_address_is_legal_and_replays_the_reference(self):
        # k innermost within each (i, j), the pairs in canonical order: each address receives the steps of its chain in
        # order, and every read's producer lies in a pair before its reader's, A[i,k] made in (i, k) and A[k,j] in (k, j),
        # or is the input, as Cholesky's A[k,j] above the diagonal is. So the trace is legal where the nest k, i, j is
        # one legal order among others, and its outputs are the plain loops'. Each address is loaded at the first step of
        # its chain and stored at its last, so the traffic is the floor again; the peak is 13 for LU, first at the load of
        # A[3,3] before (0, 3, 3), and 8 for Cholesky, first at the load of A[0,3].
        A = entries((5, 5), 1)
        for build, upper, counted, peak_at in ((lu, True, (24, 16, 13), Move("load", Word("A", (3, 3)))),
                                               (right_looking_cholesky, False, (24, 10, 8), Move("load", Word("A", (0, 3))))):
            p = build(5)
            pairs = list(dict.fromkeys((q.indices[1], q.indices[2]) for q in p.points("A")))  # The pairs as the nest first meets them.
            inner = [Point("A", (k, i, j)) for i, j in pairs for k in range(min(i, j))]
            with self.subTest(statement=build.__name__):
                self.assertEqual(sorted(inner, key=lambda q: q.indices), sorted(p.points("A"), key=lambda q: q.indices))  # Every point once.
                run = replay(p, {"A": A}, p.total_words, emit_moves_for_grouped_updates(p, [inner]))
                self.assertEqual((run.outputs, run.updates, (run.reads, run.writes, run.peak), run.peak_at),
                                 ({"A": factorization_reference(A, upper)}, p.work, counted, peak_at))
                self.assertEqual(replay(p, None, p.total_words, emit_moves_for_grouped_updates(p, [inner])), Replay(None, *counted, p.work))
