"""Check which addresses, value versions and reduction order a declaration specifies."""

from dataclasses import replace
from itertools import islice, product
from math import prod
import re
from time import perf_counter
from random import Random
import unittest

from deinsum import (
    Access, Candidate, ImageSize, Miss, Point, Program, Statement, Word, analyze_io, right_looking_cholesky, consume_each_h, deinsum_chain, emit_moves_for_grouped_updates,
    example_one, fixed_tap_filter, fusion, gemm, lu, mttkrp, replay, ri_tk, short_inner, st1, symm, symmetrized_product, syrk, three_mm,
    three_tap_filter, trace_in_statement_order, triangular_sum, trmm, two_mm, uneven_split,
)
from deinsum.kernels.controls import stencil_average
from papers.notes.random_declarations import random_bound
from tests.declarations import (
    BAND, INSIDE_OUT_TRIANGLE, SHORT_INNER, TRAILING_SQUARE_SUM, TRMM, TRIANGULAR_SUM, UNEVEN_SPLIT, UNORDERABLE_BOUNDS, floor_by_walk, forward_reader,
    nest_points, own_array_declaration, producing_update, selected, rank_one_in_place, read_then_update_in_place,
    three_tap_window, trailing_square_product,
)


class DeclarationTests(unittest.TestCase):
    def test_consumer_reads_the_completed_intermediate_and_previous_output_version(self):
        p = fusion(2, 3, 5)
        self.assertEqual((p.work, p.compulsory), (36, 40))
        self.assertEqual(len(list(p.points("h"))), 30)
        self.assertEqual(len(list(p.points("y"))), 6)
        points = [Point("h", (1, 2, k)) for k in range(5)]
        groups = p.address_groups(points)
        self.assertEqual(set(groups), {
            *(Word("T", (1, 2, k)) for k in range(5)), *(Word("v", (k,)) for k in range(5)), Word("h", (1, 2)),
        })
        self.assertEqual(groups[Word("h", (1, 2))], set(points))
        self.assertEqual(p.sources(Point("y", (1, 2))),
                         (points[-1], Word("w", (2,)), Point("y", (1, 1))))
        self.assertEqual(set(p.array_edges()), {
            (Access("T", "ijk"), "h"), (Access("v", "k"), "h"), (Access("h", "ij"), "h"),
            (Access("h", "ij"), "y"), (Access("w", "j"), "y"), (Access("y", "i"), "y"),
        })

    def test_invalid_declarations_rejected_before_counting(self):
        basic = fusion(2, 3, 5)
        h, y = basic.statements.values()
        for statements in (
            (y, h),  # forward read
            (h, h, y),  # two writers
            (h, replace(y, operands=(Access("h", "ji"), y.right))),  # transposed read of a non-square tensor
            (h, replace(y, reduction="i")),  # free and reduced axis coincide
        ):
            with self.subTest(statements=statements), self.assertRaises(ValueError):
                Program(basic.extents, statements, ("y",))
        for axes in (None, 7):
            with self.subTest(axes=axes), self.assertRaisesRegex(ValueError, "invalid access"):
                Program(basic.extents, [h, replace(y, operands=(Access("h", axes), y.right))], ("y",))

    def test_every_access_of_a_tensor_requires_the_same_ordered_shape(self):
        basic = fusion(2, 3, 5)
        h, y = basic.statements.values()
        z = Statement(Access("T", "ijl"), Access("v", "l"), Access("z", "ij"), "l")
        with self.assertRaisesRegex(ValueError, "but T has shape"):
            Program(dict(basic.extents, l=4), [h, y, z], ("y", "z"))

    def test_matrix_square_uses_two_access_maps_into_one_stored_input(self):
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        p = Program(dict(i=2, j=2, k=2), [square], ("C",))
        run = replay(p, {"A": [[1, -2], [3, 4]]}, 8, trace_in_statement_order(p))
        self.assertEqual(run.outputs, {"C": [[-5, -10], [15, 10]]})
        self.assertEqual((run.reads, run.writes), (4, 4))

    def test_update_with_most_words_names_an_update_needing_the_most_distinct_words(self):
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        share = Statement(Access("A", "ik"), Access("A", "jk"), Access("C", "ij"), "k")
        for statement, extents, expected in [
            (gemm(2, 2, 2).statements["C"], dict(i=2, j=2, k=2), (Word("A", (0, 0)), Word("B", (0, 0)), Word("C", (0, 0)))),
            (square, dict(i=2, j=2, k=2), (Word("A", (0, 1)), Word("A", (1, 0)), Word("C", (0, 0)))),
            (square, dict(i=1, j=1, k=1), (Word("A", (0, 0)), Word("C", (0, 0)))),  # Unit extents force one word.
            (share, dict(i=2, j=2, k=1), (Word("A", (0, 0)), Word("A", (1, 0)), Word("C", (0, 1)))),  # k unit, i and j differ.
            (share, dict(i=1, j=1, k=2), (Word("A", (0, 0)), Word("C", (0, 0)))),  # A shared axis of extent two separates nothing.
            (Statement(Access("a", ""), Access("a", ""), Access("x", ""), ""), {}, (Word("a", ()), Word("x", ()))),
        ]:
            p = Program(extents, [statement], (statement.output.name,))
            point, words = p.update_with_most_words(statement.output.name)
            with self.subTest(statement=statement, extents=extents):
                self.assertEqual(words, expected)
                self.assertEqual(len(set(p.words(point))), len(words))  # The witness really needs them.
                self.assertEqual(max(len(set(p.words(q))) for q in p.points(statement.output.name)), len(words))  # And none needs more.

    def test_update_with_most_words_costs_no_visit_of_the_domain(self):
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        p = Program(dict(i=10**9, j=10**9, k=10**9), [square], ("C",))
        self.assertEqual(p.update_with_most_words("C")[1], (Word("A", (0, 1)), Word("A", (1, 0)), Word("C", (0, 0))))

    def test_update_with_most_words_separates_components_whose_agreements_chain_through_offsets(self):
        # A[j+3], A[i+2] and A[j+2] over i < 5 and j < 1: the first and third agree when i = j + 1, the second and
        # third when i = j, and at i = 2 none does, four words with the output. A search of coordinates below the
        # number of axes, 0 and 1, meets an agreement at every point and named three.
        chained = Statement(output=Access("C", "ij"), operands=(Access("A", "j", offsets=(3,)), Access("A", "i", offsets=(2,)), Access("A", "j", offsets=(2,))),
                            reduction="", function=lambda a, b, c: a + b + c)
        p = Program(dict(i=5, j=1), [chained], ("C",), shapes={"A": (7,)})
        self.assertEqual(p.update_with_most_words("C"), (Point("C", (2, 0)), (Word("A", (3,)), Word("A", (4,)), Word("A", (2,)), Word("C", (2, 0)))))

    def test_update_with_most_words_agrees_with_a_visit_of_every_point_on_tiny_declarations_with_offsets(self):
        # The independent reference is the maximum over every point of a tiny domain, for declarations of one array
        # read through several shifted components: the search must name as many words at each, whatever the pattern
        # of agreement. The shapes follow from the accesses; a component with no axis is given the first.
        random = Random(7)
        checked = 0
        while checked < 400:
            axes = "ijkm"[:random.randint(1, 3)]
            extents = {axis: random.randint(1, 4) for axis in axes}
            rank = random.randint(1, len(axes))
            components = [Access("A", "".join(random.sample(axes, rank)), offsets=tuple(random.randint(0, 3) for _ in range(rank)))
                          for _ in range(random.randint(1, 4))]
            shape = tuple(max(extents[access.axes[d]] + access.offsets[d] for access in components) for d in range(rank))
            statement = Statement(output=Access("C", axes), operands=tuple(components), reduction="",
                                  function=(lambda *values: sum(values)) if len(components) > 1 else (lambda value: value))
            try:
                p = Program(extents, [statement], ("C",), shapes={"A": shape})
            except ValueError:  # A declaration whose accesses disagree on the array's shape is refused, not searched.
                continue
            point, words = p.update_with_most_words("C")
            visited = max(len(set(p.words(q))) for q in p.points("C"))
            with self.subTest(components=[repr(a) for a in components], extents=extents):
                self.assertEqual(len(words), visited)
                self.assertEqual(len(set(p.words(point))), visited)  # The named point attains it.
            checked += 1

    def test_a_later_access_may_permute_a_square_tensors_axes_and_reads_the_transposed_element(self):
        basic = fusion(3, 3, 2)
        h, y = basic.statements.values()
        p = Program(basic.extents, [h, replace(y, operands=(Access("h", "ji"), y.right))], ("y",))
        self.assertEqual(p.tensors["h"].shape, (3, 3))
        tensor = [[[1 + (i * 3 + j) * 2 + k for k in range(2)] for j in range(3)] for i in range(3)]
        v, w = [2, -1], [3, -2, 4]
        hh = [[sum(x * z for x, z in zip(row, v)) for row in plane] for plane in tensor]
        intended = [sum(hh[i][j] * w[j] for j in range(3)) for i in range(3)]
        transposed = [sum(hh[j][i] * w[j] for j in range(3)) for i in range(3)]
        self.assertNotEqual(intended, transposed)
        run = replay(p, {"T": tensor, "v": v, "w": w}, 40, trace_in_statement_order(p))
        self.assertEqual(run.outputs, {"y": transposed})

    def test_free_axes_keep_the_declared_order_without_the_reduction(self):
        # A statement's free axes are its output's, in the declared extent order; its reduction axes are left out, and a statement
        # with a scalar output has none. Boxes, lines and the derived tile are all laid over these axes.
        program = mttkrp(2, 2, 2, 2)
        self.assertEqual([program.free_axes(name) for name in program.statements], ["jkl", "il"])
        self.assertEqual(gemm(2, 2, 2).free_axes("C"), "ij")
        dot = Program({"k": 3}, [Statement(Access("a", "k"), Access("b", "k"), Access("c", ""), "k")], ("c",))
        self.assertEqual(dot.free_axes("c"), "")
        with self.assertRaisesRegex(ValueError, "unknown statement 'A'"):
            program.free_axes("A")

    def test_reduction_order_independent_of_domain_order(self):
        s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        p = Program(dict(i=2, j=3), [s], ("s",))
        order = [Point("s", (i, j)) for j, i in product(range(3), range(2))]
        self.assertEqual(p.sources(order[2])[-1], order[1])
        self.assertEqual(p.loop_order("s"), "ji")
        self.assertEqual(list(p.points("s")), order)
        # A point's tuple follows the declared extent order, so compare the updates by axis name.
        permuted = Program(dict(reversed(p.extents.items())), [s], ("s",))
        self.assertEqual([dict(zip("ji", q.indices)) for q in permuted.points("s")],
                         [{"j": j, "i": i} for j, i in product(range(3), range(2))])
        inputs = {"a": [[1, 2, 3], [4, 5, 6]], "b": [[1, 0], [0, 2], [3, 0]]}
        run = replay(p, inputs, 3, emit_moves_for_grouped_updates(p, [order]))
        self.assertEqual(run.outputs, {"s": 20})
        self.assertEqual(replay(p, inputs, 3, trace_in_statement_order(p)), run)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, inputs, 3, emit_moves_for_grouped_updates(p, [p.points("s", traversal="ij")]))


class InPlaceUpdateTests(unittest.TestCase):
    def test_an_output_array_named_in_place_is_updated_in_place_and_its_own_word_is_the_first_steps_source(self):
        # A[i,j] += u[i]·v[j] in place: the positional form reads the address it writes, and A named in in_place, each
        # address's one step reads A's input value, so the accumulator's source is the output's own word and A is both
        # an input and the output, never an intermediate. The floor reads A once and stores it once: u 2 + v 2 + A 4 +
        # A 4, 12. The eight words are u 2, v 2 and A 4. No other statement reads an address of A, so its updates wait
        # for no read.
        p = rank_one_in_place()
        self.assertEqual(p.sources(Point("A", (1, 0))), (Word("u", (1,)), Word("v", (0,)), Word("A", (1, 0))))
        self.assertEqual((p.updates_in_place("A"), p.inputs, p.intermediates, p.outputs), (True, ("u", "v", "A"), (), ("A",)))
        self.assertEqual((p.compulsory, p.total_words), (12, 8))
        self.assertEqual(dict(p.readers_of(Word("A", (0, 0)))), {})

    def test_the_same_statement_without_its_array_named_in_place_makes_a_fresh_result(self):
        # With A not named, the first step reads the free zero, A is no input and the floor reads u and v only, 2 + 2 +
        # 4, 8 against 12.
        update, = rank_one_in_place().statements.values()
        fresh = Program({"i": 2, "j": 2}, [update], ("A",))
        self.assertEqual((fresh.updates_in_place("A"), fresh.inputs, fresh.compulsory, fresh.sources(Point("A", (1, 0)))[-1]),
                         (False, ("u", "v"), 8, Word("A", (1, 0))))

    def test_a_published_declaration_updates_no_array_in_place(self):
        # gemm's result starts at the free zero and is no input, as before the keyword existed.
        self.assertEqual(gemm(2, 2, 2).inputs, ("A", "B"))
        self.assertEqual((gemm(2, 2, 2).updates_in_place("C"), gemm(2, 2, 2).sources(Point("C", (0, 0, 0)))[-1]),
                         (False, Word("C", (0, 0))))

    def test_same_as_distinguishes_an_update_in_place_from_a_fresh_product(self):
        # The same extents, statement and outputs declare A += u·v in place or the fresh A = u⊗v; only in_place
        # separates them, and with it the floor, 12 against 8, and which traces are legal.
        p = rank_one_in_place()
        update, = p.statements.values()
        fresh = Program(p.extents, [update], ("A",))
        self.assertFalse(p.same_as(fresh))
        self.assertFalse(fresh.same_as(p))
        self.assertTrue(p.same_as(rank_one_in_place()))
        basic = fusion(2, 2, 2)
        look_alike = Program(basic.extents, basic.statements.values(), ("y",), in_place=("h",))
        self.assertFalse(look_alike.same_as(basic))
        self.assertFalse(basic.same_as(look_alike))

    def test_a_hand_schedule_refuses_a_look_alike_that_updates_h_in_place(self):
        # A hand schedule recognises its declaration through same_as, so fusion's look-alike updating h in place is refused.
        basic = fusion(2, 2, 2)
        look_alike = Program(basic.extents, basic.statements.values(), ("y",), in_place=("h",))
        with self.assertRaisesRegex(ValueError, "expected the two-statement example"):
            list(consume_each_h(look_alike))

    def test_statement_refuses_the_removed_start_argument(self):
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'start'"):
            Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "", start="value")

    def test_program_refuses_an_in_place_name_no_access_declares_no_statement_writes_or_twice(self):
        update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        for named, message in [
            (("A", "B"), "in_place names 'B', which no access declares"),
            (("A", "A"), "in_place names an array twice"),
            (("u",), "in_place names 'u', which no statement writes"),  # An array no statement writes is an input already.
        ]:
            with self.subTest(named=named), self.assertRaisesRegex(ValueError, message):
                Program({"i": 2, "j": 2}, [update], ("A",), in_place=named)

    def test_an_in_place_statement_waits_for_the_earlier_statements_that_read_its_first_version(self):
        # y[i] = sum_j A[i,j]·w[j], then A[i,j] += u[i]·v[j]: y reads each A address once before A is updated in
        # place, so each A address has y for a reader of its one read, the read each of A's updates waits for at
        # its address. The floor reads A 4, w 2, u 2 and v 2 and stores y 2 and A 4, 16.
        p = read_then_update_in_place()
        self.assertEqual(dict(p.readers_of(Word("A", (1, 0)))), {"y": 1})
        self.assertEqual(p.sources(Point("y", (0, 1))), (Word("A", (0, 1)), Word("w", (1,)), Point("y", (0, 0))))
        self.assertEqual((p.inputs, p.compulsory), (("A", "w", "u", "v"), 4 + 2 + 2 + 2 + 2 + 4))

    def test_without_the_array_named_in_place_the_earlier_read_of_it_is_a_forward_read(self):
        # Without A named in place, y's read of A precedes its producer, a forward read.
        p = read_then_update_in_place()
        reader, update = p.statements.values()
        with self.assertRaisesRegex(ValueError, "y needs a preceding producer of A"):
            Program(p.extents, [reader, update], ("y", "A"))


class CompulsoryTrafficTests(unittest.TestCase):
    def test_the_floor_counts_the_addresses_a_read_names_at_version_zero_and_an_update_writes(self):
        # O[i+1] = I[i] over i < 4 on the input O of five words, then P[j] = O[j] + 1 over j < 5: O's statement assigns,
        # so O[1..4] are overwritten without a read, and O[0], which no update writes, is read at version 0 by P.
        # Reads: I[0..3] 4 and O[0] 1, 5. Stores: O[1..4] 4 and P[0..4] 5, 9. The floor is 14, the traffic of the
        # statement order in one group, where charging every word of every input and output gave 19, above that trace.
        shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        later = Statement(output=Access("P", "j"), operands=(Access("O", "j"),), reduction="", function=lambda a: a + 1)
        p = Program({"i": 4, "j": 5}, [shifted, later], ("P", "O"), in_place=("O",), shapes={"O": (5,)})
        run = replay(p, {"I": [3, 5, 7, 11], "O": [100, 0, 0, 0, 0]}, p.total_words, trace_in_statement_order(p))
        self.assertEqual((run.reads, run.writes, run.traffic), (5, 9, 14))
        self.assertEqual(p.compulsory, 14)

    def test_an_assigning_statement_in_place_reads_none_of_the_array_it_overwrites(self):
        # O[i] = 2·I[i] in place over i < 4, O the only output: the statement assigns, so no input value of O is read
        # and the floor reads I 4 and stores O 4, 8, where an update reading its accumulator would make 12.
        p = Program({"i": 4}, [Statement(output=Access("O", "i"), operands=(Access("I", "i"),), reduction="", function=lambda a: 2 * a)],
                    ("O",), in_place=("O",))
        self.assertEqual((p.inputs, p.compulsory), (("I", "O"), 8))
        run = replay(p, {"I": [1, 2, 3, 5], "O": [7, 7, 7, 7]}, 4, trace_in_statement_order(p))
        self.assertEqual((run.outputs, run.reads, run.writes, run.traffic), ({"O": [2, 4, 6, 10]}, 4, 4, 8))

    def test_an_accumulating_statement_in_place_reads_and_stores_each_address_it_writes(self):
        # O[i+1] += I[i] in place over i < 4 with O of five words: the listed output makes the statement accumulate, so
        # the first step at each written address reads the input value. Reads: I[0..3] 4 and O[1..4] 4, 8. Stores:
        # O[1..4] 4. The floor is 12, the replayed traffic, where charging every word gave 14; the rank-1 update, which
        # writes every address, keeps its 12.
        accumulated = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"), Access("O", "i", offsets=(1,))),
                                reduction="", function=lambda a, previous: previous + a)
        p = Program({"i": 4}, [accumulated], ("O",), in_place=("O",), shapes={"O": (5,)})
        self.assertEqual((p.compulsory, rank_one_in_place().compulsory), (12, 12))
        run = replay(p, {"I": [1, 2, 3, 5], "O": [7, 1, 1, 1, 1]}, 5, trace_in_statement_order(p))
        self.assertEqual((run.outputs, run.reads, run.writes, run.traffic), ({"O": [7, 2, 3, 4, 6]}, 8, 4, 12))

    def test_an_input_read_in_part_is_charged_only_at_the_addresses_read(self):
        # O[i] = I[i+1] over i < 3 with I of five words: no statement writes I and its one read names I[1..3]; I[0] and
        # I[4] are never read. The floor reads 3 addresses of I and stores O 3, 6, where the whole array made 8.
        p = Program({"i": 3}, [Statement(output=Access("O", "i"), operands=(Access("I", "i", offsets=(1,)),), reduction="", function=lambda a: a)],
                    ("O",), shapes={"I": (5,)})
        self.assertEqual(p.compulsory, 6)
        run = replay(p, {"I": [1, 2, 3, 5, 9]}, 3, trace_in_statement_order(p))
        self.assertEqual((run.outputs, run.reads, run.writes, run.traffic), ({"O": [2, 3, 5]}, 3, 3, 6))

    def test_an_in_place_output_stores_only_the_addresses_an_update_writes(self):
        # O[i,j+1] = I[i,j] in place over i < 3 and j < 3 with O of 3 by 4: column 0 of O is written by no update and
        # never leaves slow memory. The floor reads I 9 and stores 9 of O's 12 addresses, 18, where every word made 33.
        p = Program({"i": 3, "j": 3}, [Statement(output=Access("O", "ij", offsets=(0, 1)), operands=(Access("I", "ij"),), reduction="", function=lambda a: a)],
                    ("O",), in_place=("O",), shapes={"O": (3, 4)})
        self.assertEqual((p.written("O"), p.compulsory), ((range(0, 3), range(1, 4)), 18))
        data = [[3 * i + j for j in range(3)] for i in range(3)]
        run = replay(p, {"I": data, "O": [[0] * 4 for _ in range(3)]}, 4, trace_in_statement_order(p))
        self.assertEqual((run.outputs, run.reads, run.writes, run.traffic), ({"O": [[0, *row] for row in data]}, 9, 9, 18))

    def test_two_reads_of_one_array_whose_images_overlap_count_the_overlap_once(self):
        # O[i,j] = I[i,j] + I[i+1,j+1] over i, j < 3 with I of 4 by 4: the two images are the 3 by 3 squares at the
        # array's top left and bottom right, overlapping in the 2 by 2 square I[1..2, 1..2]; their union is 9 + 9 − 4,
        # 14 addresses, not 18. The floor reads 14 and stores O 9, 23, the replayed traffic, where the whole array made 25.
        p = Program({"i": 3, "j": 3}, [Statement(output=Access("O", "ij"), operands=(Access("I", "ij"), Access("I", "ij", offsets=(1, 1))),
                                                                  reduction="", function=lambda a, b: a + b)], ("O",), shapes={"I": (4, 4)})
        self.assertEqual(p.compulsory, 23)
        data = [[10 * a + b for b in range(4)] for a in range(4)]
        run = replay(p, {"I": data}, p.total_words, trace_in_statement_order(p))
        self.assertEqual((run.outputs, run.reads, run.writes, run.traffic),
                         ({"O": [[data[a][b] + data[a + 1][b + 1] for b in range(3)] for a in range(3)]}, 14, 9, 23))

    def test_whole_arrays_keep_the_floor_at_the_sizes_of_the_inputs_and_outputs(self):
        # Where every address of every input is read and of every output written, the floor is the sum of their sizes,
        # as it was before addresses were counted: the published declarations read and write whole arrays, with or
        # without offsets, and so does an update in place that writes every address.
        for p in (gemm(2, 3, 5), fusion(2, 3, 5), mttkrp(2, 3, 4, 5), two_mm(2, 3, 5, 7), three_mm(2, 3, 4, 5, 7),
                  deinsum_chain(5, 3, 2, 7, 11), ri_tk(2, 3, 5, 7), syrk(5, 3), symm(3, 2), symmetrized_product(2), st1(2, 3),
                  fixed_tap_filter(4), rank_one_in_place(), read_then_update_in_place()):
            with self.subTest(statements=tuple(p.statements)):
                self.assertEqual(p.compulsory, sum(p.tensors[name].size for name in p.inputs + p.outputs))


def symmetrized_product_sum(a, b, c, d, previous):
    """Add the two products of the symmetrized product to the previous value, as a statement's function."""
    return previous + a * b + c * d


SYMMETRIZED_PRODUCT = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("B", "ik"), Access("A", "kj"), Access("C", "ij")),
                                reduction="k", function=symmetrized_product_sum)  # C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j], the output listed among five operands.


def add(x, y):
    """Add two values, as a statement's function."""
    return x + y


class GeneralStatementTests(unittest.TestCase):
    def test_the_keyword_form_with_two_operands_and_no_function_is_the_positional_form(self):
        # The general form declares its output, operands and reduction by keywords; with two operands and no function
        # it is the n-ary multiply–accumulate of the positional form, and the two compare equal.
        product = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
        general = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj")), reduction="k")
        self.assertEqual(general, product)
        self.assertEqual((product.output, product.operands, product.reduction, product.function),
                         (Access("C", "ij"), (Access("A", "ik"), Access("B", "kj")), "k", None))
        self.assertEqual((general.left, general.right), general.operands)
        self.assertEqual(general.accesses, (Access("A", "ik"), Access("B", "kj"), Access("C", "ij")))
        self.assertTrue(Program(dict(i=2, j=2, k=2), [product], ("C",)).same_as(Program(dict(i=2, j=2, k=2), [general], ("C",))))

    def test_left_and_right_name_the_operands_of_a_statement_of_exactly_two(self):
        triple = Statement(output=Access("C", "i"), operands=(Access("a", "i"), Access("b", "i"), Access("d", "i")), reduction="")
        single = Statement(output=Access("C", "i"), operands=(Access("a", "i"),), reduction="", function=add)
        for statement, count in ((triple, "three"), (single, "one")):
            with self.subTest(operands=count), self.assertRaisesRegex(ValueError, f"left and right name the operands of a statement of exactly two, not {count}"):
                statement.left
        self.assertEqual(single.operands, (Access("a", "i"),))

    def test_a_function_that_reduces_must_read_its_output_through_an_operand(self):
        # With a function the statement assigns, so a reduction whose output no operand reads would be overwritten at
        # every step but the last; it is refused, naming the rule. Listing the output's access among the operands
        # makes the function accumulate, and a statement without a function always does.
        with self.assertRaisesRegex(ValueError, "C reduces over k with a function but no operand reads C"):
            Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj")), reduction="k", function=add)
        accumulating = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), reduction="k", function=symmetrized_product_sum)
        self.assertEqual(accumulating.accesses[-2:], (Access("C", "ij"), Access("C", "ij")))
        Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj")), reduction="", function=add)
        Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")

    def test_the_positional_form_takes_no_function(self):
        # The positional form is the two-operand multiply–accumulate; a function is declared with output= and
        # operands=, so a function beside the positional operands is refused.
        with self.assertRaisesRegex(TypeError, "the positional form is the two-operand multiply–accumulate and takes no function"):
            Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", function=add)

    def test_a_statement_without_a_function_does_not_list_its_output(self):
        # Without a function the statement is the n-ary multiply–accumulate and reads its accumulator implicitly, at
        # every step and in place alike, so an operand that is the output's own access is refused, naming the rule:
        # replay used to compute previous + ∏ operands with that operand among them, previous + A·B·previous here.
        for reduction in ("k", ""):
            with self.subTest(reduction=reduction), self.assertRaisesRegex(
                   ValueError, r"a statement without a function is the n-ary multiply–accumulate and reads its accumulator "
                              r"implicitly, so no operand may be its output: C\[i,j\] is among the operands of C"):
                Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), reduction=reduction)
        # One predicate decides it: a statement reads the version before each of its updates exactly when it
        # accumulates, which the positional form always does, a function listing its output does and an assignment does not.
        self.assertTrue(gemm(2, 2, 2).statement("C").accumulates)
        self.assertTrue(symmetrized_product(2).statement("C").accumulates)
        self.assertFalse(st1(2, 3).statement("C").accumulates)

    def test_a_declared_statement_replaces_its_operands_only_through_operands(self):
        # There is no third call form: left and right beside operands are refused, so dataclasses.replace spells a
        # replaced operand through operands, the one field, and left and right remain reads of a declared statement.
        y = Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j")
        with self.assertRaisesRegex(TypeError, "left and right name the operands of a declared statement of exactly two"):
            Statement(output=Access("y", "i"), operands=(Access("h", "ij"), Access("w", "j")), reduction="j", left=Access("h", "ji"))
        with self.assertRaises(TypeError):
            replace(y, left=Access("h", "ji"))
        transposed = replace(y, operands=(Access("h", "ji"), y.right))
        self.assertEqual(transposed.operands, (Access("h", "ji"), Access("w", "j")))
        self.assertEqual((transposed.left, transposed.right, transposed.output, transposed.reduction), (Access("h", "ji"), Access("w", "j"), Access("y", "i"), "j"))

    def test_a_statement_refuses_operands_that_are_not_accesses_and_a_function_that_is_not_callable(self):
        for output, operands, function, message in [
            (Access("C", "i"), (Access("a", "i"), "b"), add, "every operand must be an Access, not 'b'"),
            ("C", (Access("a", "i"),), add, "the output must be an Access, not 'C'"),
            (Access("C", "i"), (Access("a", "i"),), 7, "the function must be callable or None, not 7"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                Statement(output=output, operands=operands, reduction="", function=function)
        self.assertIsNone(Statement(output=Access("C", "i"), operands=(Access("a", "i"),), reduction="", function=None).function)
        with self.assertRaisesRegex(ValueError, "a statement declares at least one operand"):
            Statement(output=Access("c", ""), operands=(), reduction="", function=lambda: 7)

    def test_sources_give_one_per_operand_in_order_and_the_accumulators_only_where_implicit(self):
        # C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j] with C[i,j] listed among the operands and a function: the listed C
        # reads the previous version, the free zero at the first step, and no implicit accumulator follows it.
        p = Program(dict(i=2, j=2, k=2), [SYMMETRIZED_PRODUCT], ("C",))
        self.assertEqual(p.sources(Point("C", (0, 1, 0))),
                         (Word("A", (0, 0)), Word("B", (0, 1)), Word("B", (0, 0)), Word("A", (0, 1)), Word("C", (0, 1))))
        self.assertEqual(p.sources(Point("C", (0, 1, 1)))[-1], Point("C", (0, 1, 0)))
        # An assignment reads no accumulator: one source per operand and no more.
        assigned = Statement(output=Access("C", "ij"), operands=(Access("A", "ij"), Access("B", "ij")), reduction="", function=add)
        self.assertEqual(Program(dict(i=2, j=2), [assigned], ("C",)).sources(Point("C", (1, 0))), (Word("A", (1, 0)), Word("B", (1, 0))))
        # Without a function the n-ary multiply–accumulate reads its accumulator implicitly, after any number of operands.
        triple = Statement(output=Access("C", "i"), operands=(Access("a", "i"), Access("b", "i"), Access("d", "i")), reduction="")
        self.assertEqual(Program(dict(i=2), [triple], ("C",)).sources(Point("C", (1,))), (Word("a", (1,)), Word("b", (1,)), Word("d", (1,)), Word("C", (1,))))

    def test_words_incidence_and_edges_have_one_entry_per_component(self):
        p = Program(dict(i=2, j=2, k=2), [SYMMETRIZED_PRODUCT], ("C",))
        point = Point("C", (0, 1, 1))
        self.assertEqual(p.words(point), (Word("A", (0, 1)), Word("B", (1, 1)), Word("B", (0, 1)), Word("A", (1, 1)), Word("C", (0, 1)), Word("C", (0, 1))))
        self.assertEqual(p.incidence("C"), ((1, 0, 1), (0, 1, 1), (1, 0, 1), (0, 1, 1), (1, 1, 0), (1, 1, 0)))
        # One dependence edge per read: the four reading components, and the listed C, whose self-edge is the
        # accumulator's. An assignment that reads no accumulator gets no self-edge.
        self.assertEqual(set(p.array_edges()), {
            (Access("A", "ik"), "C"), (Access("B", "kj"), "C"), (Access("B", "ik"), "C"), (Access("A", "kj"), "C"), (Access("C", "ij"), "C"),
        })
        assigned = Program(dict(i=2, j=2), [Statement(output=Access("C", "ij"), operands=(Access("A", "ij"), Access("B", "ji")), reduction="", function=add)], ("C",))
        self.assertEqual(set(assigned.array_edges()), {(Access("A", "ij"), "C"), (Access("B", "ji"), "C")})
        self.assertEqual(assigned.incidence("C"), ((1, 1), (1, 1), (1, 1)))

    def test_the_update_with_the_most_words_is_over_the_distinct_words_of_all_components(self):
        triple = Statement(output=Access("C", "i"), operands=(Access("a", "i"), Access("b", "i"), Access("d", "i")), reduction="")
        point, words = Program(dict(i=3), [triple], ("C",)).update_with_most_words("C")
        self.assertEqual((point, words), (Point("C", (0,)), (Word("a", (0,)), Word("b", (0,)), Word("d", (0,)), Word("C", (0,)))))
        # Two operands of each array: the update holds most when A[i,k] and A[k,j] differ and B[i,k] and B[k,j]
        # differ, which any point with k differing from i and j gives; the first in loop order is (0, 0, 1).
        p = Program(dict(i=2, j=2, k=2), [SYMMETRIZED_PRODUCT], ("C",))
        self.assertEqual(p.update_with_most_words("C"),
                         (Point("C", (0, 0, 1)), (Word("A", (0, 1)), Word("B", (1, 0)), Word("B", (0, 1)), Word("A", (1, 0)), Word("C", (0, 0)))))
        self.assertEqual(max(len(set(p.words(q))) for q in p.points("C")), 5)

    def test_an_output_listed_among_the_operands_is_no_forward_read_and_its_own_reads_wait_for_nothing(self):
        # The listed output reads the statement's own previous version, so it needs no preceding producer; updated
        # in place, its first step reads the input value, and the statement's own reads of its output are no reads
        # its updates wait for: an update waits for the reads of the statements declared before it.
        fresh = Program(dict(i=2, j=2, k=2), [SYMMETRIZED_PRODUCT], ("C",))
        self.assertEqual((fresh.inputs, fresh.compulsory, fresh.uses_of(Word("C", (0, 0)))), (("A", "B"), 12, 2))
        in_place = Program(dict(i=2, j=2, k=2), [SYMMETRIZED_PRODUCT], ("C",), in_place=("C",))
        self.assertEqual((in_place.inputs, in_place.compulsory, dict(in_place.readers_of(Word("C", (0, 0))))), (("A", "B", "C"), 16, {"C": 2}))
        self.assertEqual([reader for reader in in_place.readers_of(Word("C", (0, 0))) if in_place.precedes(reader, "C")], [])
        self.assertEqual(in_place.sources(Point("C", (0, 1, 0)))[-1], Word("C", (0, 1)))

    def test_a_statement_that_reads_its_own_output_through_another_access_is_refused_where_a_reader_precedes_the_addresss_first_update(self):
        # A statement that reads its own output array through another access, a shape like LU's update, names the update that produced
        # the version at each read. A read is refused exactly where some reader precedes the first update of the address it reads, fresh
        # or updated in place, and the refusal names the two in the output's axes, a question mark standing for an axis the read leaves
        # free: over the square, in the loop order i, j, k, the read A[i,k] at (i, j, k) reads the address the output names (i, k), whose
        # first update is (i, k, 0), after the reader wherever j < k, so a reader at (i, ?, j) precedes the first update (i, j, 0).
        # Over LU's own domain, k < i and k < j in the nest k, i, j, every reader follows its address's first update, and the declaration
        # is accepted in place; fresh, the first row and column are addresses no update writes, refused as such.
        update = Statement(output=Access("A", "ij"), operands=(Access("A", "ij"), Access("A", "ik"), Access("A", "kj")), reduction="k",
                           function=lambda previous, left, right: previous - left * right)
        for in_place in ((), ("A",)):
            with self.assertRaisesRegex(ValueError, r"A reads A through A\[i,k\] before its producer: in the loop order ijk a reader at \(i, \?, j\) "
                                                    r"can come before the first update \(i, j, 0\) of the address it reads, which the statement writes later"):
                Program(dict(i=2, j=2, k=2), [update], ("A",), in_place=in_place)
        nest = replace(update, order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")})
        self.assertEqual(Program(dict(i=2, j=2, k=2), [nest], ("A",), in_place=("A",)).same_statement_reads("A"), (Access("A", "ik"), Access("A", "kj")))
        with self.assertRaisesRegex(ValueError, r"no update of A writes A\[0,0\]"):
            Program(dict(i=2, j=2, k=2), [nest], ("A",))


class SameStatementReadTests(unittest.TestCase):
    def test_a_read_of_the_statements_own_array_names_the_update_that_produced_the_version_at_its_position(self):
        # The paper's Example 1 at N = 5, T = 3 has the points (1,1), (1,2), (1,3), (2,2), as its nest gives them, and each
        # read of A names the update (t-1, i-1), (t-1, i) or (t-1, i+1), the input word at t = 1 and along the boundary,
        # where no update precedes. LU's update at N = 5, in the nest k, i, j: the read of A[i,k] at (k, i, j) names
        # (k-1, i, k) for k >= 1 and the input word for k = 0, and the read of A[k,j] names (k-1, k, j). Cholesky's reads
        # A[k,j] in the upper triangle, which no update writes, at its input value at every point.
        p = example_one(5, 3)
        self.assertEqual([q.indices for q in p.points("A")], [(1, 1), (1, 2), (1, 3), (2, 2)])
        self.assertEqual(p.sources(Point("A", (2, 2))), (Point("A", (1, 1)), Point("A", (1, 2)), Point("A", (1, 3)), Word("B", (2,))))
        self.assertEqual(p.sources(Point("A", (1, 3))), (Word("A", (2, 1)), Word("A", (3, 1)), Word("A", (4, 1)), Word("B", (3,))))
        self.assertEqual(p.same_statement_reads("A"), (Access("A", "it", offsets=(-1, 0)), Access("A", "it"), Access("A", "it", offsets=(1, 0))))
        p = lu(5)
        self.assertEqual([p.sources(q) for q in (Point("A", (0, 1, 2)), Point("A", (1, 2, 3)), Point("A", (3, 4, 4)))], [
            (Word("A", (1, 2)), Word("A", (1, 0)), Word("A", (0, 2))),
            (Point("A", (0, 2, 3)), Point("A", (0, 2, 1)), Point("A", (0, 1, 3))),
            (Point("A", (2, 4, 4)), Point("A", (2, 4, 3)), Point("A", (2, 3, 4)))])
        p = right_looking_cholesky(5)
        self.assertEqual((len(list(p.points("A"))), p.sources(Point("A", (1, 3, 2)))), (20, (Point("A", (0, 3, 2)), Point("A", (0, 3, 1)), Word("A", (1, 2)))))

    def test_a_read_whose_first_reader_precedes_its_addresss_first_update_is_refused_naming_the_two(self):
        # The control: a stencil reading A[i,t+2] while it writes A[i,t+1]. The address A[i,t+1] has its first update at (t, i) and a
        # reader at (t-1, i), before it, so the declaration is refused, fresh or in place, naming the two; the reads A[i-1,t] and
        # A[i+1,t] name addresses whose first update is at (t-1, i-1) and (t-1, i+1) and are accepted. A read mapping another axis,
        # A[j,i] written at A[i,j], is refused exactly where a reader precedes its address's first update (j, i, 0): over the square
        # the reader (j, i, k) precedes it wherever i < j, refused; over j > i it reads the lower triangle, which no update writes,
        # and is accepted with the input at every point, where the inherited check, comparing the output's axes alone, refused it; over
        # j < i it reads the upper triangle, as before; on the diagonal the reader is the address's update and sees the previous step.
        def stencil(read, in_place):
            step = Statement(output=Access("A", "it", offsets=(0, 1)), operands=(read, Access("B", "i")), reduction="",
                             function=stencil_average, order="ti", bounds={"t": (1, "T"), "i": ("t", "I-t")})
            return Program({"i": 5, "t": 3}, [step], ("A",), in_place=in_place, shapes={"A": (5, 5)})

        for in_place in ((), ("A",)):
            with self.assertRaisesRegex(ValueError, r"A reads A through A\[i,t\+2\] before its producer: in the loop order ti a reader at \(t-1, i\) "
                                                    r"can come before the first update \(t, i\) of the address it reads, which the statement writes later"):
                stencil(Access("A", "it", offsets=(0, 2)), in_place)
        self.assertEqual([sum(1 for _ in stencil(Access("A", "it", offsets=shift), ("A",)).points("A")) for shift in ((-1, 0), (1, 0))], [4, 4])

        def transposed(bounds):
            update = Statement(output=Access("A", "ij"), operands=(Access("A", "ij"), Access("A", "ji"), Access("b", "k")), reduction="k",
                               function=lambda previous, other, scalar: previous + other * scalar, order="ijk", bounds=bounds)
            return Program({"i": 3, "j": 3, "k": 2}, [update], ("A",), in_place=("A",))

        with self.assertRaisesRegex(ValueError, r"A reads A through A\[j,i\] before its producer: in the loop order ijk a reader at \(j, i, \?\) "
                                                r"can come before the first update \(i, j, 0\) of the address it reads"):
            transposed({})
        # Over j > i the read A[j,i] lies below the diagonal, which no update writes, and sees the input at every point.
        above = transposed({"j": ("i+1", "J")})
        self.assertEqual([(q.indices, above.sources(q)[1]) for q in above.points("A")][:2], [((0, 1, 0), Word("A", (1, 0))), ((0, 1, 1), Word("A", (1, 0)))])
        # Over j < i it lies above the diagonal, likewise unwritten.
        below = transposed({"j": (0, "i")})
        self.assertEqual([(q.indices, below.sources(q)[1]) for q in below.points("A")][:3],
                         [((1, 0, 0), Word("A", (0, 1))), ((1, 0, 1), Word("A", (0, 1))), ((2, 0, 0), Word("A", (0, 2)))])
        diagonal = transposed({"j": ("i", "i+1")})
        self.assertEqual([diagonal.sources(q)[1] for q in diagonal.points("A")][:2], [Word("A", (0, 0)), Point("A", (0, 0, 0))])

    def test_a_reader_before_its_addresss_only_update_is_refused_where_the_output_axes_alone_settle_nothing(self):
        # s[i] -= s[i-1]·b in the loop order j, i, with i from 2-j at the extents i: 3, j: 2, has the points (0, 2), (1, 1), (1, 2). The
        # read of s[1] at (0, 2) has its only update at (1, 1), after it, and the declaration is refused, naming a reader (j, i+1) and
        # the first update (-i+2, i) of the address i; by enumeration the first forward reader is (0, 2) with the update (1, 1). The
        # inherited check compared the output's axes alone, found i-1 before i, and accepted the declaration, `sources` then naming the
        # input at a reader whose address the statement writes later.
        step = Statement(output=Access("s", "i"), operands=(Access("s", "i"), Access("s", "i", offsets=(-1,)), Access("b", "")), reduction="j",
                         function=lambda previous, other, scalar: previous + other * scalar, order="ji", bounds={"i": ("2-j", "I")})
        self.assertEqual(forward_reader("ji", {"i": 3, "j": 2}, {"i": ("2-j", "I")}, step.output, step.operands[1]), ((0, 2), (1, 1)))
        for in_place in ((), ("s",)):
            with self.assertRaisesRegex(ValueError, r"s reads s through s\[i-1\] before its producer: in the loop order ji a reader at \(\?, i\+1\) "
                                                    r"can come before the first update \(-i\+2, i\) of the address it reads"):
                Program({"i": 3, "j": 2}, [step], ("s",), in_place=in_place, shapes={"s": (3,)})

    def test_a_read_whose_chain_spans_its_reader_and_one_selecting_the_address_its_update_writes_are_accepted(self):
        # s[i+1] -= s[i]·b over j and k in the nest k, i, j: the chain of s[1] is (k, 0, j) for every k and j, and the readers are (k, 1, j).
        # At (0, 1, j) two updates of s[1] precede the reader, (0, 0, 0) and (0, 0, 1), and two follow it, at k = 1: the read names the
        # last before it, (0, 0, 1), and at (1, 1, j) it names (1, 0, 1). A read selecting the address its own update writes over a chain
        # of several steps, s[i-1,j] -= s[j,i-1]·b over k with i fixed at 2: at (2, 1, 0) the reader is the address's first update and
        # reads version 0, as a listed output does at its first step; at (2, 1, k) it reads the step before. Both are accepted.
        spanning = Statement(output=Access("s", "i", offsets=(1,)), operands=(Access("s", "i", offsets=(1,)), Access("s", "i"), Access("b", "")), reduction="jk",
                             order="kij", function=lambda previous, other, scalar: previous + other * scalar)
        p = Program({"i": 3, "j": 2, "k": 2}, [spanning], ("s",), in_place=("s",), shapes={"s": (4,)})
        self.assertEqual([(q.indices, p.sources(q)[1]) for q in p.points("s") if q.indices[1:] == (1, 0)],
                         [((0, 1, 0), Point("s", (0, 0, 1))), ((1, 1, 0), Point("s", (1, 0, 1)))])
        self.assertIsNone(forward_reader("kij", {"i": 3, "j": 2, "k": 2}, {}, spanning.output, spanning.operands[1]))
        own = Statement(output=Access("s", "ij", offsets=(-1, 0)), operands=(Access("s", "ij", offsets=(-1, 0)), Access("s", "ji", offsets=(0, -1)), Access("b", "")),
                        reduction="k", order="ijk", function=lambda previous, other, scalar: previous + other * scalar, bounds={"i": ("2", "4")})
        p = Program({"i": 3, "j": 2, "k": 4}, [own], ("s",), in_place=("s",), shapes={"s": (5, 5)})
        self.assertEqual([(q.indices, p.sources(q)[1]) for q in p.points("s") if q.indices[:2] == (2, 1)],
                         [((2, 1, 0), Word("s", (1, 1))), ((2, 1, 1), Point("s", (2, 1, 0))), ((2, 1, 2), Point("s", (2, 1, 1))), ((2, 1, 3), Point("s", (2, 1, 2)))])
        self.assertIsNone(forward_reader("ijk", {"i": 3, "j": 2, "k": 4}, {"i": ("2", "4")}, own.output, own.operands[1]))

    def test_a_read_whose_bounds_cannot_be_ordered_against_its_addresss_first_update_is_refused_naming_them(self):
        # s[j+1] -= s[j]·b over i and k in the nest k, i, j with j from 0 to -k+i+5: forty points and, by enumeration, no reader before
        # its address's first update. Placing that first update against the read needs a projection a condition of which, -s0-2k+9 >= 0,
        # names the address's coordinate and k with a coefficient other than one on k, which no bound on one axis orders; the refusal
        # names the read and quotes the bounds, where a count inside the inherited check raised NoFormula naming the domain's rule.
        step = Statement(output=Access("s", "j", offsets=(1,)), operands=(Access("s", "j", offsets=(1,)), Access("s", "j"), Access("b", "")), reduction="ik", order="kij",
                         function=lambda previous, other, scalar: previous + other * scalar,
                         bounds={"i": ("-1", "-k+5"), "j": ("0", "-k+i+5"), "k": ("-1", "5")})
        extents = {"i": 3, "j": 4, "k": 4}
        self.assertEqual((len(nest_points("kij", extents, {"i": ("-1", "-k+5"), "j": ("0", "-k+i+5"), "k": ("-1", "5")})),
                          forward_reader("kij", extents, {"i": ("-1", "-k+5"), "j": ("0", "-k+i+5"), "k": ("-1", "5")}, step.output, step.operands[1])), (40, None))
        with self.assertRaisesRegex(ValueError, r"s reads s through s\[j\], and the bounds of s cannot be ordered to place the first reader of the address it "
                                                r"reads against the address's first update: cannot project s onto its selected axes: -s0-2k\+9 >= 0 holds at some points of the "
                                                r"bounding box and fails at others, and is no bound on one axis; a same-statement read's first reader must not precede the address's first update"):
            Program(extents, [step], ("s",), in_place=("s",), shapes={"s": (6,)})

    def test_an_unwritten_address_of_an_output_updated_in_place_keeps_its_input_value_and_a_fresh_output_needs_every_address_written(self):
        # Example 1 updated in place: A's column 0, column 1 and the rows outside the window are addresses no update writes;
        # they keep their input value, remain outputs and are never stored, and the floor reads the addresses a read names
        # before any update writes them, A[0..4,1] and B[1..3], and stores the four written ones: twelve. The same
        # declaration fresh is refused: A[0,0] is the first address no update writes, walked in index order.
        p = example_one(5, 3)
        self.assertEqual((p.written("A"), p.compulsory, p.updates_in_place("A")), ((range(1, 4), range(2, 4)), 12, True))
        with self.assertRaisesRegex(ValueError, r"no update of A writes A\[0,0\]: no point of the ruled domain selects it through A\[i,t\+1\]"):
            Program({"i": 5, "t": 3}, [p.statements["A"]], ("A",), shapes={"A": (5, 4)})

    def test_the_floor_of_each_control_is_a_walk_of_its_updates_tracking_each_addresss_version(self):
        # The floor's rule walked over the updates in loop order: an input address a read finds at version 0 is charged one read,
        # and each address of a final output that an update writes one store. A statement reading its own array through another
        # access is charged as any read is, by the version it finds. At N = 5 LU reads twenty-four addresses at version 0, the
        # first row and column through its other accesses and each written one at its first step, and stores sixteen: forty;
        # Cholesky reads twenty-four and stores ten: thirty-four; Example 1 reads eight and stores four: twelve.
        for p, charged in ((lu(5), (24, 16)), (right_looking_cholesky(5), (24, 10)), (example_one(5, 3), (8, 4))):
            with self.subTest(statements=tuple(p.statements)):
                self.assertEqual((p.compulsory, p.enumerated_images), (sum(charged), ()))
                self.assertEqual([sum(counts.values()) for counts in p._compulsory_addresses()], list(charged))
                self.assertEqual(floor_by_walk(p), p.compulsory)

    def test_the_floor_charges_the_address_an_assigning_update_reads_through_another_access_as_it_writes_it(self):
        # A[i,j] = A[j,i] + 1 over j <= i, in place on the input A of four by four: below the diagonal the read sees the input,
        # on the diagonal the address the update itself writes, at version 0. The floor is the walk of the updates, ten
        # addresses read at version 0 and ten stored, twenty, which the statement order attains; the reads no update writes
        # alone gave sixteen. No image carries the diagonal, so the array's addresses are visited and the visit is said. A
        # shifted read that never selects the written address is settled at once and nothing is visited.
        transposed = Statement(output=Access("A", "ij"), operands=(Access("A", "ji"),), reduction="", function=lambda a: a + 1, order="ij",
                               bounds={"j": (0, "i+1")})
        p = Program({"i": 4, "j": 4}, [transposed], ("A",), in_place=("A",))
        self.assertEqual((p.compulsory, floor_by_walk(p), p.enumerated_images),
                         (20, 20, (("A", Access("A", "ji")), ("A", Access("A", "ij")))))
        self.assertEqual(replay(p, {"A": [[1] * 4] * 4}, p.total_words, trace_in_statement_order(p)).traffic, 20)
        shifted = Program({"i": 4, "j": 4}, [replace(transposed, operands=(Access("A", "ij", offsets=(-1, 0)),), bounds={"i": (1, "I")})],
                          ("A",), in_place=("A",))
        self.assertEqual((shifted.compulsory, floor_by_walk(shifted), shifted.enumerated_images), (16, 16, ()))

    def test_on_random_declarations_a_read_is_refused_exactly_where_a_reader_precedes_its_addresss_first_update(self):
        # A census over random non-empty tiny declarations that read their own array through another access, half accumulating and half
        # assigning, each enumerated before it is constructed: a forward reader is a point reading, through the other access, an address
        # whose first update follows it. The construction refuses the read exactly where the enumeration finds a forward reader, in both
        # directions, and never blames the read where it finds none; a declaration refused for another reason, here bounds the
        # construction's own count cannot order, is skipped, and one refused because the read's check cannot order its bounds is counted
        # apart. On every accepted
        # declaration each read names what the enumeration says, the last update before the reader or the input word where none precedes
        # it; every source that is an update precedes its reader in the declared loop order; the floor equals the walk of the updates,
        # whether the statement accumulates or assigns, and the statement order replays at it. The declarations whose chains span before
        # and after a reader, and those whose floor visits the array's addresses for the address an assigning update reads as it writes
        # it, are counted, so that both are shown to be exercised.
        random = Random(37)
        accepted = forward = unorderable = skipped = spanning = visited = 0
        while accepted + forward < 600:
            assign = random.random() < 0.5
            statement, extents, read, order, bounds, shape = own_array_declaration(random, assign)
            points = nest_points(order, extents, bounds)
            if not points:
                continue  # An empty nest reads nothing.
            expected = forward_reader(order, extents, bounds, statement.output, read)
            try:
                p = Program(extents, [statement], ("s",), in_place=("s",), shapes={"s": shape})
            except ValueError as refused:
                message = str(refused)
                if "same-statement read" not in message:
                    skipped += 1  # The construction's own count cannot order the bounds: refused by name before the read is checked.
                elif "cannot" in message:
                    unorderable += 1
                else:
                    forward += 1
                    self.assertIsNotNone(expected, (order, extents, bounds, read, statement))  # No refusal without a forward reader.
                continue
            self.assertIsNone(expected, (order, extents, bounds, read, statement))  # No forward reader is accepted.
            accepted += 1
            self.assertEqual(p.same_statement_reads("s"), (read,))
            output = statement.output
            chains = False
            for q in p.points("s"):
                coordinates = dict(zip(order, q.indices, strict=True))
                address = selected(read.axes, read.offsets, coordinates)
                with self.subTest(output=output, read=read, order=order, extents=extents, bounds=bounds, point=q.indices):
                    sources = p.sources(q)
                    self.assertEqual(sources[0 if assign else 1], producing_update(order, points, output, address, q.indices) or Word("s", address))
                    for source in sources:
                        if isinstance(source, Point):
                            self.assertLess(in_loop_order(p, source), in_loop_order(p, q))
                    written = [position for position, c in enumerate(points) if selected(output.axes, output.offsets, dict(zip(order, c))) == address]
                    chains |= any(position < points.index(q.indices) for position in written) and any(position > points.index(q.indices) for position in written)
            spanning += chains
            self.assertEqual(p.compulsory, floor_by_walk(p))
            visited += bool(p.enumerated_images)
            self.assertGreaterEqual(replay(p, None, p.total_words, trace_in_statement_order(p)).traffic, p.compulsory)
        self.assertGreater(accepted, 0)
        self.assertGreater(forward, 0)
        self.assertGreater(spanning, 10)
        self.assertGreater(visited, 10)

    def test_each_control_constructs_under_a_second_at_a_thousand_with_its_work_in_closed_form(self):
        # Each control at a thousand constructs beside TRMM at its own extent, and its work is the closed form of its nest. Measured:
        # construction 25 ms for TRMM at a thousand by a thousand, 34 for LU, 71 for Cholesky and 17 for Example 1 at a thousand by
        # five hundred. The bound of a second leaves more than ten times.
        for build, extents, work in ((lu, (1000,), 1000 * 999 * 1999 // 6), (right_looking_cholesky, (1000,), (1000**3 - 1000) // 6),
                                     (example_one, (1000, 500), (500 - 1) * (1000 - 500))):
            started = perf_counter()
            p = build(*extents)
            constructed = perf_counter() - started
            with self.subTest(statements=tuple(p.statements), extents=p.extents):
                self.assertLess(constructed, 1.0)
                self.assertEqual(p.work, work)

    def test_the_first_reader_check_costs_what_the_bounds_are_worth_and_not_the_extents(self):
        # The check follows the address's first update through projections of the chain and counts readers of the fibre, so its cost is
        # the bounds' and never the extents': LU, Cholesky and Example 1 at a thousand cost what they cost at four, about one, two
        # and one milliseconds. The bound of fifty milliseconds leaves more than twenty times.
        for build, small, large in ((lu, (4,), (1000,)), (right_looking_cholesky, (4,), (1000,)), (example_one, (5, 3), (1000, 500))):
            for extents in (small, large):
                p = build(*extents)
                name, statement = next(iter(p.statements.items()))
                started = perf_counter()
                p._refuse_a_reader_before_the_first_update(name, statement, p._rules[name], p.tensors[name].shape)
                taken = perf_counter() - started
                with self.subTest(statements=(name,), extents=p.extents):
                    self.assertLess(taken, 0.05)

def in_loop_order(program, point):
    """Read an update's coordinates in its statement's loop order, so two updates compare as tuples of them."""
    return tuple(point.indices[program.axes[point.statement].index(axis)] for axis in program.loop_order(point.statement))


def shifted_sum(previous, left, right):
    """Add two neighbours to the previous value, as the function of a stencil-like statement."""
    return previous + left + right


def double(x):
    """Double a value, as the function of a statement that copies an array."""
    return 2 * x


class AddressUseTests(unittest.TestCase):
    def test_uses_and_readers_are_counted_per_address_over_every_statement(self):
        # The filter O[i] = k0·I[i] + k1·I[i+1] over i < 3 reads I of four words: I[0] and I[3] at one point each and
        # I[1] and I[2] at two, and each tap at all three. One count per tensor, a volume over a size, gave 6 // 4 = 1
        # for I, wrong at every address. Per address the count is exact without a visit: each dimension contributes
        # the number of axis values whose coordinate plus offset is the address's index, one or none, multiplied by
        # the extents of the axes the access leaves free.
        p = fixed_tap_filter(4)
        self.assertEqual([p.uses_of(Word("I", (i,))) for i in range(4)], [1, 2, 2, 1])
        self.assertEqual([dict(p.readers_of(Word("I", (i,)))) for i in range(4)], [{"O": 1}, {"O": 2}, {"O": 2}, {"O": 1}])
        self.assertEqual((p.uses_of(Word("k0", ())), dict(p.readers_of(Word("k1", ())))), (3, {"O": 3}))
        # A GEMM reads A[i,k] at every j, two for B[k,j] at every i, and its accumulator through no operand slot.
        g = gemm(2, 3, 5)
        self.assertEqual((g.uses_of(Word("A", (1, 4))), dict(g.readers_of(Word("B", (4, 2))))), (3, {"C": 2}))
        self.assertEqual((g.uses_of(Word("C", (0, 0))), dict(g.readers_of(Word("C", (0, 0))))), (0, {}))
        # The uniform count stays for a tensor no access offsets and is absent for one some access offsets.
        self.assertEqual((p.uses_per_word["k0"], "I" in p.uses_per_word), (3, False))
        with self.assertRaisesRegex(ValueError, "out-of-range word"):
            p.uses_of(Word("I", (4,)))

    def test_uses_per_word_keeps_no_entry_for_a_tensor_a_ruled_statement_reads(self):
        # Over a ruled domain a read's uses differ from address to address: B[k,j] of TRMM is read at N-k points. The
        # per-tensor count, which promises one count at every address, is absent for such a tensor while uses_of answers
        # per address; the rectangular controls keep theirs.
        p = trmm(3, 2)
        self.assertEqual(("A" in p.uses_per_word, "B" in p.uses_per_word), (False, False))
        self.assertEqual([p.uses_of(Word("B", (k, 0))) for k in range(3)], [3, 2, 1])
        self.assertEqual((gemm(2, 3, 5).uses_per_word["A"], gemm(2, 3, 5).uses_per_word["B"], fixed_tap_filter(4).uses_per_word["k0"]), (3, 2, 3))

    def test_the_reads_of_an_address_through_two_statements_are_summed_per_reader(self):
        # I[k] = 2·a[k] over k < 3, then O[i] = I[i] + I[i+1] over i < 2 with I of three words: O reads I[1] at both
        # of its points and I[0] and I[2] at one each, and I's own statement reads none of I.
        maker = Statement(output=Access("I", "k"), operands=(Access("a", "k"),), reduction="", function=double)
        tap = Statement(output=Access("O", "i"), operands=(Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="", function=add)
        p = Program({"k": 3, "i": 2}, [maker, tap], ("O",), shapes={"I": (3,)})
        self.assertEqual([(p.uses_of(Word("I", (i,))), dict(p.readers_of(Word("I", (i,))))) for i in range(3)],
                         [(1, {"O": 1}), (2, {"O": 2}), (1, {"O": 1})])
        self.assertEqual(dict(p.readers_of(Word("a", (0,)))), {"I": 1})
        # Statement order is the canonical order: a statement precedes another when declared before it.
        self.assertEqual([(p.precedes("I", "O"), p.precedes("O", "I"), p.precedes("I", "I"))], [(True, False, False)])
        with self.assertRaisesRegex(ValueError, "unknown statement 'a'"):
            p.precedes("a", "O")


class OffsetTests(unittest.TestCase):
    def test_an_access_adds_one_offset_per_tensor_dimension_to_the_selected_coordinate(self):
        # The default is no offset, spelled zero on every dimension; an access with zero offsets is the access every
        # declaration uses, and compares equal to one. The repr leaves zero offsets out and spells the others.
        self.assertEqual(Access("A", "it").offsets, (0, 0))
        self.assertEqual(Access("A", "it", offsets=(0, 0)), Access("A", "it"))
        self.assertEqual(hash(Access("A", "it", offsets=(0, 0))), hash(Access("A", "it")))
        shifted = Access("A", "it", offsets=(-1, 1))
        self.assertEqual(shifted.coordinates(indices=(2, 3), axes="it"), (1, 4))
        self.assertEqual(Access("A", "ti", offsets=(1, -1)).coordinates(indices=(2, 3), axes="it"), (4, 1))
        self.assertEqual(repr(Access("A", "ij")), "Access(name='A', axes='ij')")
        self.assertEqual(repr(shifted), "Access(name='A', axes='it', offsets=(-1, 1))")
        self.assertEqual(Access("s", "").offsets, ())

    def test_an_offset_that_is_not_integral_or_has_the_wrong_arity_is_refused_naming_the_rule(self):
        for axes, offsets in (("it", (1,)), ("it", (0, 1, 0)), ("it", (0, 0.5)), ("it", (0, True)), ("i", ("1",)), ("", (0,)), ("i", None)):
            with self.subTest(axes=axes, offsets=offsets), self.assertRaisesRegex(ValueError, "one integer offset per tensor dimension"):
                Access("A", axes, offsets=offsets)

    def test_an_access_tells_whether_any_of_its_offsets_is_nonzero(self):
        # One property decides whether an access shifts its array: no offsets is spelled as zeros and shifts nothing.
        self.assertFalse(Access("A", "it").has_offsets)
        self.assertFalse(Access("A", "it", offsets=(0, 0)).has_offsets)
        self.assertTrue(Access("I", "i", offsets=(1,)).has_offsets)
        self.assertTrue(Access("A", "it", offsets=(0, -1)).has_offsets)

    def test_the_shape_of_an_array_some_access_offsets_is_stated_once_by_the_caller_and_every_access_fits_it(self):
        # C[i,j] = (A[i] + A[i+1])·(B[j] + B[j+1]) over i < 2 and j < 3: A and B are read one past the extent of i and
        # j, so their shapes are stated as one more, and the update at (1, 2) reads A[1], A[2], B[2] and B[3].
        st1 = Statement(output=Access("C", "ij"), operands=(Access("A", "i"), Access("A", "i", offsets=(1,)), Access("B", "j"), Access("B", "j", offsets=(1,))),
                        reduction="", function=lambda a0, a1, b0, b1: (a0 + a1) * (b0 + b1))
        p = Program({"i": 2, "j": 3}, [st1], ("C",), shapes={"A": (3,), "B": (4,)})
        self.assertEqual((p.tensors["A"].shape, p.tensors["B"].shape, p.tensors["C"].shape), ((3,), (4,), (2, 3)))
        self.assertEqual(p.words(Point("C", (1, 2))), (Word("A", (1,)), Word("A", (2,)), Word("B", (2,)), Word("B", (3,)), Word("C", (1, 2))))
        self.assertEqual(p.sources(Point("C", (1, 2))), (Word("A", (1,)), Word("A", (2,)), Word("B", (2,)), Word("B", (3,))))
        # The floor reads the stated shapes once: A 3, B 4 and C 6.
        self.assertEqual((p.inputs, p.compulsory, p.total_words), (("A", "B"), 13, 13))
        # A stated shape for an array no access offsets must agree with the one its axes give.
        agreeing = Program({"i": 2, "j": 3}, [st1], ("C",), shapes={"A": (3,), "B": (4,), "C": (2, 3)})
        self.assertEqual((agreeing.tensors["C"].shape, agreeing.same_as(p)), ((2, 3), True))  # A stated shape that agrees with the axes changes no shape.

    def test_an_access_that_leaves_its_array_at_any_point_of_the_domain_is_refused_naming_the_access(self):
        # The paper's stencil reads A[i-1,t] over a rectangle in i: at i = 0 the read is A[-1,t], outside A, so the
        # declaration is refused from the bounds of the domain alone, at any extent, naming the access.
        stencil = Statement(output=Access("C", "it"), operands=(Access("A", "it", offsets=(-1, 0)), Access("A", "it", offsets=(0, -1)), Access("B", "i")),
                            reduction="", function=shifted_sum)
        with self.assertRaisesRegex(ValueError, r"access A\[i-1,t\] leaves A: .*i = 0"):
            Program({"i": 2, "t": 2}, [stencil], ("C",), shapes={"A": (2, 3)})
        with self.assertRaisesRegex(ValueError, r"access A\[i-1,t\] leaves A"):
            Program({"i": 10**9, "t": 10**9}, [stencil], ("C",), shapes={"A": (10**9, 10**9 + 1)})
        # The filter's I[i+1] over the full extent i < N reaches I[N] at i = N - 1.
        tap = Statement(output=Access("O", "i"), operands=(Access("k", ""), Access("I", "i"), Access("k", ""), Access("I", "i", offsets=(1,))),
                        reduction="", function=lambda a, x, b, y: a * x + b * y)
        with self.assertRaisesRegex(ValueError, r"access I\[i\+1\] leaves I: .*i = 3"):
            Program({"i": 4}, [tap], ("O",), shapes={"I": (4,)})
        Program({"i": 3}, [tap], ("O",), shapes={"I": (4,)})  # Over i < N - 1 every access lands inside I.
        # Without a stated shape the array has the extents of its axes, which an offset access leaves at once.
        with self.assertRaisesRegex(ValueError, r"access A\[i\+1\] leaves A: .*state the shape of A"):
            Program({"i": 4}, [Statement(output=Access("C", "i"), operands=(Access("A", "i", offsets=(1,)),), reduction="", function=lambda a: a)], ("C",))

    def test_a_stated_shape_is_refused_unless_it_fits_the_accesses_declaring_the_array(self):
        neighbours = Statement(output=Access("C", "ij"), operands=(Access("A", "i"), Access("A", "i", offsets=(1,))), reduction="", function=add)
        for shapes, message in [
            ({"A": (2, 1)}, r"A\[i\] needs 1 dimension, but the stated shape of A is \(2, 1\)"),
            ({"A": (2,)}, r"access A\[i\+1\] leaves A"),  # Too short for the shifted read.
            ({"A": (0,)}, r"stated shapes are positive integral extents per dimension, not A: \(0,\)"),
            ({"A": (2.0,)}, r"stated shapes are positive integral extents per dimension, not A: \(2.0,\)"),
            ({"A": (2, True)}, r"stated shapes are positive integral extents per dimension, not A: \(2, True\)"),
            ({"Z": (2,)}, "shapes names 'Z', which no access declares"),
            ({"A": (3,), "C": (3, 3)}, r"stated shape \(3, 3\) of C disagrees with the shape \(2, 2\) its accesses' axes give"),  # No access offsets C.
        ]:
            with self.subTest(shapes=shapes), self.assertRaisesRegex(ValueError, message):
                Program({"i": 2, "j": 2}, [neighbours], ("C",), shapes=shapes)

    def test_producer_inverts_the_output_accesss_offsets(self):
        # O[i+1] is written at the point i, so the address O[3] is produced at i = 2 and its chain has one step.
        shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: 2 * a)
        p = Program({"i": 4}, [shifted], ("O",), shapes={"O": (5,)}, in_place=("O",))
        self.assertEqual(p.producer(Word("O", (3,))), Point("O", (2,)))
        self.assertEqual(p.words(Point("O", (2,))), (Word("I", (2,)), Word("O", (3,))))
        with self.assertRaisesRegex(ValueError, r"no update of O writes O\[0\]"):
            p.producer(Word("O", (0,)))  # Written by no update: the address keeps its input value.

    def test_a_fresh_array_has_every_address_written_by_some_update(self):
        # O[i+1] = I[i] over i < 4 with O of five words: O[0] is no point's output, so a fresh O would leave it
        # unwritten and break sources, replay and the report later; the declaration is refused, naming the address.
        # An array updated in place may have such an address: it keeps its input value, which a later reader sees.
        shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        later = Statement(output=Access("P", "j"), operands=(Access("O", "j"),), reduction="", function=lambda a: a + 1)
        with self.assertRaisesRegex(ValueError, r"no update of O writes O\[0\]: O\[i\+1\] reaches 1\.\.4 on i and the shape of O is \(5,\)"):
            Program({"i": 4}, [shifted], ("O",), shapes={"O": (5,)})
        # I[k] = 2·a[k] over k < 3 then O[i] = I[i] + I[i+1] with I of four words: I[3] is written by no update.
        maker = Statement(output=Access("I", "k"), operands=(Access("a", "k"),), reduction="", function=lambda x: 2 * x)
        tap = Statement(output=Access("O", "i"), operands=(Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="", function=lambda x, y: x + y)
        with self.assertRaisesRegex(ValueError, r"no update of I writes I\[3\]: I\[k\] reaches 0\.\.2 on k and the shape of I is \(4,\)"):
            Program({"k": 3, "i": 3}, [maker, tap], ("O",), shapes={"I": (4,)})
        p = Program({"i": 4, "j": 5}, [shifted, later], ("P", "O"), in_place=("O",), shapes={"O": (5,)})
        self.assertEqual((p.written("O"), p.written("P")), ((range(1, 5),), (range(0, 5),)))
        self.assertEqual(p.sources(Point("O", (2,))), (Word("I", (2,)),))  # An assignment reads no accumulator.
        self.assertEqual((p.sources(Point("P", (0,))), p.sources(Point("P", (1,)))), ((Word("O", (0,)),), (Point("O", (0,)),)))
        with self.assertRaisesRegex(ValueError, r"no update of O writes O\[0\]"):
            p.producer(Word("O", (0,)))

    def test_same_as_compares_the_shapes_of_the_arrays(self):
        # One statement may state two shapes for an array some access offsets, both fitting the accesses: they are
        # different declarations and same_as says so. Their floors agree, 5: the reads reach I[0..2] and the floor counts
        # the addresses read, so I[3] of the longer array is charged nothing and cannot tell the two apart. A stated
        # shape for an array no access offsets must agree with its axes' extents, so it changes nothing.
        tap = Statement(output=Access("O", "i"), operands=(Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="", function=lambda x, y: x + y)
        three = Program({"i": 2}, [tap], ("O",), shapes={"I": (3,)})
        four = Program({"i": 2}, [tap], ("O",), shapes={"I": (4,)})
        self.assertEqual((three.compulsory, four.compulsory), (5, 5))
        self.assertFalse(three.same_as(four))
        self.assertFalse(four.same_as(three))
        self.assertTrue(three.same_as(Program({"i": 2}, [tap], ("O",), shapes={"I": (3,)})))


class DomainRuleTests(unittest.TestCase):
    def test_the_points_of_each_shape_follow_its_rule_as_plain_loops_written_from_the_nest_do(self):
        # A rule bounds an axis between affine functions of the loops around it and the extents; the points are those of
        # the nest itself, in loop order, and each plain loop here is that nest. A ruled domain may be empty at some
        # outer coordinates, where the inner range is empty: the short inner domain has none at i < 3, Example 1's window
        # closes at t >= N/2 and the triangular sum's diagonal is its last inner value.
        m, n, w = 4, 3, 2
        for name, p, loops in [
            ("C", Program({"i": m, "j": n, "k": m}, [TRMM], ("C",)),
             [Point("C", (i, j, k)) for i in range(m) for j in range(n) for k in range(i + 1)]),
            ("s", Program({"i": n, "j": n}, [TRIANGULAR_SUM], ("s",)), [Point("s", (i, j)) for i in range(n) for j in range(i + 1)]),
            ("s", Program({"i": n, "j": n, "w": w}, [UNEVEN_SPLIT], ("s",)), [Point("s", (i, j)) for i in range(n) for j in range(min(i + w, n))]),
            ("s", Program({"i": n, "j": n}, [SHORT_INNER], ("s",), in_place=("s",)), [Point("s", (i, j)) for i in range(n) for j in range(i - 2)]),
            ("O", three_tap_window(n), [Point("O", (i,)) for i in range(1, n - 1)]),
            ("u", Program({"i": n, "j": n, "k": n}, [TRAILING_SQUARE_SUM], ("u",)),
             [Point("u", (k, i, j)) for k in range(n) for i in range(k + 1, n) for j in range(k + 1, n)]),
            ("A", example_one(6, 3), [Point("A", (t, i)) for t in range(1, 3) for i in range(t, 6 - t)]),  # 2T <= N: the window never closes.
            ("A", example_one(6, 5), [Point("A", (t, i)) for t in range(1, 5) for i in range(t, 6 - t)]),  # 2T > N: it closes at t = 3.
        ]:
            with self.subTest(statement=name, bounds=p.statements[name].bounds):
                self.assertEqual(list(p.points(name)), loops)
                for point in p.points(name):
                    self.assertEqual(len(p.words(point)), len(p.statements[name].accesses))

    def test_points_are_lazy_so_the_first_point_of_a_large_ruled_domain_arrives_without_enumerating_it(self):
        # A generator yields each point as it is asked for: the first points of a triangular product of a thousand rows
        # come at once, where enumerating the domain would take half a billion steps. The first point is the first in
        # loop order that satisfies the rules, so a domain empty at its first outer coordinates starts later. Measured at
        # a tenth of a millisecond; the bound of a second leaves four orders, enumerating taking minutes.
        p = Program({"i": 1000, "j": 3, "k": 1000}, [TRMM], ("C",))
        started = perf_counter()
        self.assertEqual(next(p.points("C")), Point("C", (0, 0, 0)))
        self.assertEqual([q.indices for q in islice(p.points("C"), 4)], [(0, 0, 0), (0, 1, 0), (0, 2, 0), (1, 0, 0)])
        self.assertLess(perf_counter() - started, 1.0)
        q = Program({"i": 1000, "j": 1000, "k": 1000}, [TRAILING_SQUARE_SUM], ("u",))
        self.assertEqual([point.indices for point in islice(q.points("u"), 3)], [(0, 1, 1), (0, 1, 2), (0, 1, 3)])
        self.assertEqual(next(Program({"i": 1000, "j": 1000}, [Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ij", bounds={"j": ("i+1", "J")})], ("s",)).points("s")),
                         Point("s", (0, 1)))

    def test_an_explicit_traversal_lists_the_bounding_box_lazily_and_keeps_the_points_inside_the_domain(self):
        p = Program({"i": 3, "j": 2, "k": 3}, [TRMM], ("C",))
        self.assertEqual(list(p.points("C", traversal="kij")), [Point("C", (i, j, k)) for k in range(3) for i in range(3) for j in range(2) if k <= i])
        with self.assertRaisesRegex(ValueError, "expected a permutation of ijk"):
            list(p.points("C", traversal="ik"))

    def test_words_refuses_a_point_outside_the_rule_or_the_extents_by_the_out_of_domain_message(self):
        p = Program({"i": 3, "j": 2, "k": 3}, [TRMM], ("C",))
        self.assertEqual(p.words(Point("C", (2, 1, 2))), (Word("A", (2, 2)), Word("B", (2, 1)), Word("C", (2, 1))))
        for point in (Point("C", (1, 0, 2)), Point("C", (3, 0, 0)), Point("C", (0, 0, -1))):  # Outside the rule, then the extents.
            with self.subTest(point=point), self.assertRaisesRegex(ValueError, f"out-of-domain update: {re.escape(str(point))}"):
                p.words(point)

    def test_each_way_a_rule_can_be_malformed_is_refused_naming_the_rule(self):
        # One declaration per rule: the message names what was written and the rule it breaks.
        product = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
        extents = {"i": 2, "j": 2, "k": 2}
        for bounds, message in [
            ({"k": (0, "2*i")}, r"a bound carries no coefficient: '2\*i', the upper bound of k in C, puts the number 2 on i"),
            ({"k": (0, "2i")}, r"a bound carries no coefficient: '2i', the upper bound of k in C, puts the number 2 on i"),
            ({"k": (0, "2*i+1")}, r"a bound carries no coefficient: '2\*i\+1', the upper bound of k in C, puts the number 2 on i\+1"),
            ({"k": (0, "i + 1")}, r"a bound admits no whitespace: 'i \+ 1', the upper bound of k in C"),
            ({"k": (0, "i*1")}, r"a bound joins its terms with \+ or - and admits no other character: 'i\*1', the upper bound of k in C"),
            ({"k": (0, "i+²")}, r"admits no other character: 'i\+²'"),
            ({"k": (0, "i+")}, r"a term follows each \+ or - in a bound: 'i\+', the upper bound of k in C"),
            ({"k": (0, "")}, r"a bound is a sum of terms joined by \+ or -, not the empty string: the upper bound of k in C"),
            ({"k": ("k", "K")}, r"not a loop nest: 'k', the lower bound of k in C, names k, the bounded axis itself"),
            ({"i": ("j", "I")}, r"not a loop nest: 'j', the lower bound of i in C, names j, an axis inner to i in the loop order ijk"),
            ({"j": (0, "i+k-1")}, r"not a loop nest: 'i\+k-1', the upper bound of j in C, names k, an axis inner to j in the loop order ijk"),
            ({"j": (0, "i+w")}, r"'i\+w', the upper bound of j in C, names 'w', which is no axis of C: an extent is spelled in uppercase"),
            ({"j": (0, "i+Q")}, r"'i\+Q', the upper bound of j in C, names the extent Q, which the program does not bind"),
            ({"x": (0, 1)}, r"bounds names 'x', which is no axis of C: its axes are ijk"),
            ({"k": (0,)}, r"a rule gives k a lower and an upper bound, half-open, as k: \(lower, upper\), not k: \(0,\)"),
            ({"k": (None, 1)}, r"a bound is an integer or a string of terms joined by \+ or -, not None: the lower bound of k in C"),
            ({"k": (0.0, 1)}, r"a bound is an integer or a string of terms joined by \+ or -, not 0.0: the lower bound of k in C"),
            ({"k": (True, 1)}, r"a bound is an integer or a string of terms joined by \+ or -, not True: the lower bound of k in C"),
        ]:
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, message):
                Program(dict(extents, w=2), [replace(product, bounds=bounds)], ("C",))
        for order, message in [
            ("iik", r"the loop order of C is a permutation of its axes 'ijk', not 'iik'"),
            ("ij", r"the loop order of C is a permutation of its axes 'ijk', not 'ij'"),
            ("xyz", r"the loop order of C is a permutation of its axes 'ijk', not 'xyz'"),
        ]:
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, message):
                Program(extents, [replace(product, order=order)], ("C",))
        with self.assertRaisesRegex(ValueError, "the loop order of a statement is a string of its axes or None, not 5"):
            replace(product, order=5)
        with self.assertRaisesRegex(ValueError, "bounds maps each axis of the statement to a pair"):
            replace(product, bounds=5)
        # The terms a rule admits: an axis around the bounded one, an extent of any axis of the program, an integer spelled
        # as a number or as digits, and signed sums of them; the statement keeps each bound as declared.
        wide = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": ("-i+W-2", "i+W+1")})
        self.assertEqual(Program(dict(extents, w=3), [wide], ("C",)).statement("C").bounds, (("k", ("-i+W-2", "i+W+1")),))
        self.assertEqual(replace(product, bounds={"k": ("0", 1)}).bounds, (("k", ("0", 1)),))

    def test_a_window_rule_keeps_offset_accesses_inside_their_array_and_a_leaving_access_names_the_interval(self):
        # Over 0 < i < N-1 the three reads I[i-1], I[i] and I[i+1] lie inside I; over the whole extent I[i-1] leaves I
        # at i = 0, as before. Over a domain whose axis does not run over the whole extent, the message names the interval
        # the axis runs over.
        p = three_tap_filter(5)
        self.assertEqual([p.words(q) for q in p.points("O")][0],
                         (Word("km", ()), Word("I", (0,)), Word("k0", ()), Word("I", (1,)), Word("kp", ()), Word("I", (2,)), Word("O", (0,))))
        shifted = Statement(output=Access("C", "i", offsets=(-2,)), operands=(Access("A", "i", offsets=(1,)),), reduction="", function=lambda a: a, bounds={"i": (2, "I")})
        with self.assertRaisesRegex(ValueError, r"access A\[i\+1\] leaves A: its i coordinate reaches 5 at i = 4, where i runs over 2\.\.4 in the domain of C, "
                                                r"outside the shape \(5,\)"):
            Program({"i": 5}, [shifted], ("C",), shapes={"A": (5,), "C": (2,)})
        inside = Program({"i": 5}, [replace(shifted, bounds={"i": (2, "I-1")})], ("C",), shapes={"A": (5,), "C": (2,)})  # Over 2 <= i < 4 it stays below A[5].
        self.assertEqual([(q.indices, p.words(q)) for q in inside.points("C") for p in [inside]],
                         [((2,), (Word("A", (3,)), Word("C", (0,)))), ((3,), (Word("A", (4,)), Word("C", (1,))))])
        # The count decides exactly which coordinates an axis takes: i = 4 has no j above it, so A[i+1] never leaves A,
        # where the bounding box alone, which held every i, refused the declaration. C[4], which no update writes, is
        # refused for a fresh array and keeps its input value for one updated in place.
        strict = Statement(Access("A", "i", offsets=(1,)), Access("a", "j"), Access("C", "i"), "j", bounds={"j": ("i+1", "J")})
        with self.assertRaisesRegex(ValueError, r"no update of C writes C\[4\]: no point of the ruled domain selects it through C\[i\] and the shape of C is \(5,\)"):
            Program({"i": 5, "j": 5}, [strict], ("C",), shapes={"A": (5,)})
        p = Program({"i": 5, "j": 5}, [strict], ("C",), shapes={"A": (5,)}, in_place=("C",))
        self.assertEqual((p.written("C"), len(list(p.points("C"))), [p.chain_length(Word("C", (i,))) for i in range(5)]),
                         ((range(0, 4),), 10, [4, 3, 2, 1, 0]))

    def test_a_declared_order_is_the_one_order_of_the_points_the_rules_and_a_points_indices(self):
        # With an order the domain axes, the loop order and Point.indices coincide; a rule is read against it, so a bound
        # may name an axis the default order would have put inside. Without one, nothing moves.
        p = Program({"i": 3, "j": 3, "k": 2}, [TRAILING_SQUARE_SUM], ("u",))
        self.assertEqual((p.axes["u"], p.loop_order("u")), ("kij", "kij"))
        self.assertEqual(p.point("u", i=2, j=1, k=0), Point("u", (0, 2, 1)))
        self.assertEqual(p.incidence("u"), ((1, 1, 1), (1, 1, 1), (0, 0, 0)))
        self.assertEqual(p.free_axes("u"), "")
        with self.assertRaisesRegex(ValueError, r"not a loop nest: 'k\+1', the lower bound of i in u, names k, an axis inner to i in the loop order ijk"):
            Program({"i": 3, "j": 3, "k": 2}, [replace(TRAILING_SQUARE_SUM, order=None)], ("u",))
        gemm_like = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", order="jik")
        q = Program({"i": 2, "j": 3, "k": 2}, [gemm_like], ("C",))
        self.assertEqual((q.axes["C"], q.loop_order("C"), q.free_axes("C")), ("jik", "jik", "ji"))
        self.assertEqual([point.indices for point in islice(q.points("C"), 3)], [(0, 0, 0), (0, 0, 1), (0, 1, 0)])  # j, then i, then k.
        self.assertEqual(q.point("C", i=1, j=2, k=0), Point("C", (2, 1, 0)))

    def test_the_order_and_the_rule_are_carried_by_equality_the_repr_replace_and_same_as(self):
        # They are fields of the statement: two declarations differ in a rule as in an operand, and dataclasses.replace
        # writes them through the same keywords the constructor takes.
        product = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
        self.assertNotEqual(TRMM, product)
        self.assertEqual(TRMM, replace(product, bounds={"k": (0, "i+1")}))
        self.assertEqual(TRMM, replace(TRMM, bounds={"k": (0, "i+1")}))
        self.assertIn("order=None, bounds=(('k', (0, 'i+1')),)", repr(TRMM))
        p = Program({"i": 2, "j": 2, "k": 2}, [TRMM], ("C",))
        self.assertFalse(p.same_as(Program({"i": 2, "j": 2, "k": 2}, [product], ("C",))))
        self.assertTrue(p.same_as(Program({"i": 2, "j": 2, "k": 2}, [replace(product, bounds={"k": (0, "i+1")})], ("C",))))
        ordered = replace(product, order="kij")
        q = Program({"i": 2, "j": 2, "k": 2}, [ordered], ("C",))
        self.assertFalse(q.same_as(Program({"i": 2, "j": 2, "k": 2}, [product], ("C",))))
        self.assertTrue(q.same_as(Program({"i": 2, "j": 2, "k": 2}, [ordered], ("C",))))


def bare(axes, extents, bounds=None):
    """Declare a bare domain over scalar inputs: s = Σ a·b over the axes, the loop order being the axes' order, s kept in place so that an empty domain declares."""
    return Program(extents, [Statement(Access("a", ""), Access("b", ""), Access("s", ""), axes, order=axes, bounds=bounds)], ("s",), in_place=("s",))


def floor_by_rule(statements, extents, outputs, in_place, shapes=None):
    """Apply the floor's rule address by address to a program whose statements run over ``extents`` in their binding order.

    Each statement's points are its nest's by plain loops, and ``shapes``
    states an array's shape where the declaration does, another having the
    extents of the first access's axes. An address of an input is charged
    when a reader declared before its writer reads it, when the writer's
    first step reads it, it accumulating, or when a later reader reads an
    address no update writes; an address of an output is charged when an
    update writes it, or always where the output is fresh.
    """
    shapes = {} if shapes is None else shapes
    loop = "".join(extents)
    order = {name: position for position, name in enumerate(statements)}
    points = {name: nest_points(loop, extents, dict(statement.bounds)) for name, statement in statements.items()}
    arrays = {access.name for statement in statements.values() for access in statement.accesses}
    read = {(reader, array): {selected_address(q, loop, access) for q in points[reader] for access in statements[reader].operands if access.name == array}
            for reader in statements for array in arrays}
    written = {name: {selected_address(q, loop, statement.output) for q in points[name]} for name, statement in statements.items()}
    total = 0
    for array in arrays:
        first_access = next(a for s in statements.values() for a in s.accesses if a.name == array)
        shape = tuple(shapes.get(array, tuple(extents[axis] for axis in first_access.axes)))
        if array not in statements or array in in_place:
            writer = statements.get(array)
            for index in product(*(range(n) for n in shape)):
                before = any(index in read[reader, array] for reader in statements if order[reader] < order.get(array, len(order)))
                later = any(index in read[reader, array] for reader in statements if reader == array or order[reader] > order.get(array, -1))
                updated = writer is not None and index in written[array]
                total += before or (updated and writer.accumulates) or (later and not updated and not before)
        if array in outputs:
            total += len(written[array]) if array in in_place else prod(shape)
    return total


def selected_address(point, axes, access):
    """Give the address an access selects at a point over ``axes``: each selected coordinate with its offset added."""
    return tuple(point[axes.index(axis)] + offset for axis, offset in zip(access.axes, access.offsets))


class RuledWorkTests(unittest.TestCase):
    def test_the_work_of_each_shape_is_its_closed_form_and_its_plain_loops(self):
        # Work is the number of points of the ruled domain, counted in closed form: each shape against its closed form,
        # the pin's count_V among them, and against plain loops written from the nest.
        m, n, w = 6, 7, 3
        triangle = Statement(Access("a", "ijk"), Access("b", "ijk"), Access("u", ""), "ijk", order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "i+1")})  # Cholesky's nest as a sum.
        for name, p, closed, loops in [
            ("C", Program({"i": m, "j": n, "k": m}, [TRMM], ("C",)), n * m * (m + 1) // 2, sum(1 for i in range(m) for j in range(n) for k in range(i + 1))),
            ("s", Program({"i": n, "j": n}, [TRIANGULAR_SUM], ("s",)), n * (n + 1) // 2, sum(1 for i in range(n) for j in range(i + 1))),
            ("s", Program({"i": n, "j": n, "w": w}, [UNEVEN_SPLIT], ("s",)), sum(min(i + w, n) for i in range(n)), sum(1 for i in range(n) for j in range(min(i + w, n)))),
            ("s", Program({"i": n, "j": n}, [SHORT_INNER], ("s",), in_place=("s",)), sum(max(i - 2, 0) for i in range(n)), sum(1 for i in range(n) for j in range(max(i - 2, 0)))),
            ("O", three_tap_window(n), n - 2, sum(1 for i in range(1, n - 1))),
            ("A", example_one(8, 4), (4 - 1) * (8 - 4), sum(1 for t in range(1, 4) for i in range(t, 8 - t))),  # The window never closes: (T-1)(N-T).
            ("U", trailing_square_product(n), n * (n - 1) * (2 * n - 1) // 6,
             sum(1 for k in range(n) for i in range(k + 1, n) for j in range(k + 1, n))),
            ("u", Program({"i": n, "j": n, "k": n}, [triangle], ("u",)), (n ** 3 - n) // 6, sum(1 for k in range(n) for i in range(k + 1, n) for j in range(k + 1, i + 1))),
        ]:
            with self.subTest(statement=name, bounds=p.statements[name].bounds):
                self.assertEqual((p.work_of(name), p.work, len(list(p.points(name)))), (closed, closed, loops))
        # Where the window closes, at 2t > N, the loops count what is left and the closed form of the pin no longer applies.
        self.assertEqual(example_one(8, 7).work_of("A"), sum(1 for t in range(1, 7) for i in range(t, 8 - t)))
        # An empty domain declares: no point, no work, and the output it updates in place keeps its input.
        empty = bare("ij", {"i": 3, "j": 3}, {"i": ("2", "I"), "j": ("i+1", "J")})
        self.assertEqual((empty.work_of("s"), list(empty.points("s"))), (0, []))

    def test_the_records_work_count_gives_the_pins_number_where_an_empty_range_tells_them_apart(self):
        # The pin's count_V evaluates each sum's polynomial at its limits, so an empty range goes negative instead of
        # counting nothing: over Example 1's window at T = N the range of i closes at t = 4 and its polynomial takes back
        # what the open ranges gave, and the pin reads 0 where the package counts the twelve points. The record carries
        # both and the explanations say why; at T = N/2 the window never closes and the two agree.
        report = analyze_io(example_one(8, 8), capacity=5)
        self.assertEqual(report.soap_reference[0].work_counts, (12, 0))
        for explanation in (report.groups[0].explanation, report.certificate.explanation):
            for phrase in ("Work of A: 12", "0 under the pinned count_V", "cut at the extent", "counted empty", "does neither"):
                self.assertIn(phrase, explanation)
        self.assertIsNone(analyze_io(example_one(8, 4), capacity=5).soap_reference[0].work_counts)

    def test_the_work_of_random_ruled_domains_equals_their_plain_loops_and_a_refusal_only_raises(self):
        # The independent reference is plain loops over the nest, each axis from its declared lower to its upper bound,
        # cut to its extent. Random bounds name outer axes with unit coefficients and constants that often fall outside
        # the extent, so the clip binds. A domain the summation cannot order is refused, and nothing else is claimed of it.
        random = Random(13)
        accepted = refused = 0
        while accepted < 2000:
            axes = "ijkl"[:random.randint(1, 4)]
            extents = {axis: random.randint(1, 6) for axis in axes}
            bounds = {axis: tuple(random_bound(random, axes[:position], axes) for _ in range(2)) for position, axis in enumerate(axes) if random.random() < 0.8}
            try:
                p = bare(axes, extents, bounds)
            except ValueError as error:
                self.assertIn("cannot order the bounds", str(error), (axes, extents, bounds))
                refused += 1
                continue
            accepted += 1
            self.assertEqual(p.work_of("s"), len(nest_points(axes, extents, bounds)), (axes, extents, bounds))
        self.assertGreater(refused, 0)

    def test_the_work_of_a_ruled_domain_costs_the_same_at_a_thousand_as_at_four(self):
        # The summation's cost follows the bounds, not the extents: each domain is declared and counted in well under the
        # time enumerating it at a thousand would take. Measured at most 4 ms at four and 24 ms at a thousand, the
        # search for each axis's coordinates growing with the extent's logarithm; the bound of 50 ms is twice the larger.
        for axes, extents, bounds, closed in [
            ("ijk", lambda n: {"i": n, "j": n, "k": n}, dict(TRMM.bounds), lambda n: n * n * (n + 1) // 2),  # TRMM.
            ("kij", lambda n: {"i": n, "j": n, "k": n}, dict(TRAILING_SQUARE_SUM.bounds), lambda n: n * (n - 1) * (2 * n - 1) // 6),  # LU's domain.
            ("ij", lambda n: {"i": n, "j": n, "w": 3}, {"j": (0, "i+W")}, lambda n: sum(min(i + 3, n) for i in range(n))),  # The uneven split.
            ("ti", lambda n: {"i": n, "t": n}, {"t": ("1", "T"), "i": ("t", "I-t")}, lambda n: sum(max(n - 2 * t, 0) for t in range(1, n))),  # Example 1.
        ]:
            for size in (4, 1000):
                with self.subTest(axes=axes, size=size):
                    started = perf_counter()
                    p = bare(axes, extents(size), bounds)
                    self.assertEqual(p.work_of("s"), closed(size))
                    self.assertLess(perf_counter() - started, 0.05)

    def test_a_rule_whose_bounds_order_on_two_axes_is_refused_naming_the_two_bounds(self):
        # k from j+1 to i-j: which of the lower and the upper bound wins depends on i - 2j, a condition on two axes
        # that no bound on one of them gives, so the declaration is refused at construction and the message names both.
        with self.assertRaisesRegex(ValueError, r"cannot order the bounds k >= j\+1 and k < i-j\+1 of s: i-2j-1 >= 0"):
            bare("ijk", {"i": 8, "j": 8, "k": 8}, dict(UNORDERABLE_BOUNDS.bounds))
        with self.assertRaisesRegex(ValueError, r"cannot order the bounds k >= j\+1 and k < i-j\+1 of C"):
            Program({"i": 8, "j": 8, "k": 8}, [UNORDERABLE_BOUNDS], ("C",))
        # Each alone orders on one axis and declares: the pin's k < j <= i among them.
        bare("ijk", {"i": 8, "j": 8, "k": 8}, {"k": ("j+1", "I"), "j": (0, "i+1")})
        # Whether a condition must be read depends on the extents: over a small enough box its sign is settled, here by
        # i = 0 making k's range empty at every point, and the declaration is accepted with no work.
        settled = bare("ijk", {"i": 1, "j": 6, "k": 6}, dict(UNORDERABLE_BOUNDS.bounds))
        self.assertEqual((settled.work_of("s"), list(settled.points("s"))), (0, []))


class RuledChainTests(unittest.TestCase):
    def test_the_chain_of_an_address_is_its_updates_in_loop_order_and_producer_inverts_reduction_step(self):
        # The chain of an address is its updates in loop order; its length is the count of the domain with the output's
        # coordinates fixed, an update's step the number of chain points before it, and producer the inverse. Every point
        # of each shape is checked against the chain plain loops list for its address.
        for name, p, chain_of in [
            ("C", trmm(3, 2), lambda i, j: [Point("C", (i, j, k)) for k in range(i + 1)]),
            ("s", triangular_sum(5), lambda i: [Point("s", (i, j)) for j in range(i + 1)]),
            ("s", uneven_split(5, 3), lambda i: [Point("s", (i, j)) for j in range(min(i + 3, 5))]),
            ("s", short_inner(6), lambda i: [Point("s", (i, j)) for j in range(max(i - 2, 0))]),
            ("s", Program({"i": 4, "j": 4}, [Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji", order="ij", bounds={"j": ("i+1", "J")})], ("s",), in_place=("s",)),
             lambda: [Point("s", (i, j)) for i in range(4) for j in range(i + 1, 4)]),
            ("u", Program({"i": 3, "j": 3, "k": 2}, [Statement(Access("a", "ijk"), Access("b", "ijk"), Access("u", ""), "ijk", order="ikj", bounds={"j": (0, "i+1")})], ("u",)),
             lambda: [Point("u", (i, k, j)) for i in range(3) for k in range(2) for j in range(i + 1)]),
        ]:
            output = p.statements[name].output
            with self.subTest(statement=name, bounds=p.statements[name].bounds):
                chains = {}
                for address in product(*(range(n) for n in p.tensors[name].shape)):
                    word = Word(name, address)
                    chain = chain_of(*address) if output.axes else chain_of()
                    chains[address] = chain
                    self.assertEqual(p.chain_length(word), len(chain), word)
                    for step, point in enumerate(chain):
                        self.assertEqual((p.reduction_step(point), p.producer(word, step)), (step, point), (word, step))
                    if chain:
                        self.assertEqual(p.producer(word), chain[-1])
                    else:
                        with self.assertRaisesRegex(ValueError, f"no update of {name} writes {re.escape(name + '[' + ','.join(map(str, address)) + ']')}"):
                            p.producer(word)
                for point in p.points(name):
                    self.assertIn(point, chains[tuple(point.indices[p.axes[name].index(a)] for a in output.axes)] if output.axes else chains[()])
        # An input's address has no chain, and a step outside the chain is refused as before.
        self.assertEqual(trmm(3, 2).chain_length(Word("A", (1, 1))), 0)
        with self.assertRaisesRegex(ValueError, "reduction step outside domain"):
            trmm(3, 2).producer(Word("C", (1, 0)), step=2)

    def test_a_declared_order_reorders_the_chain_of_a_rectangular_statement_alike(self):
        # The chain follows the loop order restricted to the reduction axes, so a declared order that puts k before i and j
        # makes the step of (k, i, j) read as digits in that order, and producer undoes it the same way.
        nest = Statement(Access("a", "ijk"), Access("b", "ijk"), Access("u", ""), "ijk", order="kij")
        p = Program({"i": 2, "j": 3, "k": 2}, [nest], ("u",))
        self.assertEqual(p.chain_axes("u"), "kij")
        for k, i, j in product(range(2), range(2), range(3)):
            self.assertEqual(p.reduction_step(Point("u", (k, i, j))), (k * 2 + i) * 3 + j)
            self.assertEqual(p.producer(Word("u", ()), (k * 2 + i) * 3 + j), Point("u", (k, i, j)))
        self.assertEqual((p.chain_length(Word("u", ())), gemm(2, 3, 5).chain_axes("C")), (12, "k"))

    def test_uses_and_readers_of_a_ruled_statement_equal_enumeration(self):
        # A read's uses are the points of its fibre, counted in closed form: each address against the plain loops that
        # list the points reading it.
        p = trmm(4, 3)
        for i, k in product(range(4), range(4)):
            self.assertEqual((p.uses_of(Word("A", (i, k))), dict(p.readers_of(Word("A", (i, k))))), (3, {"C": 3}) if k <= i else (0, {}))
        for k, j in product(range(4), range(3)):
            self.assertEqual(dict(p.readers_of(Word("B", (k, j)))), {"C": 4 - k})
        self.assertEqual(dict(p.readers_of(Word("C", (0, 0)))), {})
        q = triangular_sum(5)
        self.assertEqual([q.uses_of(Word("a", (i, j))) for i, j in product(range(5), range(5))], [int(j <= i) for i in range(5) for j in range(5)])
        self.assertEqual([q.uses_of(Word("b", (j,))) for j in range(5)], [5 - j for j in range(5)])
        r = uneven_split(5, 3)
        self.assertEqual([r.uses_of(Word("a", (i, j))) for i, j in product(range(5), range(5))], [int(j < i + 3) for i in range(5) for j in range(5)])

    def test_the_fresh_array_check_names_the_first_address_a_ruled_domain_leaves_unwritten(self):
        # Over j < i-2 the first three addresses of a fresh s would never be written: refused, naming s[0]; declared in
        # place, they keep their input value, lie outside written(s), and have a chain of no update.
        with self.assertRaisesRegex(ValueError, r"no update of s writes s\[0\]: no point of the ruled domain selects it through s\[i\] and the shape of s is \(6,\)"):
            Program({"i": 6, "j": 6}, [SHORT_INNER], ("s",))
        p = Program({"i": 6, "j": 6}, [SHORT_INNER], ("s",), in_place=("s",))
        self.assertEqual((p.written("s"), [p.chain_length(Word("s", (i,))) for i in range(6)]), ((range(3, 6),), [0, 0, 0, 1, 2, 3]))
        self.assertEqual(p.sources(Point("s", (3, 0))), (Word("a", (3, 0)), Word("b", (0,)), Word("s", (3,))))  # The first step reads the input value.
        self.assertEqual(p.update_with_most_words("s"), (Point("s", (3, 0)), (Word("a", (3, 0)), Word("b", (0,)), Word("s", (3,)))))
        # A later reader sees the input value of an unwritten address and the last update of a written one.
        later = Statement(Access("s", "i"), Access("c", "i"), Access("t", "i"), "")
        q = Program({"i": 6, "j": 6}, [SHORT_INNER, later], ("t", "s"), in_place=("s",))
        self.assertEqual((q.sources(Point("t", (0,)))[0], q.sources(Point("t", (5,)))[0]), (Word("s", (0,)), Point("s", (5, 2))))  # s[5] sums j < 3.
        # The image is compared with the size first, and only where they differ is the first unwritten address looked for:
        # here the last row of a fresh square that a rule leaves out, C[2,0] and not C[0,0].
        rows = Statement(Access("a", "ik"), Access("b", "kj"), Access("C", "ij"), "k", bounds={"i": (0, "I-1")})
        with self.assertRaisesRegex(ValueError, r"no update of C writes C\[2,0\]"):
            Program({"i": 3, "j": 3, "k": 3}, [rows], ("C",))

    def test_an_output_axis_inside_a_chain_axis_and_bounded_by_it_cuts_that_chain_at_the_address(self):
        # The reduction outermost and the output axis inside it, bounded by it: s[i] = Σ_{k>=i} a[k,i]·b[k] is TRMM's
        # triangle with its nest turned inside out, and a band, y[i] = Σ_{|k-i|<W} a[k,i]·b[k]. Fixing i at the address
        # cuts k's range, so k's own range would start every chain of the triangle at k = 0 and end it at K-1, four
        # steps where s[1] has three. Each chain is the points of the nest, by plain loops, at the address; every step
        # and producer are read from the domain. The report answers on both shapes, a candidate and a fallback, and the
        # candidate's trace replays every update once and at least the floor; statement order's replay is test_replay's.
        for p, lengths in ((Program({"k": 4, "i": 4}, [INSIDE_OUT_TRIANGLE], ("s",)), [4, 3, 2, 1]), (Program({"k": 6, "i": 6, "w": 1}, [BAND], ("y",)), [2, 3, 3, 3, 3, 2])):
            output = p.outputs[0]
            with self.subTest(bounds=p.statements[output].bounds):
                points = nest_points("ki", dict(p.extents), dict(p.statements[output].bounds))
                self.assertEqual(list(p.points(output)), [Point(output, q) for q in points])
                chains = {}
                for k, i in points:
                    chains.setdefault(i, []).append(Point(output, (k, i)))
                self.assertEqual([len(chains[i]) for i in range(p.extents["i"])], lengths)
                for i in range(p.extents["i"]):
                    chain = chains[i]
                    self.assertEqual([p.chain_length(Word(output, (i,))), p.producer(Word(output, (i,)))], [len(chain), chain[-1]], i)
                    self.assertEqual([p.reduction_step(q) for q in chain], list(range(len(chain))), i)
                    self.assertEqual([p.producer(Word(output, (i,)), step) for step in range(len(chain))], chain, i)
                report = analyze_io(p, p.total_words)
                self.assertIsInstance(report.candidate(), Candidate)
                self.assertIsInstance(report.fallback, (Candidate, Miss))
                run = replay(p, None, p.total_words, report.candidate_trace(), report.recomputation)
                self.assertEqual((run.updates, run.traffic >= p.compulsory), (p.work, True))

    def test_an_address_whose_output_coordinates_break_the_bounds_of_an_output_axis_has_no_update(self):
        # C[i,j] = Σₖ A[i,k]·B[k,j] over j <= i, C updated in place: the rule bounds j, an output axis, by i, another one,
        # so every written address has the whole reduction for its chain and reads each step as a digit of k, while C[i,j]
        # with j > i, which no point of the domain selects, keeps its input value: a chain of no update and no producer.
        triangle = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"j": (0, "i+1")})
        p = Program({"i": 3, "j": 3, "k": 2}, [triangle], ("C",), in_place=("C",))
        self.assertEqual([[p.chain_length(Word("C", (i, j))) for j in range(3)] for i in range(3)], [[2, 0, 0], [2, 2, 0], [2, 2, 2]])
        with self.assertRaisesRegex(ValueError, r"no update of C writes C\[0,1\]"):
            p.producer(Word("C", (0, 1)), 0)
        for i in range(3):
            self.assertEqual([(p.reduction_step(Point("C", (i, i, k))), p.producer(Word("C", (i, i)), k)) for k in range(2)],
                             [(k, Point("C", (i, i, k))) for k in range(2)])
        self.assertEqual(p.sources(Point("C", (0, 0, 1))), (Word("A", (0, 1)), Word("B", (1, 0)), Point("C", (0, 0, 0))))
        self.assertEqual(p.sources(Point("C", (0, 0, 0)))[-1], Word("C", (0, 0)))  # The first step reads the input value.

    def test_on_random_nests_whose_output_axes_lie_inside_chain_axes_every_chain_step_and_producer_equal_plain_loops(self):
        # A declared order may put an output axis inside a chain axis, and a bound of that output axis may name the chain
        # axis, so an address's fixed coordinates cut the chain: TRMM's and LU's shapes, randomized over two to four axes,
        # one or two output axes, one or two reduction axes and random bounds, half the two-axis chains triangular, an
        # inner chain axis bounded by the outer one. The independent reference lists the nest by plain loops and groups
        # its points by output address, in loop order: each address's chain, every step in it and its producer. A rule
        # the summation cannot order is refused, and nothing is claimed of it.
        random = Random(29)
        chains = triangular = cut = 0
        while chains < 300:
            free, reduction = "ij"[:random.randint(1, 2)], "kl"[:random.randint(1, 2)]
            order = list(free + reduction)
            random.shuffle(order)
            if not any(order.index(f) > order.index(c) for f in free for c in reduction):
                continue  # Some output axis lies inside a chain axis.
            order = "".join(order)
            extents = {axis: random.randint(1, 4) for axis in order}
            bounds = {axis: tuple(random_bound(random, order[:position], order) for _ in range(2)) for position, axis in enumerate(order) if random.random() < 0.8}
            in_chain = [axis for axis in order if axis in reduction]
            if len(in_chain) > 1 and random.random() < 0.6:
                bounds[in_chain[1]] = random.choice(((0, f"{in_chain[0]}+1"), (in_chain[0], "I"), ("0", f"{in_chain[0]}-1")))
            statement = Statement(Access("a", ""), Access("b", ""), Access("s", free), reduction, order=order, bounds=bounds)
            try:
                p = Program(extents, [statement], ("s",), in_place=("s",))
            except ValueError as error:
                self.assertRegex(str(error), r"cannot (order the bounds|count s)", (order, extents, bounds))
                continue
            with self.subTest(order=order, extents=extents, bounds=bounds):
                grouped = {}
                for q in nest_points(order, extents, bounds):
                    grouped.setdefault(tuple(q[order.index(f)] for f in free), []).append(Point("s", q))
                for address in product(*(range(extents[f]) for f in free)):
                    chain = grouped.get(address, [])
                    word = Word("s", address)
                    self.assertEqual(p.chain_length(word), len(chain), address)
                    self.assertEqual([p.reduction_step(q) for q in chain], list(range(len(chain))), address)
                    self.assertEqual([p.producer(word, step) for step in range(len(chain))], chain, address)
                chains += len(grouped)
                triangular += any(other in str(bound) for c in in_chain for bound in bounds.get(c, ()) for other in in_chain if other != c)
                cut += any(axis in str(bound) for f in free for bound in bounds.get(f, ()) for axis in reduction)
        self.assertGreater(triangular, 100)
        self.assertGreater(cut, 100)

    def time_fifty_answers(self, answer, shapes):
        """Time fifty answers of ``answer(program, *arguments)`` at four and at a thousand on each ``(label, program of one extent, arguments of the k-th call, allowance in seconds)``; the thousand's time must stay under the four's and the allowance."""
        for label, program, arguments, allowance in shapes:
            taken = []
            for size in (4, 1000):
                p = program(size)
                started = perf_counter()
                for k in range(50):
                    answer(p, *arguments(p, k))
                taken.append(perf_counter() - started)
            with self.subTest(shape=label):
                self.assertLess(taken[1], taken[0] + allowance, taken)

    def test_reduction_step_answers_at_a_thousand_as_fast_as_at_four(self):
        # A step is counted and never visited. Over a ruled domain the chain is a product of one range per reduction axis,
        # found once per address by elimination, and the step is a difference of the ranges' starts whatever the extent:
        # TRMM's chain and the trailing square's, whose output axes are bounded by the chain axis, both read so. Fifty
        # steps were measured at 0.3 ms and 1.3 ms on TRMM at four and at a thousand, and at 0.8 ms and 1.8 ms on the
        # trailing square; each allowance is fifty times the thousand-extent time, on top of the four-extent time.
        self.time_fifty_answers(Program.reduction_step, (
            ("trmm", lambda n: trmm(n, n), lambda p, k: (Point("C", (p.extents["i"] - 1, p.extents["j"] - 1, k % p.extents["i"])),), 0.1),
            ("trailing square", trailing_square_product, lambda p, k: (Point("U", (k * 19 % (p.extents["i"] - 1), p.extents["i"] - 1, p.extents["j"] - 1)),), 0.1),
        ))

    def test_producer_answers_at_a_thousand_as_fast_as_at_four(self):
        # A producer is the inverse of a step and visits no update either: a division on the chain's ranges. Fifty
        # producers were measured at 0.4 ms and 0.7 ms on TRMM at four and at a thousand, and at 0.8 ms and 2.1 ms on
        # the trailing square; each allowance is fifty times the thousand-extent time, on top of the four-extent time.
        self.time_fifty_answers(Program.producer, (
            ("trmm", lambda n: trmm(n, n), lambda p, k: (Word("C", (p.extents["i"] - 1, p.extents["j"] - 1)), k % p.extents["i"]), 0.1),
            ("trailing square", trailing_square_product, lambda p, k: (Word("U", (p.extents["i"] - 1, p.extents["j"] - 1)), k * 19 % (p.extents["i"] - 1)), 0.1),
        ))


class RuledImageTests(unittest.TestCase):
    def test_the_image_of_a_ruled_access_is_its_closed_form(self):
        # An access's image is the set of addresses its points select, counted in closed form: TRMM reads A's triangle and
        # B and writes C whole; the short inner domain reads a triangle off the diagonal, b[0..2] and writes s[3..5]; the
        # window's three shifted reads of I cover five addresses each, I once between them; Example 1's stencil reads A at
        # t-1, t and t+1 at each of its points and B at the rows of its window, and where the window closes at 2t > N the
        # count follows the points, twelve and six, not the pin's (T-1)(N-T). A scalar's image is its one address where the
        # domain has a point, none where it is empty; an access that is not the statement's is refused. That each count
        # equals the addresses the points select is checked across every control below.
        p = Program({"i": 4, "j": 3, "k": 4}, [TRMM], ("C",))
        self.assertEqual([size.addresses for size in (p.image_size("C", access) for access in p.statements["C"].accesses)], [10, 12, 12])
        q = Program({"i": 6, "j": 6}, [SHORT_INNER], ("s",), in_place=("s",))
        self.assertEqual([size.addresses for size in (q.image_size("s", access) for access in q.statements["s"].accesses)], [6, 3, 3])
        window = three_tap_filter(7)
        self.assertEqual([window.image_size("O", access).addresses for access in window.statements["O"].operands if access.name == "I"], [5, 5, 5])
        for stencil, images in ((example_one(7, 3), [8, 8, 8, 5, 8]), (example_one(8, 7), [12, 12, 12, 6, 12])):
            self.assertEqual([stencil.image_size("A", access).addresses for access in stencil.statements["A"].accesses], images)
        dot = bare("ij", {"i": 3, "j": 3}, {"j": (0, "i+1")})
        self.assertEqual([dot.image_size("s", access) for access in dot.statements["s"].accesses], [ImageSize(addresses=1, formula=True)] * 3)
        empty = bare("i", {"i": 2}, {"i": (5, "I")})
        self.assertEqual([empty.image_size("s", access) for access in empty.statements["s"].accesses], [ImageSize(addresses=0, formula=True)] * 3)
        with self.assertRaisesRegex(ValueError, r"a\[i,j\] is no access of s: it declares a\[\], b\[\], s\[\]"):
            dot.image_size("s", Access("a", "ij"))

    def test_the_floor_of_each_ruled_control_is_its_closed_form_and_its_replayed_traffic(self):
        # The floor sums images: TRMM reads A's triangle and B whole and stores C whole; the triangular sum reads a's
        # triangle and b whole and stores s; the uneven split reads Σ min(i+w, N) addresses of a; the short inner domain,
        # in place, reads a's (N-3)(N-2)/2 addresses, b[0..N-4] and the input value of each written s, and stores those;
        # the window reads its three taps and I once, through three shifted accesses whose union is I, and stores N-2.
        for label, p, floor in [
            ("trmm", trmm(4, 3), 4 * 5 // 2 + 2 * 4 * 3),
            ("trmm", trmm(5, 2), 5 * 6 // 2 + 2 * 5 * 2),
            ("triangular", triangular_sum(5), 5 * 6 // 2 + 2 * 5),
            ("uneven", uneven_split(5, 3), sum(min(i + 3, 5) for i in range(5)) + 2 * 5),
            ("uneven", uneven_split(6, 1), sum(min(i + 1, 6) for i in range(6)) + 2 * 6),
            ("short", short_inner(6), (6 - 3) * (6 - 2) // 2 + 3 * (6 - 3)),
            ("short", short_inner(7), (7 - 3) * (7 - 2) // 2 + 3 * (7 - 3)),
            ("window", three_tap_filter(7), 3 + 7 + 5),
        ]:
            with self.subTest(control=label, extents=p.extents):
                self.assertEqual(p.compulsory, floor)
                run = replay(p, None, p.total_words, trace_in_statement_order(p))
                self.assertEqual((run.traffic, run.updates), (floor, p.work))

    def test_on_random_ruled_declarations_the_floor_equals_an_address_by_address_enumeration_and_the_replayed_traffic(self):
        # The independent reference enumerates the nest by plain loops and applies the floor's rule address by address:
        # every address an operand reads, and, for an output updated in place, every address an update writes, read at
        # its first step and stored. A fresh output must have every address written; one that has not is refused.
        # Statement order in one group reads each input word once and stores each written output word once, so its
        # traffic is the floor.
        random = Random(17)
        checked = refused = 0
        while checked < 300:
            extents = {"i": random.randint(1, 6), "j": random.randint(1, 6)}
            bounds = {}
            for axis, outer in (("i", ""), ("j", "i")):
                if random.random() < 0.8:
                    bounds[axis] = tuple(random_bound(random, outer, "ij") for _ in range(2))
            left = Access("a", random.choice(["ij", "ji", "j", "i"]))
            statement = Statement(left, Access("b", "j"), Access("s", "i"), "j", bounds=bounds)
            in_place = random.random() < 0.5
            try:
                p = Program(extents, [statement], ("s",), in_place=("s",) if in_place else ())
            except ValueError:
                refused += 1  # A bound that cannot be ordered, or a fresh output an address of which no update writes.
                continue
            checked += 1
            points = nest_points("ij", extents, bounds)
            floor = len({(access.name, tuple(point["ij".index(a)] for a in access.axes)) for point in points for access in statement.operands})
            written = {point[0] for point in points}
            if in_place:
                floor += 2 * len(written)
            else:
                self.assertEqual(written, set(range(extents["i"])), (extents, bounds))
                floor += extents["i"]
            with self.subTest(extents=extents, bounds=bounds, left=left.axes, in_place=in_place):
                self.assertEqual((p.compulsory, p.work_of("s")), (floor, len(points)))
                self.assertLessEqual(p.compulsory, replay(p, None, p.total_words, trace_in_statement_order(p)).traffic)
        self.assertGreater(refused, 0)

    def test_every_access_of_every_control_has_its_image_by_a_count_equal_to_the_addresses_its_points_select(self):
        # Over a rectangular domain the image is a box and over a ruled one a projection taken by elimination, each a
        # count; both equal the addresses the statement's points select, enumerated here statement by statement. No
        # access of the published declarations, nor of Example 1's stencil, needs the enumeration, which enumerated_images says.
        for p in (gemm(2, 3, 5), fusion(2, 3, 5), mttkrp(2, 3, 4, 5), two_mm(2, 3, 5, 7), three_mm(2, 3, 4, 5, 7),
                  deinsum_chain(5, 3, 2, 7, 11), ri_tk(2, 3, 5, 7), syrk(5, 3), symm(3, 2), symmetrized_product(2), st1(2, 3),
                  fixed_tap_filter(4), trmm(4, 3), triangular_sum(5), uneven_split(5, 3), short_inner(6), three_tap_filter(7), example_one(7, 3)):
            for name, statement in p.statements.items():
                points = list(p.points(name))
                for position, access in enumerate(statement.accesses):
                    with self.subTest(statements=tuple(p.statements), access=access):
                        self.assertEqual(p.image_size(name, access), ImageSize(addresses=len({p.words(q)[position] for q in points}), formula=True))
            self.assertEqual(p.enumerated_images, ())

    def test_the_image_of_a_random_ruled_access_selecting_one_or_two_axes_equals_enumeration_counted_or_refused(self):
        # The independent reference lists the nest by plain loops and collects the addresses each access selects. Random
        # bounds name outer axes with unit coefficients and constants that often fall outside the extent, so the clip
        # binds; each access selects one or two axes in any order, with nonnegative offsets over arrays stated long
        # enough. Where the elimination is refused, a condition naming two axes that no bound on one of them gives, the
        # size is still exact by enumeration, formula says so and enumerated_images lists the access, as it does an access
        # whose array the floor visited; a minority is.
        random = Random(19)
        checked = refused = 0
        while checked < 500:
            axes = "ijkl"[:random.randint(1, 4)]
            extents = {axis: random.randint(1, 5) for axis in axes}
            bounds = {axis: tuple(random_bound(random, axes[:position], axes) for _ in range(2)) for position, axis in enumerate(axes) if random.random() < 0.8}
            operands = []
            for name in "ab":
                selected = random.sample(axes, random.randint(1, min(2, len(axes))))
                offsets = tuple(random.randint(0, 2) for _ in selected)
                operands.append(Access(name, "".join(selected), offsets=offsets))
            statement = Statement(output=Access("s", ""), operands=(*operands, Access("s", "")), reduction=axes,
                                  function=lambda x, y, previous: previous + x + y, bounds=bounds)
            try:
                p = Program(extents, [statement], ("s",), in_place=("s",), shapes={a.name: tuple(extents[axis] + offset for axis, offset in zip(a.axes, a.offsets)) for a in operands})
            except ValueError:
                continue  # A rule whose bounds cannot be ordered: the declaration is refused, nothing is claimed of it.
            checked += 1
            points = nest_points(axes, extents, bounds)
            selected = {a.name: {tuple(point[axes.index(axis)] + offset for axis, offset in zip(a.axes, a.offsets)) for point in points} for a in operands}
            with self.subTest(axes=axes, extents=extents, bounds=bounds, operands=operands):
                for a in operands:
                    self.assertEqual(p.image_size("s", a).addresses, len(selected[a.name]))
                self.assertEqual(p.enumerated_images, tuple(("s", a) for a in dict.fromkeys(statement.accesses) if not p.image_size("s", a).formula))
                refused += any(not p.image_size("s", a).formula for a in operands)
        self.assertLess(refused, checked // 10)

    def test_trmm_at_a_thousand_constructs_states_its_floor_and_takes_its_images_in_milliseconds(self):
        # Construction checks the fresh output by its image and the floor counts the images, so each costs what the bounds are
        # worth and not what the extents are, where enumerating A's half a million addresses took seconds: A's triangle
        # m(m+1)/2, B and C whole, mn each, the floor their sum with nothing enumerated. Measured: construction 18 ms, an
        # image at most 0.3 ms and the floor 0.6 ms; the bounds of a tenth leave five times the construction and three
        # hundred times the rest.
        started = perf_counter()
        p = trmm(1000, 1000)
        constructed = perf_counter() - started
        taken = []
        for access, closed in zip(p.statements["C"].accesses, (1000 * 1001 // 2, 10**6, 10**6)):
            started = perf_counter()
            taken.append(p.image_size("C", access) == ImageSize(addresses=closed, formula=True))
            self.assertLess(perf_counter() - started, 0.1)
        started = perf_counter()
        floor = p.compulsory
        stated = perf_counter() - started
        self.assertEqual((all(taken), floor, p.enumerated_images), (True, 1000 * 1001 // 2 + 2 * 10**6, ()))
        self.assertLess(max(constructed, stated), 0.1)

    def test_a_floor_beyond_the_budget_of_terms_is_still_exact_by_visiting_the_addresses(self):
        # a[i,j] += Σₖ a[i,j-k] over nine shifted accesses, in place over i < I-1 and 9 <= j < J: the reads' images with
        # the written one make ten groups, whose union splits into more terms than the budget allows, so the array's
        # addresses are visited instead and the same rule decides each: exact, and quick at this size where the counts
        # would not be. The shifts run back along j, so each read's producer precedes its reader in the loop order,
        # as a same-statement read must. The visit is said: enumerated_images lists every access of the array and each
        # image reads formula=False, counted by visiting, where each alone a count would size. Nothing is claimed about a
        # large array of this shape. Measured at 2 ms; the bound of a second leaves five hundred times.
        shifted = tuple(Access("a", "ij", offsets=(0, -k)) for k in range(9))
        statement = Statement(output=Access("a", "ij"), operands=(*shifted, Access("a", "ij")), reduction="",
                              function=lambda *values: sum(values), bounds={"i": (0, "I-1"), "j": (9, "J")})
        extents = {"i": 3, "j": 12}
        p = Program(extents, [statement], ("a",), in_place=("a",), shapes={"a": (3, 12)})
        started = perf_counter()
        self.assertEqual(p.compulsory, floor_by_rule({"a": statement}, extents, ("a",), ("a",), {"a": (3, 12)}))
        self.assertLess(perf_counter() - started, 1.0)
        accesses = tuple(dict.fromkeys(statement.accesses))  # The unshifted read, the shift by zero and the output are one access.
        self.assertEqual((len(accesses), p.enumerated_images), (9, tuple(("a", access) for access in accesses)))
        self.assertEqual([p.image_size("a", access) for access in accesses], [ImageSize(addresses=6, formula=False)] * 9)

    def test_a_visited_input_is_said_on_each_of_its_images_whatever_array_its_statement_writes(self):
        # The same nine shifted reads of an input a, a[i,j+k] for k < 9, by a statement whose output is another array,
        # s[j] += Σₖ a[i,j+k] over i < I-1, s fresh and again updated in place. a's nine groups still exceed the budget of
        # terms, so its floor visits its addresses, and the visit is said on a's images: enumerated_images lists a's accesses
        # and each reads formula=False, where looking up the statement's output said nothing and every image read
        # formula=True. s's image stays a count, and the floor is the rule address by address: a's 22 addresses, s's 3
        # stored and, in place, 3 more read at their first step.
        shifted = tuple(Access("a", "ij", offsets=(0, k)) for k in range(9))
        statement = Statement(output=Access("s", "j"), operands=(*shifted, Access("s", "j")), reduction="i",
                              function=lambda *values: sum(values), bounds={"i": (0, "I-1")})
        extents = {"i": 3, "j": 3}
        for updated, floor in (((), 25), (("s",), 28)):
            p = Program(extents, [statement], ("s",), in_place=updated, shapes={"a": (3, 11)})
            with self.subTest(in_place=updated):
                self.assertEqual(p.enumerated_images, tuple(("s", access) for access in shifted))
                self.assertEqual([p.image_size("s", access) for access in shifted], [ImageSize(addresses=6, formula=False)] * 9)
                self.assertEqual(p.image_size("s", statement.output), ImageSize(addresses=3, formula=True))
                self.assertEqual((p.compulsory, floor_by_rule({"s": statement}, extents, ("s",), updated, {"a": (3, 11)})), (floor, floor))

    def test_a_triangular_syrk_reads_its_matrix_once_through_two_accesses(self):
        # C[i,j] += A[i,k]·A[j,k] over j <= i, C updated in place: each access of A covers the whole square, i being free to
        # take max(j, k), so their union is A once, N², found by inclusion and exclusion over the two images and their
        # intersection, each a count on copies of the domain; C's triangle is read at its first step and stored, N(N+1).
        triangular = Statement(Access("A", "ik"), Access("A", "jk"), Access("C", "ij"), "k", bounds={"j": (0, "i+1")})
        for n in (4, 6):
            p = Program({"i": n, "j": n, "k": n}, [triangular], ("C",), in_place=("C",))
            with self.subTest(n=n):
                self.assertEqual((p.compulsory, p.enumerated_images), (n * n + n * (n + 1), ()))
                self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)).traffic, p.compulsory)

    def test_on_random_programs_reading_one_array_through_several_accesses_the_floor_is_the_rule_applied_address_by_address(self):
        # One square array a is read through two or three accesses of one ruled statement, the same selection twice or
        # different ones, by a rectangular and a ruled statement, and updated in place off its diagonal by a ruled statement
        # that reads it through another access; readers are declared before and after the writer. The independent reference
        # lists each statement's nest by plain loops and applies the floor's rule address by address to every array. The floor
        # is that count, each union and difference of images being inclusion and exclusion over intersections counted on
        # copies of the domains, and statement order's replayed traffic is at least the floor.
        random = Random(23)
        checked = 0
        while checked < 300:
            n = random.randint(1, 4)
            extents = {"i": n, "j": n}
            reads = [Access("a", random.choice(("ij", "ji"))) for _ in range(random.randint(2, 3))]
            bounds = {axis: tuple(random_bound(random, outer, "ij") for _ in range(2)) for axis, outer in (("i", ""), ("j", "i")) if random.random() < 0.8}
            ruled = (Statement(reads[0], reads[1], Access("s", "i"), "j", bounds=bounds) if len(reads) == 2
                     else Statement(output=Access("s", "i"), operands=tuple(reads), reduction="j", bounds=bounds))
            members = {"s": ruled}
            if random.random() < 0.6:
                window = {"j": (0, random.choice(("i+1", "i+2", "I", "J", "2")))} if random.random() < 0.5 else None
                members["r"] = Statement(Access("a", "ij"), Access("u", "j"), Access("r", "i"), "j", bounds=window)
            if random.random() < 0.6:
                members["w"] = Statement(Access("a", "ji"), Access("c", ""), Access("a", "ij"), "",
                                         bounds={"j": (0, "i"), "i": tuple(random_bound(random, "", "ij") for _ in range(2))})
            if "w" in members and random.random() < 0.7:
                members["t"] = Statement(Access("a", "ij"), Access("d", "j"), Access("t", "i"), "j")
            before = [name for name in ("r", "s") if name in members]
            random.shuffle(before)
            names = [*before, *(["w"] if "w" in members else []), *(["t"] if "t" in members else [])]
            statements = {members[name].output.name: members[name] for name in names}
            in_place = ("s", "a") if "w" in members else ("s",)
            outputs = tuple(members[name].output.name for name in names)
            try:
                p = Program(extents, list(statements.values()), outputs, in_place=in_place)
            except ValueError:
                continue  # A rule whose bounds cannot be ordered: the declaration is refused, nothing is claimed of it.
            checked += 1
            with self.subTest(names=names, extents=extents, bounds={name: statement.bounds for name, statement in statements.items()}):
                self.assertEqual(p.compulsory, floor_by_rule(statements, extents, outputs, in_place))
                self.assertLessEqual(p.compulsory, replay(p, None, p.total_words, trace_in_statement_order(p)).traffic)

    def test_a_projection_refused_on_two_axes_is_enumerated_exactly_and_the_access_is_listed(self):
        # s runs from p+o-2 with o from p: eliminating o against the upper bound it gives s leaves s-2p+2 >= 0, which
        # names two axes with a non-unit coefficient and no bound on one of them gives, so b[s]'s projection is
        # refused and its image is enumerated, exactly: s takes every value below S here. The other two accesses are
        # counted. Over a box small enough the same condition is settled and the image is a count.
        statement = Statement(output=Access("out", "p"), operands=(Access("a", "po"), Access("b", "s")), reduction="os",
                              bounds={"s": ("p+o-2", "S"), "o": ("p", "O")})
        p = Program({"p": 4, "o": 4, "s": 4}, [statement], ("out",), in_place=("out",))
        self.assertEqual([p.image_size("out", access) for access in statement.accesses], [ImageSize(addresses=9, formula=True), ImageSize(addresses=4, formula=False), ImageSize(addresses=3, formula=True)])
        self.assertEqual(p.enumerated_images, (("out", Access("b", "s")),))
        self.assertEqual(Program({"p": 2, "o": 2, "s": 2}, [statement], ("out",), in_place=("out",)).enumerated_images, ())

    def test_an_enumerated_image_runs_over_the_array_of_its_access_not_that_of_the_statement(self):
        # The refused projection of b[s] with b of ten words behind a four-word output: the enumeration keeps each address
        # of b's own array that a point selects, all ten here since s runs to its extent, where the output's shape cut the
        # count to four. A scalar output, of no shape to index, raised instead of answering; its rank-one operand is sized
        # too. Each image equals the addresses the statement's points select through the access.
        for output, reduction, images in (
            (Access("out", "p"), "os", [ImageSize(addresses=10, formula=True), ImageSize(addresses=10, formula=False), ImageSize(addresses=4, formula=True), ImageSize(addresses=4, formula=True)]),
            (Access("out", ""), "pos", [ImageSize(addresses=10, formula=True), ImageSize(addresses=10, formula=False), ImageSize(addresses=1, formula=True), ImageSize(addresses=1, formula=True)]),
        ):
            statement = Statement(output=output, operands=(Access("a", "po"), Access("b", "s"), output), reduction=reduction,
                                  function=lambda *values: sum(values), bounds={"s": ("p+o-2", "S"), "o": ("p", "O")})
            p = Program({"p": 4, "o": 4, "s": 10}, [statement], ("out",), in_place=("out",))
            with self.subTest(output=output.axes):
                self.assertEqual([p.image_size("out", access) for access in statement.accesses], images)
                self.assertEqual(p.enumerated_images, (("out", Access("b", "s")),))
                self.assertEqual([size.addresses for size in images],
                                 [len({p.words(q)[position] for q in p.points("out")}) for position in range(len(statement.accesses))])
