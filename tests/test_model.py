"""Check which addresses, value versions and reduction order a declaration specifies."""

from dataclasses import replace
from itertools import product
import unittest

from deinsum import (
    Access, Point, Program, Statement, Word, emit_moves_for_grouped_updates,
    fusion, gemm, mttkrp, replay, schedule_in_statement_order,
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
            (h, replace(y, left=Access("h", "ji"))),  # transposed read of a non-square tensor
            (h, replace(y, reduction="i")),  # free and reduced axis coincide
        ):
            with self.subTest(statements=statements), self.assertRaises(ValueError):
                Program(basic.extents, statements, ("y",))
        for axes in (None, 7):
            with self.subTest(axes=axes), self.assertRaisesRegex(ValueError, "invalid access"):
                Program(basic.extents, [h, replace(y, left=Access("h", axes))], ("y",))

    def test_every_access_of_a_tensor_requires_the_same_ordered_shape(self):
        basic = fusion(2, 3, 5)
        h, y = basic.statements.values()
        z = Statement(Access("T", "ijl"), Access("v", "l"), Access("z", "ij"), "l")
        with self.assertRaisesRegex(ValueError, "but T has shape"):
            Program(dict(basic.extents, l=4), [h, y, z], ("y", "z"))

    def test_matrix_square_uses_two_access_maps_into_one_stored_input(self):
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        p = Program(dict(i=2, j=2, k=2), [square], ("C",))
        run = replay(p, {"A": [[1, -2], [3, 4]]}, 8, schedule_in_statement_order(p))
        self.assertEqual(run.outputs, {"C": [[-5, -10], [15, 10]]})
        self.assertEqual((run.reads, run.writes), (4, 4))

    def test_widest_update_names_an_update_needing_the_most_distinct_words(self):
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
            point, words = p.widest_update(statement.output.name)
            with self.subTest(statement=statement, extents=extents):
                self.assertEqual(words, expected)
                self.assertEqual(len(set(p.words(point))), len(words))  # The witness really needs them.
                self.assertEqual(max(len(set(p.words(q))) for q in p.points(statement.output.name)), len(words))  # And none needs more.

    def test_widest_update_costs_no_visit_of_the_domain(self):
        square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        p = Program(dict(i=10**9, j=10**9, k=10**9), [square], ("C",))
        self.assertEqual(p.widest_update("C")[1], (Word("A", (0, 1)), Word("A", (1, 0)), Word("C", (0, 0))))

    def test_a_later_access_may_permute_a_square_tensors_axes_and_reads_the_transposed_element(self):
        basic = fusion(3, 3, 2)
        h, y = basic.statements.values()
        p = Program(basic.extents, [h, replace(y, left=Access("h", "ji"))], ("y",))
        self.assertEqual(p.tensors["h"].shape, (3, 3))
        tensor = [[[1 + (i * 3 + j) * 2 + k for k in range(2)] for j in range(3)] for i in range(3)]
        v, w = [2, -1], [3, -2, 4]
        hh = [[sum(x * z for x, z in zip(row, v)) for row in plane] for plane in tensor]
        intended = [sum(hh[i][j] * w[j] for j in range(3)) for i in range(3)]
        transposed = [sum(hh[j][i] * w[j] for j in range(3)) for i in range(3)]
        self.assertNotEqual(intended, transposed)
        run = replay(p, {"T": tensor, "v": v, "w": w}, 40, schedule_in_statement_order(p))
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
        self.assertEqual(replay(p, inputs, 3, schedule_in_statement_order(p)), run)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, inputs, 3, emit_moves_for_grouped_updates(p, [p.points("s", traversal="ij")]))
