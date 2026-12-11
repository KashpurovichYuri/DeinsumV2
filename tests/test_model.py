"""Check which addresses, value versions and reduction order a declaration specifies."""

from dataclasses import replace
from itertools import product
import unittest

from deinsum import (
    Access, Point, Program, Statement, Word, emit_moves_for_grouped_updates,
    fusion, replay, schedule_in_statement_order,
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
            (h, replace(y, left=Access("h", "ji"))),  # incompatible extents
            (h, replace(y, reduction="i")),  # free and reduced axis coincide
        ):
            with self.subTest(statements=statements), self.assertRaises(ValueError):
                Program(basic.extents, statements, ("y",))

    def test_reduction_order_independent_of_domain_order(self):
        s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        p = Program(dict(i=2, j=3), [s], ("s",))
        order = [Point("s", (i, j)) for j, i in product(range(3), range(2))]
        self.assertEqual(p.sources(order[2])[-1], order[1])
        inputs = {"a": [[1, 2, 3], [4, 5, 6]], "b": [[1, 0], [0, 2], [3, 0]]}
        run = replay(p, inputs, 3, emit_moves_for_grouped_updates(p, [order]))
        self.assertEqual(run.outputs, {"s": 20})
        self.assertEqual(replay(p, inputs, 3, schedule_in_statement_order(p)), run)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, inputs, 3, emit_moves_for_grouped_updates(p, [p.points("s")]))
