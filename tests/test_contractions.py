"""Check declaration, graph, schedules and values through the public interface."""

from dataclasses import replace
from itertools import product
import unittest

from contractions.examples import TINY_WITNESS, fused, materialized, two_stage
from contractions.exact import search_threshold
from contractions.model import Access, Move, Point, Program, Statement, Word
from contractions.replay import replay
from contractions.schedules import ordered_trace
from gemm.model import Access as GemmAccess, Gemm, GemmStatement


def problem(I, J, K):
    tensor = [[[1 + (i * J + j) * K + k for k in range(K)] for j in range(J)] for i in range(I)]
    v = [(-1)**k * (2 - k) for k in range(K)]
    w = [(-1)**j * (3 - j) for j in range(J)]
    h = [[sum(x * z for x, z in zip(row, v)) for row in plane] for plane in tensor]
    return {"T": tensor, "v": v, "w": w}, [sum(x * z for x, z in zip(row, w)) for row in h]


class OrderedContractions(unittest.TestCase):
    def test_common_gemm_declaration(self):
        for right in [GemmAccess("B", "kj"), GemmAccess("BT", "jk")]:
            p = Gemm(2, 3, 5, GemmStatement(right=right)).program
            groups = p.address_groups(p.points("C"))
            self.assertEqual([sum(w.array == n for w in groups) for n in p.tensors], [10, 15, 6])
            coords = (4, 2) if right.axes == "kj" else (2, 4)
            self.assertEqual(p.words(Point("C", (1, 2, 4)))[1], Word(right.name, coords))
            tiny = Gemm(2, 2, 2, GemmStatement(right=right)).program
            result = search_threshold(tiny)
            self.assertEqual((result.capacity, result.legal_orders), (6, 2520))
            B = [[5, 7], [6, 8]] if right.axes == "jk" else [[5, 6], [7, 8]]
            run = replay(tiny, {"A": [[1, 2], [3, 4]], right.name: B}, 6, ordered_trace(tiny, [result.order]))
            self.assertEqual((run.outputs, run.reads, run.writes, run.peak), ({"C": [[19, 22], [43, 50]]}, 8, 4, 6))

    def test_projections_and_versions(self):
        p = two_stage(2, 3, 5)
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
        basic = two_stage(2, 3, 5)
        h, y = basic.statements.values()
        for statements in (
            (y, h),  # forward read
            (h, h, y),  # two writers
            (h, replace(y, left=Access("h", "ji"))),  # incompatible extents
            (h, replace(y, reduction="i")),  # free and reduced axis coincide
        ):
            with self.subTest(statements=statements), self.assertRaises(ValueError):
                Program(basic.extents, statements, ("y",))

    def test_two_hand_schedules(self):
        for I, J, K in [(2, 2, 2), (2, 3, 5), (1, 1, 1)]:
            p = two_stage(I, J, K)
            inputs, expected = problem(I, J, K)
            for schedule in [materialized, fused]:
                with self.subTest(extents=(I, J, K), schedule=schedule.__name__):
                    run = replay(p, inputs, J + K + 3, schedule(p))
                    self.assertEqual(run.outputs, {"y": expected})
                    extra = I * J if schedule is materialized else 0
                    self.assertEqual((run.reads, run.writes), (I * J * K + J + K + extra, I + extra))
                    if I == J == K == 2:
                        self.assertEqual(run.peak, 4 if schedule is materialized else 7)

    def test_partial_intermediate_and_live_drop(self):
        p = two_stage(1, 1, 2)
        inputs, _ = problem(1, 1, 2)
        order = [*p.points("h"), *p.points("y")]
        trace = list(ordered_trace(p, [order]))
        h = Word("h", (0, 0))
        first = trace[:trace.index(order[0]) + 1]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, inputs, 5, [*first, Move("load", Word("w", (0,))), order[-1]])
        for point in order[:-1]:
            before_consumer = trace[:trace.index(point) + 1]
            with self.assertRaisesRegex(ValueError, "unsaved live"):
                replay(p, inputs, 5, [*before_consumer, Move("drop", h)])
        split = ordered_trace(p, [[order[0]], order[1:]])
        self.assertEqual(replay(p, inputs, 5, split).outputs, replay(p, inputs, 5, trace).outputs)

    def test_intermediate_with_two_consumers_and_required_store(self):
        basic = two_stage(1, 1, 1)
        h, y = basic.statements.values()
        z = replace(y, output=Access("z", "i"))
        p = Program(basic.extents, [h, y, z], outputs=("h", "y", "z"))
        data, expected = problem(1, 1, 1)
        order = [point for name in p.statements for point in p.points(name)]
        trace = list(ordered_trace(p, [order]))
        run = replay(p, data, 5, trace)
        self.assertEqual(run.outputs, {"h": [[2]], "y": expected, "z": expected})
        internal = Program(p.extents, [h, y, z], outputs=("y", "z"))
        stop = trace.index(order[1]) + 1
        with self.assertRaisesRegex(ValueError, "unsaved live"):
            replay(internal, data, 5, [*trace[:stop], Move("drop", Word("h", (0, 0)))])

    def test_reduction_order_independent_of_domain_order(self):
        s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        p = Program(dict(i=2, j=3), [s], ("s",))
        order = [Point("s", (i, j)) for j, i in product(range(3), range(2))]
        self.assertEqual(p.sources(order[2])[-1], order[1])
        inputs = {"a": [[1, 2, 3], [4, 5, 6]], "b": [[1, 0], [0, 2], [3, 0]]}
        run = replay(p, inputs, 3, ordered_trace(p, [order]))
        self.assertEqual(run.outputs, {"s": 20})
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            replay(p, inputs, 3, ordered_trace(p, [p.points("s")]))

    def test_fixed_witness(self):
        p = two_stage(2, 2, 2)
        data, expected = problem(2, 2, 2)
        result = search_threshold(p)
        self.assertEqual((result.capacity, result.legal_orders), (6, 92400))
        for order in [result.order, TINY_WITNESS]:
            trace = list(ordered_trace(p, [order]))
            run = replay(p, data, 6, trace)
            self.assertEqual((run.outputs["y"], run.reads, run.writes, run.peak), (expected, 12, 2, 6))
            with self.assertRaisesRegex(ValueError, "capacity"):
                replay(p, data, 5, trace)
