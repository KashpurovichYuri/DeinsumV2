"""Verify the shared-budget proof against independent phase sets and traces."""

from dataclasses import replace
from itertools import combinations
import unittest

from deinsum import (
    Move, Point, analyze_joint_products, emit_moves_for_grouped_updates, fusion,
    group_counts, polybench_three_mm, replay, three_mm, two_mm,
)


class JointProductsTests(unittest.TestCase):
    def test_symbolic_terms_and_scope(self):
        for p, n, a in ((two_mm(8,8,8,8), 4, 64),
                        (polybench_three_mm(8,8,8,8,8), 6, 128),
                        (three_mm(8,8,8,8,8), 6, 128)):
            q = analyze_joint_products(p, dimensions=dict.fromkeys(p.extents, "N"))
            self.assertEqual(str(q.term), f"({n}*N^3)*S^(-1/2)")
            self.assertEqual(q.finite_bound(8).artificial, a)
            self.assertTrue(q.scope.covers(frozenset()))
            self.assertFalse(q.scope.covers(frozenset({"X"})))
            self.assertGreater(q.finite_bound(8).value, group_counts(p, tuple(p.statements), 8)[0].value)

    def test_arbitrary_subsets(self):
        for p in (two_mm(2,2,2,2),polybench_three_mm(2,2,2,2,2),three_mm(2,2,2,2,2)):
            # Include points from each statement, including phase sets not themselves schedules.
            points = tuple(pt for name in p.statements for pt in tuple(p.points(name))[:4])
            for size in range(1,len(points)+1):
                for chosen in combinations(points,size):
                    union = {w for pt in chosen for w in p.words(pt)}
                    self.assertLessEqual(27*size**2, len(union)**3)

    def test_finite_bound_and_phase_marks_against_legal_trace(self):
        for p in (two_mm(4,5,3,6), polybench_three_mm(4,5,3,6,7),three_mm(4,5,3,6,7)):
            proof = analyze_joint_products(p)
            trace = tuple(emit_moves_for_grouped_updates(p, [(pt,) for name in p.statements for pt in p.points(name)]))
            measured = replay(p,None,p.total_words,trace,recomputation=False)
            s = measured.peak
            for budget in (s+1, 2*s, 3*s):
                marks, points, created = 0, [], set()
                for op in trace:
                    first = isinstance(op,Point) and p.words(op)[-1] not in created
                    mark = isinstance(op,Move) and op.action == "load" or first
                    if mark and marks == budget-s:
                        self.assertLessEqual(len({w for pt in points for w in p.words(pt)}),budget)
                        self.assertLessEqual(27*len(points)**2,budget**3)
                        marks, points = 0, []
                    marks += mark
                    if isinstance(op,Point):
                        points.append(op)
                        created.add(p.words(op)[-1])
                self.assertLessEqual(27*len(points)**2,budget**3)
                self.assertLessEqual(proof.finite_bound(s,budget=budget).value,measured.traffic)
            self.assertLessEqual(proof.finite_bound(s).value,measured.traffic)

    def test_refuse_other_graphs_and_forged_certificate(self):
        with self.assertRaisesRegex(ValueError,"not a fresh"):
            analyze_joint_products(fusion(2,2,2))
        q = analyze_joint_products(two_mm(3,4,5,6))
        with self.assertRaisesRegex(ValueError,"disagrees"):
            replace(q,shared=()).finite_bound(8)
