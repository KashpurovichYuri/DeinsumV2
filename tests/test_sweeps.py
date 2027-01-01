"""Verify both Jacobi sweeps, source versions and translated input projections."""

from fractions import Fraction as F
from itertools import combinations
import unittest

from deinsum import (Access, Point, Program, Statement, SweepPoint, Word, jacobi1d,
                     translated_inputs)


class SweepTests(unittest.TestCase):
    def test_jacobi_matches_plain_source_loops_with_independent_boundaries(self):
        for n in (3, 4, 7):
            for t in (1, 2, 5):
                with self.subTest(n=n, t=t):
                    a = [F(i*i+3, 7) for i in range(n)]
                    b = [F(100-i*3, 11) for i in range(n)]
                    original = dict(A=a[:], B=b[:])
                    p = jacobi1d(n, t)
                    for _ in range(t):
                        for i in range(1, n-1):
                            b[i] = F(33333, 100000)*(a[i-1]+a[i]+a[i+1])
                        for i in range(1, n-1):
                            a[i] = F(33333, 100000)*(b[i-1]+b[i]+b[i+1])
                    self.assertEqual(p.evaluate(original), {"A": a})
                    self.assertEqual(p.work, 2*(n-2)*t)
                    self.assertEqual(p.symbolic_work().evaluate(dict(M=n-2, T=t)), p.work)
                    self.assertEqual(len(list(p.points())), p.work)

    def test_versions_follow_physical_buffer_writers_not_synthetic_time_arrays(self):
        p = jacobi1d(5, 4)
        last = {}
        for update in p.points():
            q = p.period[update.sweep % 2]
            words = q.words(update.point)
            self.assertEqual(p.sources(update), tuple(last.get(w, w) for w in words[:-1]))
            last[words[-1]] = update
        self.assertEqual(p.sources(SweepPoint(7, Point("A", (0,))))[0], Word("B", (0,)))
        self.assertEqual(p.sources(SweepPoint(6, Point("B", (2,))))[-1], Word("A", (4,)))
        self.assertEqual(p.sources(SweepPoint(7, Point("A", (0,))))[1], SweepPoint(6, Point("B", (0,))))
        with self.assertRaisesRegex(ValueError, "sweep index"):
            p.sources(SweepPoint(8, Point("B", (0,))))

    def test_translated_input_minimum_applies_to_every_update_subset(self):
        p = jacobi1d(8, 1)
        for program in p.period:
            name, = program.statements
            projection, = translated_inputs(program, name)
            self.assertEqual(projection.offsets, (0, 1, 2))
            points = list(program.points(name))
            for size in range(1, len(points)+1):
                for subset in combinations(points, size):
                    addresses = {w for point in subset for w in program.words(point)[:-1]}
                    self.assertGreaterEqual(len(addresses), projection.minimum(size))
                # Contiguous positions attain the minimum, regardless of translation.
                self.assertEqual(len({w for point in points[:size] for w in program.words(point)[:-1]}),
                                 projection.minimum(size))

    def test_nonconsecutive_translations_use_count_not_offset_span(self):
        p = Program(dict(i=5), (Statement(output=Access("O", "i"),
                    operands=(Access("I", "i"), Access("I", "i", offsets=(2,))),
                    reduction="", function=lambda a,b:a+b),), ("O",), shapes={"I":(7,)})
        projection, = translated_inputs(p, "O")
        self.assertEqual(projection.minimum(3), 4)
        self.assertEqual(len({w for i in (0,2,4) for w in p.words(Point("O",(i,)))[:-1]}), 4)
