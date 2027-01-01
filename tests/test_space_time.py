"""Check stencil coefficients, arbitrary subsets and finite physical replay."""

from itertools import combinations
import unittest

from deinsum import (
    Access, Program, RepeatedAssignments, Statement, analyze_space_time, incoming_versions, jacobi1d,
)


def stencil(width, offsets):
    """Build a renamed periodic declaration with nonstandard spatial offsets."""
    radius = max(map(abs, offsets))
    programs = []
    for src, dest in (("u", "v"), ("v", "u")):
        s = Statement(output=Access(dest, "q", offsets=(radius,)),
                      operands=tuple(Access(src, "q", offsets=(radius+d,)) for d in offsets),
                      reduction="", function=sum_values)
        programs.append(Program({"q": width}, (s,), (dest,), in_place=(dest,),
                                shapes={"u": (width+2*radius,), "v": (width+2*radius,)},
                                dimension_aliases={"q": "W"}))
    return RepeatedAssignments(tuple(programs), 2, ("u",))


def sum_values(*values):
    """Add the declared stencil inputs."""
    return sum(values)


class SpaceTimeTests(unittest.TestCase):
    def test_derived_coefficients_and_finite_corrections(self):
        cert = analyze_space_time(jacobi1d(102, 100))
        self.assertEqual(cert.offsets, (-1, 0, 1))
        self.assertEqual(cert.cap.enclosure({"X": 20}), (100, 100))
        self.assertEqual(cert.intensity.enclosure({"S": 10}), (10, 10))
        self.assertEqual(cert.term.enclosure({"M": 100, "T": 100, "S": 10}), (2000, 2000))
        bound = cert.finite_bound(10)
        self.assertEqual((bound.bulk_width, bound.bulk_work, bound.count.cap, bound.count.value), (60, 12000, 90, 1330))
        self.assertEqual(cert.finite_bound(204).count.value, 204)
        self.assertEqual(cert.finite_bound(10, budget=21).count.cap, 100)

    def test_fixed_boundaries_cannot_be_charged_as_fresh_versions_each_time(self):
        program = jacobi1d(4, 10)
        cert = analyze_space_time(program)
        points = frozenset(program.points())
        self.assertEqual(len(incoming_versions(program, points)), 6)
        self.assertGreater(len(points), cert.phase_cap(6))
        self.assertFalse(cert.bulk_points(points, 6))
        self.assertEqual(cert.finite_bound(8).count.value, 8)

    def test_arbitrary_phase_subsets_with_gaps_and_boundary_components(self):
        for program in (jacobi1d(62, 2), stencil(100, (-2, 0, 2))):
            cert = analyze_space_time(program)
            # Include a boundary component, isolated middle columns and
            # two neighbouring columns at successive times.
            mid = cert.width // 2
            candidates = [p for p in program.points() if
                          (p.sweep < 2 and p.point.indices[0] in (0, mid, mid+1, mid+2))
                          or (p.sweep >= 2 and p.point.indices[0] == mid)]
            saw_nonempty_bulk = False
            for size in range(1, len(candidates)+1):
                for phase in combinations(candidates, size):
                    budget = len(incoming_versions(program, phase))
                    cols = {p.point.indices[0] for p in phase}
                    self.assertLessEqual(len(cols), budget)
                    bulk = cert.bulk_points(phase, budget)
                    saw_nonempty_bulk |= bool(bulk)
                    self.assertLessEqual(len(bulk), cert.phase_cap(budget))
            self.assertTrue(saw_nonempty_bulk)
        self.assertEqual(analyze_space_time(stencil(100, (-2, 0, 2))).radius, 2)
        self.assertEqual(analyze_space_time(stencil(100, (0, 1))).expansion, 1)

    def test_reject_unproved_geometry_or_missing_final_sweep(self):
        p = jacobi1d(6, 2)
        with self.assertRaisesRegex(ValueError, "last sweep"):
            analyze_space_time(RepeatedAssignments(p.period, 2, ("B",)))
        with self.assertRaisesRegex(ValueError, "centre"):
            analyze_space_time(stencil(10, (-1, 1)))

