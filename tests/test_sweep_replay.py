"""Verify strict repeated-assignment traces without sweep barriers."""

import unittest

from deinsum import (Move, Point, SweepPoint, Word, analyze_space_time, incoming_versions,
                     jacobi1d, replay_sweeps, trace_sweeps)


class SweepReplayTests(unittest.TestCase):
    def test_numerical_interleaving_and_all_retained(self):
        p = jacobi1d(6, 3)
        inputs = {"A": list(range(6)), "B": list(range(11, 17))}
        reference = p.evaluate(inputs)
        wavefront = sorted(p.points(), key=lambda u: (u.sweep+u.point.indices[0], u.sweep))
        for order in (None, wavefront):
            for capacity in (4, 6, 12):
                with self.subTest(order=order is None, capacity=capacity):
                    r = replay_sweeps(p, inputs, capacity, trace_sweeps(p, capacity, order))
                    self.assertEqual(r.outputs, reference)
                    self.assertLessEqual(r.peak, capacity)
                    self.assertGreaterEqual(r.traffic, analyze_space_time(p).finite_bound(capacity).count.value)
                    if capacity == 12:
                        self.assertEqual((r.reads,r.writes), (8,4))

    def test_nontrivial_bulk_bound_and_actual_phases(self):
        p = jacobi1d(62, 30)
        cert = analyze_space_time(p)
        bound = cert.finite_bound(4).count
        self.assertGreater(bound.value, bound.compulsory)
        trace = list(trace_sweeps(p, 4))
        run = replay_sweeps(p, None, 4, trace)
        self.assertGreaterEqual(run.traffic, bound.value)
        phase, marks, bulk_total = [], 0, 0
        for op in trace:
            if isinstance(op, Move) and op.action in ("load", "store"):
                marks += 1
            elif isinstance(op, SweepPoint):
                phase.append(op)
            if marks == bound.budget-bound.capacity:
                self.assertLessEqual(len(incoming_versions(p, phase)), bound.budget)
                bulk = cert.bulk_points(phase, bound.budget)
                self.assertLessEqual(len(bulk), bound.cap)
                bulk_total += len(bulk)
                marks, phase = 0, []
        bulk = cert.bulk_points(phase, bound.budget)
        self.assertLessEqual(len(bulk), bound.cap)
        self.assertEqual(bulk_total+len(bulk), cert.finite_bound(4).bulk_work)

    def test_invalid_flow_overwrite_and_missing_output_are_rejected(self):
        p = jacobi1d(6, 2)
        # A first B update at column 0 then A column 0 before B column 1
        # would destroy its A input even if the value were saved.
        first = SweepPoint(0, Point("B", (0,)))
        overwrite = SweepPoint(1, Point("A", (0,)))
        with self.assertRaisesRegex(ValueError, "overwrite before earlier readers"):
            replay_sweeps(p, None, 12, [*(Move("load", Word("A", (i,))) for i in (0,1,2)), first, overwrite])
        with self.assertRaisesRegex(ValueError, "source version"):
            replay_sweeps(p, None, 12, [first])
        trace = list(trace_sweeps(p, 12))
        with self.assertRaisesRegex(ValueError, "unstored final"):
            replay_sweeps(p, None, 12, trace[:-1])
        with self.assertRaisesRegex(ValueError, "repeated sweep"):
            replay_sweeps(p, None, 12, trace[:4]+[first]+trace[4:])


if __name__ == "__main__":
    unittest.main()
