"""Exercise the freeze's change reporting without running the large schedule families."""

from contextlib import redirect_stdout
from dataclasses import replace
from fractions import Fraction
from io import StringIO
import unittest
from unittest.mock import patch

from deinsum import BoxOrder, StatementOrder, analyze_io, gemm, mttkrp
from papers.notes import sequential_controls as controls


class SequentialControlsTests(unittest.TestCase):
    def test_exact_fractional_change_and_removed_control_count_against_the_total(self):
        half_more = Fraction(6145, 2)
        measured = {"fused": {"term": controls.enclosed_value((half_more, half_more)), "budget": 20, "new": None}}
        frozen = {"fused": {"term": 3072, "budget": 20}, "removed": {"cost": 14}}
        matches, changes = controls.compare(measured, frozen)
        self.assertEqual(matches, 1)
        self.assertEqual(changes, [
            ("fused", "new", "not frozen", None),
            ("fused", "term", 3072, half_more),
            ("removed", "cost", 14, "no longer derived"),
        ])

    def test_losing_the_only_fitting_family_names_the_change_and_continues(self):
        # Restrict the family to statement order. At five words it misses; the next control still runs.
        report = analyze_io(gemm(2, 2, 2), 5)
        reuse, = report.strategies
        limited = replace(report, strategies=(replace(reuse, orders=(StatementOrder(release=True),)),))
        following = analyze_io(gemm(1, 1, 1), 1)
        output = StringIO()
        with patch.object(controls, "analyze_io", side_effect=[limited, following]), redirect_stdout(output):
            status = controls.main(["sequential_controls.py", "GEMM 2^3 at S=5", "GEMM 1^3 at S=1"])
        self.assertEqual(status, 1)
        self.assertIn("MOVED  GEMM 2^3 at S=5 | selected order (traffic, peak, updates) | frozen (16, 4, 8) | now NoFit", output.getvalue())
        self.assertIn("update proved infeasible: True", output.getvalue())
        self.assertIn("5 of 6 quantities match", output.getvalue())

    def test_a_default_only_cut_change_survives_the_strict_measurement(self):
        # Supply the known winner under both rules, but restore the closure tile only on the default report.
        program = mttkrp(8, 2, 8, 8)
        winner = BoxOrder("u", {"i": 8, "l": 4}, supply="x", hold={"w": "jk"}, within_step="li")
        reports = []
        for rule in (True, False):
            report = analyze_io(program, 64, recomputation=rule)
            reuse = replace(report.strategies[0], orders=(StatementOrder(release=True), winner))
            x, u, pair = report.groups
            if rule:
                pair = replace(pair, tile=replace(pair.tile, reduction_sides={"j": 2}))
            reports.append(replace(report, groups=(x, u, pair), strategies=(reuse,)))
        name = "MTTKRP 8x2x8x8 at S=64"
        with patch.object(controls, "analyze_io", side_effect=reports):
            measured = controls.measure([name])
        _, changes = controls.compare(measured, {name: controls.FROZEN[name]})
        self.assertEqual(changes, [(name, "pair tile's reduction cut, default rule", {"k": 4}, {"j": 2})])

    def test_every_replay_under_the_strict_rule_is_labelled_strict(self):
        measured = controls.gemm_two_at()
        self.assertEqual([key for key in measured if key.endswith("(traffic, peak, updates)")], [
            "strict searched order (traffic, peak, updates)",
            "strict hand order (traffic, peak, updates)",
            "selected order (traffic, peak, updates)",
        ])

    def test_the_relabelled_control_matches_its_frozen_values(self):
        # A value moved in the measurement or in the table is seen here, not only by the reference's own run.
        self.assertEqual(controls.gemm_two_at(), controls.FROZEN["GEMM 2^3 at S=6"])

    def test_a_control_no_longer_derived_still_counts_toward_the_frozen_total(self):
        # The reference keeps one control while its frozen table keeps them all: the summary must say so.
        kept = {"GEMM 1^3 at S=1": controls.CONTROLS["GEMM 1^3 at S=1"]}
        output = StringIO()
        with patch.dict(controls.CONTROLS, kept, clear=True), redirect_stdout(output):
            status = controls.main(["sequential_controls.py"])
        self.assertEqual(status, 1)
        self.assertIn("MOVED  GEMM 2^3 at S=5 | lower bound | frozen 12 | now no longer derived", output.getvalue())
        # Every frozen quantity counts, also those of the controls no longer derived.
        self.assertIn("3 of 106 quantities match the frozen controls.", output.getvalue())

    def test_an_infeasible_update_is_named_apart_from_a_schedule_that_was_not_found(self):
        # At one word the update itself cannot fit; that is not the outcome of a family that found no order.
        measured = {}
        self.assertIsNone(controls.note_selection(measured, analyze_io(gemm(1, 1, 1), capacity=1)))
        self.assertEqual(measured["selected order (traffic, peak, updates)"], "Infeasible")

    def test_an_unknown_control_is_refused_before_anything_is_measured(self):
        with patch.object(controls, "measure") as measure:
            with self.assertRaisesRegex(ValueError, "unknown control 'no such control'; this reference holds"):
                controls.main(["sequential_controls.py", "no such control"])
        measure.assert_not_called()
