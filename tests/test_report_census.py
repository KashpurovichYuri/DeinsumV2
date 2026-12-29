"""Run the report's census at a small size and hold what it checks."""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from deinsum import analyze_io
from papers.notes import report_census


class ReportCensusTests(unittest.TestCase):
    def test_the_census_answers_on_every_accepted_declaration_at_a_small_size(self):
        # The named examples the report once raised on, GEMM below and at its first fitting capacity and the scalar sum no order
        # fits, then forty accepted random declarations of seed 7, general and same-statement, each at its capacities: no
        # report raises, each claim is the floor's where the certificate names evidence that nothing runs, and the declarations
        # accepted cover every feature whose capacity term is not derived, a program with no input and an unread intermediate.
        # The examples give 25 reports, their capacities deduplicated: each is analyzed at one below and at the fewest words an
        # update needs, half its words and all of them, which comes to 3, 2, 4, 4, 4, 4 and 4 for the seven (the shifted output
        # takes 2, 3 and 7, its half meeting its fewest; the scalar 0 and 1). The counts of the draws are the census's
        # fingerprint, a regression guard on the generator's stream and the model's refusals and not an independent source: a
        # change in either moves them, and the ticket that caused it explains the move.
        output = StringIO()
        with redirect_stdout(output):
            status = report_census.main(["--size", "40", "--seed", "7"])
        text = output.getvalue()
        self.assertEqual(status, 0, text)
        self.assertIn("examples 7, reports 25, no raise", text)
        self.assertIn("census: seed 7, 40 accepted of 50 drawn, 9 refused", text)
        self.assertNotIn("A REPORT RAISED", text)
        for kind in ("update in place", "ruled domain", "offsets", "several operands", "one operand", "positional form", "same-statement read",
                     "intermediate", "unread intermediate", "no input", "several statements"):
            self.assertRegex(text, rf"[:,] {kind} \d+")  # An entry of the tally, not the tail of another's name.
        self.assertIn("phase count of C 1", text)  # A count above the floor, claimed where a trace fits.
        self.assertRegex(text, r"no trace fits: Infeasible \d+, Miss \d+")
        self.assertRegex(text, r"candidate: Candidate \d+, Infeasible \d+, NoFit \d+")

    def test_a_report_that_raises_is_named_with_its_declaration_and_fails_the_census(self):
        # The census's own failure mode: a report that raises on an accepted declaration prints the declaration, its accesses
        # with their offsets, and the capacity, and the exit status is nonzero, as the record of a defect needs.
        real = analyze_io

        def raising(program, capacity, **options):
            """Raise on the program with no input, as a defect of the report would."""
            if not program.inputs:
                raise RuntimeError("a defect of the report")
            return real(program, capacity, **options)

        output = StringIO()
        with patch.object(report_census, "analyze_io", raising), redirect_stdout(output):
            status = report_census.main(["--size", "1", "--seed", "7"])
        self.assertEqual(status, 1)
        self.assertIn("examples 7, reports 4, a report raised", output.getvalue())
        self.assertIn("x = x*x from the free zero, no input: extents {}; x[]+=(x[], x[]) over ''", output.getvalue())
        self.assertIn("at 0 words", output.getvalue())
        self.assertIn("RuntimeError: a defect of the report", output.getvalue())

    def test_a_declaration_is_spelled_with_its_offsets(self):
        # The shifted output is spelled as the model spells it, O[j+1], so a raising report names the access that caused it.
        self.assertIn("O[j+1]+=(A[i], A[j]) over 'i'", report_census.spelled(report_census.EXAMPLES[0][1]))
