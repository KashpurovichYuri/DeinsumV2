"""Run the rows' enumeration program at its small extents and check that a differing nest is reported."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from deinsum import Word, gemm
from papers.notes import table2_rows


class Table2RowsTests(unittest.TestCase):
    def test_every_row_and_control_matches_the_ledger_of_its_plain_nest(self):
        # The program walks each declaration's plain nest, PolyBench's loops where the row follows them, and compares the declaration's points, addresses,
        # reads' producing updates, chains and work with the walk's ledger. Every answer matches. The lines asserted are the program's fingerprint: the
        # counts come from its own loops, the comparison being the independent check.
        output = StringIO()
        with redirect_stdout(output):
            status = table2_rows.main(["table2_rows.py"])
        self.assertEqual(status, 0)
        self.assertIn("20 declarations compared, 0 differences.", output.getvalue())
        for line in (
            "gemm 2x3x4: 24 points, 72 addresses, 72 reads with their producing updates, 6 chains, work 24; C in ijk for the source's ikj",
            "lu 5: 30 points, 120 addresses, 90 reads with their producing updates, 25 chains, work 30; A in kij for the source's ijk",
            "cholesky 5: 10 points, 40 addresses, 30 reads with their producing updates, 25 chains, work 10",
            "right-looking cholesky 5: 20 points, 80 addresses, 60 reads with their producing updates, 25 chains, work 20",
            "triangular syrk 3x4, the diagonal: 30 points, 90 addresses, 90 reads with their producing updates, 16 chains, work 30; C in ijk for the source's ikj",
            "uneven split 4 by 2: 13 points, 39 addresses, 39 reads with their producing updates, 4 chains, work 13",
            "short inner 6, the empty domain: 6 points, 18 addresses, 18 reads with their producing updates, 6 chains, work 6",
        ):
            with self.subTest(line=line):
                self.assertIn(line, output.getvalue())

    def test_a_nest_reading_another_address_or_skipping_a_point_is_named(self):
        # A nest reading A[k,i] where gemm reads A[i,k] is named at its first point, with both addresses; one skipping a point of C's chain is
        # named by the statement's points and the address's chain.
        def transposed(i, j, k):
            """Walk gemm's loops reading A transposed."""
            for a in range(i):
                for c in range(k):
                    for b in range(j):
                        yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (c, a)), Word("B", (c, b)))

        def shortened(i, j, k):
            """Walk gemm's loops without the last step of each chain."""
            for a in range(i):
                for c in range(k - 1):
                    for b in range(j):
                        yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("B", (c, b)))

        _, differences = table2_rows.compare(gemm(2, 3, 4), transposed(2, 3, 4), {"C": "ikj"})
        self.assertIn("C at {'i': 0, 'j': 0, 'k': 1}: words (Word(array='A', indices=(0, 1)), Word(array='B', indices=(1, 0)), "
                      "Word(array='C', indices=(0, 0))) against the nest's (Word(array='A', indices=(1, 0)), Word(array='B', indices=(1, 0)), "
                      "Word(array='C', indices=(0, 0)))", differences)
        _, differences = table2_rows.compare(gemm(2, 3, 4), shortened(2, 3, 4), {"C": "ikj"})
        self.assertIn("C: work 24 and 24 points against the nest's 18", differences)
        self.assertIn("C: the points differ from the nest's", differences)
        self.assertIn("Word(array='C', indices=(0, 0)): a chain of 4 against the nest's 3", differences)
