"""Run the rows' enumeration program at its small extents and check that a differing nest is reported."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from deinsum import Access, Program, Statement, Word, gemm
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
        self.assertIn("21 declarations compared, 0 differences.", output.getvalue())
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

        _, differences = table2_rows.compare(gemm(2, 3, 4), transposed(2, 3, 4), {"C": "ikj"}, table2_rows.NestContract(("A", "B"), ("C",), ("C",)))
        self.assertIn("C at {'i': 0, 'j': 0, 'k': 1}: words (Word(array='A', indices=(0, 1)), Word(array='B', indices=(1, 0)), "
                      "Word(array='C', indices=(0, 0))) against the nest's (Word(array='A', indices=(1, 0)), Word(array='B', indices=(1, 0)), "
                      "Word(array='C', indices=(0, 0)))", differences)
        _, differences = table2_rows.compare(gemm(2, 3, 4), shortened(2, 3, 4), {"C": "ikj"}, table2_rows.NestContract(("A", "B"), ("C",), ("C",)))
        self.assertIn("C: work 24 and 24 points against the nest's 18", differences)
        self.assertIn("C: the points differ from the nest's", differences)
        self.assertIn("Word(array='C', indices=(0, 0)): a chain of 4 against the nest's 3", differences)

    def test_ledger_refuses_an_in_place_gemm_and_out_of_domain_point(self):
        p = gemm(2, 3, 4)
        contract = table2_rows.NestContract(("A", "B"), ("C",), ("C",))
        wrong = Program(p.extents, p.statements.values(), ("C",), in_place=("C",))
        _, differences = table2_rows.compare(wrong, table2_rows.gemm_nest(2, 3, 4), {"C": "ikj"}, contract)
        self.assertTrue(any(line.startswith("inputs ") for line in differences))
        self.assertIn("compulsory traffic 32 against the nest's 26", differences)
        _, differences = table2_rows.compare(p, table2_rows.gemm_nest(3, 3, 4), {"C": "ikj"}, contract)
        self.assertTrue(any("refuses" in line for line in differences))

    def test_ledger_refuses_assignment_in_place_of_implicit_accumulation(self):
        # No reduction: the accesses alone cannot distinguish assignment from accumulation into zero.
        a, b, c = Access("A", "i"), Access("B", "i"), Access("C", "i")
        p = Program({"i": 2}, [Statement(output=c, operands=(a, b), reduction="", function=lambda a,b: a*b)], ("C",))
        nest = [("C", {"i": i}, Word("C", (i,)), (Word("A", (i,)), Word("B", (i,)))) for i in range(2)]
        _, differences = table2_rows.compare(p, nest, {}, table2_rows.NestContract(("A", "B"), ("C",), ("C",)))
        self.assertTrue(any(line.startswith("implicit accumulators") for line in differences))
