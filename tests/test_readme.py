"""Execute worked examples in the README and its SOAP Table 2 review."""

from importlib.util import find_spec
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
REVIEW = ROOT / "papers" / "notes" / "soap-table2.md"


def python_block(section_heading, path=README):
    """Extract the first Python block within a named section."""
    section = path.read_text(encoding="utf-8").split(section_heading, 1)[1].split("\n##", 1)[0]
    return section.split("```python", 1)[1].split("```", 1)[0]


class ReadmeExampleTests(unittest.TestCase):
    def test_use_your_own_declaration_runs_as_printed(self):
        block = python_block("## Use your own declaration")
        self.assertIn("assert (run.reads, run.writes, run.peak) == (4, 1, 3)", block)
        exec(compile(block, str(README), "exec"), {})

    def test_symbolic_statement_runs_as_printed(self):
        exec(compile(python_block("## Derive a symbolic statement"), str(README), "exec"), {})

    def test_extent_and_sweep_examples_run_as_printed(self):
        for heading in ("## Derive extent-aware bounds", "### Declare both Jacobi sweeps",
                        "### Certify in-place and joint phases", "### Certify mixed supply with recomputation",
                        "### Certify recursive supply on product forests", "### Select certified finite bounds",
                        "### Declare multiple writers and analyze full LU"):
            with self.subTest(heading=heading):
                exec(compile(python_block(heading), str(README), "exec"), {})

    def test_analyze_a_declaration_runs_as_printed(self):
        block = python_block("## Analyze a declaration")
        self.assertIn("assert 12 <= report.lower_bound <= run.traffic", block)
        exec(compile(block, str(README), "exec"), {})

    def test_replay_and_graph_examples_run_as_printed(self):
        for path, heading in (
            (README, "### Compare a bound with a schedule"),
            (README, "### Replay LU and a time stencil"),
            (REVIEW, "### Check the 3MM graph"),
        ):
            with self.subTest(section=heading):
                exec(compile(python_block(heading, path), str(path), "exec"), {})

    @unittest.skipUnless(find_spec("sympy"), "The optional symbolic worksheet uses SymPy")
    def test_symbolic_worksheet_derives_the_three_expressions(self):
        block = python_block("## Derive three continuous terms", REVIEW)
        exec(compile(block, str(REVIEW), "exec"), {})
