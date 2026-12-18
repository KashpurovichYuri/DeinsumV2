"""Execute the worked example published in the README so it cannot drift from the package."""

from pathlib import Path
import unittest

README = Path(__file__).resolve().parent.parent / "README.md"


def python_block(section_heading):
    """Extract the first Python code block that follows a README heading."""
    text = README.read_text().split(section_heading, 1)[1]
    return text.split("```python", 1)[1].split("```", 1)[0]


class ReadmeExampleTests(unittest.TestCase):
    def test_use_your_own_declaration_runs_as_printed(self):
        block = python_block("## Use your own declaration")
        self.assertIn("assert (run.reads, run.writes, run.peak) == (4, 1, 3)", block)
        exec(compile(block, str(README), "exec"), {})

    def test_analyze_a_declaration_runs_as_printed(self):
        block = python_block("## Analyze a declaration")
        self.assertIn("assert 12 <= report.lower_bound <= run.traffic", block)
        exec(compile(block, str(README), "exec"), {})
