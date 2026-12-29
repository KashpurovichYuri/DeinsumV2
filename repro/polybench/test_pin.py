"""Check the pinned PolyBench/C source against this directory's records."""
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "build" / "PolyBenchC-4.2.1"
REMOTE = "https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1.git"


class PinTests(unittest.TestCase):
    def test_the_pin_is_a_full_sha_and_the_script_and_the_readme_name_the_mirror(self):
        # The pin is a full SHA and the script fetches exactly it from the mirror the README names.
        pin = (HERE / "PIN").read_text().strip()
        self.assertRegex(pin, r"^[0-9a-f]{40}$")
        script = (HERE / "bootstrap.sh").read_text()
        self.assertIn(REMOTE, script)
        self.assertIn('fetch -q --depth 1 origin "$pin"', script)
        self.assertIn(REMOTE.removesuffix(".git"), (HERE / "README.md").read_text())

    @unittest.skipUnless((SOURCE / ".git").exists(), "the pinned source is not fetched; run bootstrap.sh")
    def test_a_fetched_checkout_is_at_the_pin_with_a_clean_tree_and_every_listed_kernel(self):
        # A record read from the checkout is complete only at the pin with nothing modified, and the
        # thirty kernels the paper's Table 2 names are the files the suite lists.
        def git(*arguments):
            """Run Git in the checkout and return what it prints."""
            return subprocess.run(["git", "-C", str(SOURCE), *arguments], check=True, capture_output=True, text=True, timeout=60).stdout

        self.assertEqual(git("rev-parse", "HEAD").strip(), (HERE / "PIN").read_text().strip())
        self.assertEqual(git("status", "--porcelain"), "")
        listed = [line.strip().removeprefix("./") for line in (SOURCE / "utilities" / "benchmark_list").read_text().splitlines() if line.strip()]
        self.assertEqual(len(listed), 30)
        for path in listed:
            self.assertTrue((SOURCE / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
