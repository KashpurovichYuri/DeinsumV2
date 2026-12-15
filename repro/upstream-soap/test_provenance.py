"""Check that the attestation reports what a checkout holds: its commit and every file that differs from it.

Each test builds a small Git repository in a temporary directory, so the checks do not depend
on the state of the repository the tests run from.
"""

import doctest
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import provenance
from provenance import attest, git_version, repository_root

GIT = shutil.which("git")


@unittest.skipUnless(GIT, "Git attests the checkouts")
class AttestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.git("init", "-q")
        self.git("commit", "-q", "--allow-empty", "-m", "empty")

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        """Run Git in the temporary repository without touching the user's configuration."""
        completed = subprocess.run([GIT, "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t",
                                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True)
        return completed.stdout.strip()

    def test_a_fresh_checkout_attests_its_commit_and_a_clean_tree(self):
        (self.root / "sub").mkdir()
        self.assertEqual(attest(self.root), {"root": str(self.root), "commit": self.git("rev-parse", "HEAD"),
                                             "modified_or_staged": [], "untracked": [], "stray": [], "clean": True,
                                             "error": None})
        self.assertEqual(repository_root(self.root / "sub"), str(self.root))

    def test_files_differing_from_the_commit_are_listed_from_any_subdirectory(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "capture.py").write_text("x = 1\n")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "tracked")
        (self.root / "src" / "capture.py").write_text("x = 2\n")
        (self.root / "staged.txt").write_text("staged\n")
        self.git("add", "staged.txt")
        (self.root / "scratch").mkdir()
        (self.root / "scratch" / "new.log").write_text("untracked\n")
        tree = attest(self.root / "src")
        self.assertEqual(tree["modified_or_staged"], [" M src/capture.py", "A  staged.txt"])
        self.assertEqual((tree["untracked"], tree["stray"]), (["scratch/new.log"], ["scratch/new.log"]))
        self.assertFalse(tree["clean"])

    def test_untracked_files_under_the_output_directory_leave_the_tree_clean(self):
        records = self.root / "observed" / "gemm-open"
        records.mkdir(parents=True)
        (records / "gemm.log").write_text("a record in the making\n")
        writing = attest(self.root, allow_untracked_under=records)
        self.assertEqual((writing["clean"], writing["untracked"], writing["stray"]), (True, ["observed/gemm-open/gemm.log"], []))
        self.assertFalse(attest(self.root)["clean"])
        self.assertFalse(attest(self.root, allow_untracked_under=self.root / "observed" / "mttkrp-open")["clean"])
        self.assertFalse(attest(self.root, allow_untracked_under=records.parent.parent / "elsewhere")["clean"])

    def test_ignored_files_are_not_differences(self):
        (self.root / ".gitignore").write_text("__pycache__/\n")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "ignore bytecode")
        cache = self.root / "__pycache__"
        cache.mkdir()
        (cache / "m.cpython-310.pyc").write_bytes(b"")
        self.assertTrue(attest(self.root)["clean"])

    def test_a_directory_without_a_checkout_reports_gits_complaint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = attest(Path(tmp))
            root = repository_root(tmp)
        self.assertEqual((tree["clean"], tree["commit"], tree["stray"]), (False, None, []))
        self.assertTrue(tree["error"])
        self.assertIsNone(root)

    def test_git_version_names_the_git_or_its_absence(self):
        found = git_version()
        self.assertTrue(found.startswith("git version") or found.startswith("unavailable"), found)

    def test_doctests(self):
        self.assertEqual(doctest.testmod(provenance).failed, 0)


if __name__ == "__main__":
    unittest.main()
