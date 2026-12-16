"""Check what a record may trust about what it ran from: one checkout's attestation, both checkouts, the invocation and the failures.

Each test builds small Git repositories in a temporary directory, so the checks do not depend
on the state of the repository the tests run from.
"""

import doctest
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import provenance
from provenance import Attestation, attest, attest_checkouts, failures

GIT = shutil.which("git")


def git(directory, *args):
    """Run Git in a temporary repository without touching the user's configuration."""
    completed = subprocess.run([GIT, "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@t",
                                "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def touch(path, text):
    """Write a file with its parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@unittest.skipUnless(GIT, "Git attests the checkouts")
class AttestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        git(self.root, "init", "-q")
        git(self.root, "commit", "-q", "--allow-empty", "-m", "empty")

    def tearDown(self):
        self.temp.cleanup()

    def test_a_fresh_checkout_attests_its_commit_and_a_clean_tree(self):
        (self.root / "sub").mkdir()
        self.assertEqual(attest(self.root), Attestation(str(self.root), git(self.root, "rev-parse", "HEAD"),
                                                        [], [], [], True, None))
        self.assertEqual(attest(self.root / "sub").commit, git(self.root, "rev-parse", "HEAD"))
        self.assertEqual(attest(self.root).as_record(), {"commit": git(self.root, "rev-parse", "HEAD"), "modified_or_staged": [],
                                                        "untracked": [], "stray": [], "clean": True, "error": None})

    def test_files_differing_from_the_commit_are_listed_from_any_subdirectory(self):
        touch(self.root / "src" / "capture.py", "x = 1\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-q", "-m", "tracked")
        touch(self.root / "src" / "capture.py", "x = 2\n")
        touch(self.root / "staged.txt", "staged\n")
        git(self.root, "add", "staged.txt")
        touch(self.root / "scratch" / "new.log", "untracked\n")
        tree = attest(self.root / "src")
        self.assertEqual(tree.modified_or_staged, [" M src/capture.py", "A  staged.txt"])
        self.assertEqual((tree.untracked, tree.stray), (["scratch/new.log"], ["scratch/new.log"]))
        self.assertFalse(tree.clean)

    def test_untracked_files_under_the_output_directory_leave_the_tree_clean(self):
        records = self.root / "observed" / "gemm-open"
        touch(records / "gemm.log", "a record in the making\n")
        writing = attest(self.root, allow_untracked_under=records)
        self.assertEqual((writing.clean, writing.untracked, writing.stray), (True, ["observed/gemm-open/gemm.log"], []))
        self.assertFalse(attest(self.root).clean)
        self.assertFalse(attest(self.root, allow_untracked_under=self.root / "observed" / "mttkrp-open").clean)
        self.assertFalse(attest(self.root, allow_untracked_under=records.parent.parent / "elsewhere").clean)

    def test_ignored_files_are_not_differences(self):
        touch(self.root / ".gitignore", "__pycache__/\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-q", "-m", "ignore bytecode")
        touch(self.root / "__pycache__" / "m.cpython-310.pyc", "")
        self.assertTrue(attest(self.root).clean)

    def test_a_directory_without_a_checkout_reports_gits_complaint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = attest(Path(tmp))
        self.assertEqual((tree.clean, tree.commit, tree.stray, tree.root), (False, None, [], None))
        self.assertTrue(tree.error.startswith("fatal:"), tree.error)

    def test_doctests(self):
        self.assertEqual(doctest.testmod(provenance).failed, 0)


@unittest.skipUnless(GIT, "Git attests the checkouts")
class CheckoutPairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve() / "deinsum"  # the harness repository
        touch(self.root / ".gitignore", "build/\n")
        touch(self.root / "capture.py", "x = 1\n")
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "harness")
        self.upstream = self.root / "build" / "dace"  # a checkout of its own, as bootstrap.sh makes it
        touch(self.upstream / "dace" / "__init__.py", "")
        git(self.upstream, "init", "-q")
        git(self.upstream, "add", "-A")
        git(self.upstream, "commit", "-q", "-m", "upstream")
        self.pin = git(self.upstream, "rev-parse", "HEAD")

    def tearDown(self):
        self.temp.cleanup()

    def test_both_checkouts_are_attested_against_the_repository_root(self):
        ran = attest_checkouts(self.root, self.upstream, self.pin)
        self.assertEqual(ran.provenance["harness"], {"commit": git(self.root, "rev-parse", "HEAD"), "modified_or_staged": [],
                                                     "untracked": [], "stray": [], "clean": True, "error": None})
        self.assertEqual(ran.provenance["upstream"], {"path": "build/dace", "matches_pin": True,
                                                      "commit": self.pin, "modified_or_staged": [], "untracked": [],
                                                      "stray": [], "clean": True, "error": None})
        self.assertTrue(ran.provenance["git"].startswith("git version"), ran.provenance["git"])
        self.assertEqual(failures(ran.provenance, self.pin), [])
        self.assertEqual(ran.relative(self.upstream / "dace"), "build/dace/dace")
        self.assertEqual(ran.relative("/elsewhere/dace"), "/elsewhere/dace")

    def test_an_upstream_commit_other_than_the_pin_is_named_as_the_failure(self):
        ran = attest_checkouts(self.root, self.upstream, "0" * 40)
        self.assertIs(ran.provenance["upstream"]["matches_pin"], False)
        self.assertEqual(failures(ran.provenance, "0" * 40), [f"upstream checkout {self.pin} is not the pin {'0' * 40}"])

    def test_the_output_directory_leaves_the_harness_clean_and_any_other_file_does_not(self):
        out = self.root / "observed" / "gemm-open"
        touch(out / ".capture-x" / "gemm.log", "in the making\n")
        self.assertTrue(attest_checkouts(self.root, self.upstream, self.pin, allow_untracked_under=out).provenance["harness"]["clean"])
        self.assertEqual(attest_checkouts(self.root, self.upstream, self.pin).provenance["harness"]["stray"],
                         ["observed/gemm-open/.capture-x/gemm.log"])
        touch(self.root / "capture.py", "x = 2\n")
        attested = attest_checkouts(self.root, self.upstream, self.pin, allow_untracked_under=out).provenance
        self.assertEqual(attested["harness"]["modified_or_staged"], [" M capture.py"])
        self.assertEqual(failures(attested, self.pin),
                         ["harness tree differs from " + git(self.root, "rev-parse", "HEAD") + ":  M capture.py"])

    def test_the_invocation_spells_its_paths_relative_to_the_repository(self):
        ran = attest_checkouts(self.root, self.upstream, self.pin)
        out = self.root / "observed" / "gemm-open"
        command = [str(self.root / "capture.py"), "--example", "gemm", "--solver", f"cache={self.root / 'replies.json'}",
                   str(self.upstream / "dace"), "/elsewhere/notes.md"]
        with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
            self.assertEqual(ran.describe_invocation(command, self.root / "repro", out), {
                "argv": ["capture.py", "--example", "gemm", "--solver", "cache=replies.json", "build/dace/dace", "/elsewhere/notes.md"],
                "cwd": "repro", "python": sys.executable, "PYTHONHASHSEED": "0", "out": "observed/gemm-open"})

    def test_outside_a_repository_nothing_is_attested_and_every_path_stays_as_given(self):
        elsewhere = self.root.parent / "plain"
        touch(elsewhere / "capture.py", "x = 1\n")
        ran = attest_checkouts(elsewhere, elsewhere / "dace", self.pin, allow_untracked_under=elsewhere / "out")
        attested = ran.provenance
        self.assertTrue(attested["harness"]["error"].startswith("fatal:"), attested)
        self.assertEqual(failures(attested, self.pin)[:1], ["harness checkout: " + attested["harness"]["error"]])
        self.assertEqual(attested["upstream"]["path"], str(elsewhere / "dace"))
        self.assertEqual(ran.relative(elsewhere / "dace"), str(elsewhere / "dace"))
        self.assertEqual(ran.describe_invocation([str(elsewhere / "capture.py")], elsewhere, elsewhere / "out"),
                         {"argv": [str(elsewhere / "capture.py")], "cwd": str(elsewhere), "python": sys.executable,
                          "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"), "out": str(elsewhere / "out")})

    def test_failures_name_each_defect_once(self):
        self.assertEqual(failures({}, "0" * 40), ["harness checkout: not attested", "upstream checkout: not attested"])
        self.assertEqual(failures({"harness": {"error": "git is not on PATH", "clean": False}}, "0" * 40),
                         ["harness checkout: git is not on PATH", "upstream checkout: not attested"])
        self.assertEqual(failures({"upstream": {"clean": True, "commit": "abc", "matches_pin": False}}, "0" * 40),
                         ["harness checkout: not attested", "upstream checkout abc is not the pin " + "0" * 40])

    def test_the_lists_of_differences_decide_over_the_clean_bit(self):
        claimed_clean = {"commit": "abc", "clean": True, "modified_or_staged": [" M x"], "stray": ["y"]}
        self.assertEqual(failures({"harness": claimed_clean}, "0" * 40),
                         ["harness tree differs from abc:  M x; untracked y", "upstream checkout: not attested"])
        claimed_dirty = {"commit": "abc", "clean": False, "modified_or_staged": [], "stray": []}
        self.assertEqual(failures({"harness": claimed_dirty}, "0" * 40),
                         ["harness tree differs from abc: not clean", "upstream checkout: not attested"])


if __name__ == "__main__":
    unittest.main()
