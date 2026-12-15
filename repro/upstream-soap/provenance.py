"""Attest what a record ran from: the harness checkout, the upstream checkout and the invocation.

A record's ``pin`` names the DaCe commit it means to reproduce, and ``capture.py`` imports
DaCe from ``build/dace``. Neither says what that checkout holds or whether a file in it was
edited since. This module asks Git instead: which commit a tree has checked out, which
tracked files differ from it, and which files it does not track. It spells the paths of an
invocation relative to the repository and names what keeps a checkout from being a clean
attestation. A record carries all of that, so a reader can confirm that the harness commit
exists with a clean tree and that upstream is the pin, unmodified. Git runs from the
environment; without it, the attestation records the error instead of guessing.

    >>> import subprocess, tempfile
    >>> from pathlib import Path
    >>> def git(directory, *args):
    ...     _ = subprocess.run(["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@t",
    ...                          "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)
    >>> def head(directory):
    ...     return subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"], check=True, capture_output=True,
    ...                            text=True).stdout.strip()
    >>> def touch(path, text):
    ...     path.parent.mkdir(parents=True, exist_ok=True)
    ...     path.write_text(text)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     git(tmp, "init", "-q")
    ...     git(tmp, "commit", "-q", "--allow-empty", "-m", "empty")
    ...     commit = head(tmp)
    ...     clean = attest(tmp)
    ...     touch(Path(tmp) / "observed" / "gemm-open" / "gemm.log", "a record in the making")
    ...     writing = attest(tmp, allow_untracked_under=Path(tmp) / "observed" / "gemm-open")
    ...     elsewhere = attest(tmp, allow_untracked_under=Path(tmp) / "observed" / "mttkrp-open")
    ...     touch(Path(tmp) / "capture.py", "edited = True")
    ...     git(tmp, "add", "capture.py")
    ...     staged = attest(tmp, allow_untracked_under=Path(tmp) / "observed" / "gemm-open")
    ...     missing = attest(Path(tmp) / "missing")
    >>> clean.commit == commit, clean.clean, clean.modified_or_staged, clean.untracked
    (True, True, [], [])
    >>> writing.clean, writing.untracked, writing.stray
    (True, ['observed/gemm-open/gemm.log'], [])
    >>> elsewhere.clean, elsewhere.stray
    (False, ['observed/gemm-open/gemm.log'])
    >>> staged.clean, staged.modified_or_staged
    (False, ['A  capture.py'])
    >>> missing.clean, missing.commit, missing.error.startswith("fatal:")
    (False, None, True)
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


class Attestation(NamedTuple):
    """Hold what one Git checkout attests; ``root`` is its absolute root as Git spells it.

    ``modified_or_staged`` lists the lines ``git status --porcelain`` prints for tracked
    files, ``untracked`` the files Git neither tracks nor ignores and ``stray`` those of
    them outside the directory a capture writes into, all relative to ``root``. The tree is
    clean when ``modified_or_staged`` and ``stray`` are empty. An ``error`` in place of a
    commit means Git could not answer.
    """

    root: str | None
    commit: str | None
    modified_or_staged: list[str]
    untracked: list[str]
    stray: list[str]
    clean: bool
    error: str | None

    def as_record(self):
        """Return the attestation as a record keeps it, without the machine-specific root."""
        return {key: value for key, value in self._asdict().items() if key != "root"}


class RanFrom:
    """Hold what a capture ran from: both checkouts, with every path spelled against the harness root.

    Only a process that attests has the root, so only such a process spells an invocation; the
    parent of a worker hands its command on untranslated, and the worker describes it.
    """

    def __init__(self, provenance, root):
        self.provenance = provenance
        self._root = root

    def relative(self, path):
        """Spell a path relative to the repository root when it lies inside it, as given otherwise."""
        return _relative(path, self._root)

    def describe_invocation(self, argv, cwd, out_dir):
        """Describe how the capture was invoked, with paths relative to the repository root."""
        return {"argv": [self._relative_argument(argument) for argument in map(str, argv)],
                "cwd": self.relative(cwd), "python": sys.executable,
                "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"), "out": self.relative(out_dir)}

    def _relative_argument(self, argument):
        """Spell a command-line argument's path relative to the root when it lies inside it."""
        name, separator, value = argument.partition("=")
        path = value if separator else argument
        if not Path(path).is_absolute():
            return argument
        spelled = self.relative(path)
        return f"{name}{separator}{spelled}" if separator else spelled


def _relative(path, root):
    """Spell an absolute path relative to the repository root when it lies inside it, as given otherwise."""
    if root is None or not Path(path).is_absolute():
        return str(path)
    try:
        return str(Path(path).resolve().relative_to(root))
    except ValueError:
        return str(path)


def attest(directory, allow_untracked_under=None):
    """Attest what one Git checkout holds and whether its tree differs from that commit.

    Untracked files under ``allow_untracked_under``, the directory a capture writes its
    records into while it runs, are listed but leave the tree clean.
    """
    try:
        root = _git(directory, "rev-parse", "--show-toplevel").strip()
        commit = _git(directory, "rev-parse", "HEAD").strip()
        modified = _lines(_git(root, "status", "--porcelain", "--untracked-files=no"))
        untracked = _lines(_git(root, "ls-files", "--others", "--exclude-standard"))
    except (OSError, RuntimeError) as error:
        return Attestation(None, None, [], [], [], False, str(error))
    allowed = _allowed(allow_untracked_under, root)
    stray = [path for path in untracked if allowed is None or not path.startswith(allowed)]
    return Attestation(root, commit, modified, untracked, stray, not modified and not stray, None)


def attest_checkouts(harness_directory, upstream_directory, pin, allow_untracked_under=None):
    """Attest the harness checkout and the upstream checkout it analyzes, against ``pin``.

    Return what the record keeps under ``provenance`` together with the harness root, so a
    capture spells its own paths the same way. The upstream checkout's path is relative to
    the repository; an untracked file under ``allow_untracked_under`` leaves the harness
    clean, and any other difference does not.
    """
    harness = attest(harness_directory, allow_untracked_under)
    upstream = attest(upstream_directory)
    provenance = {"git": _git_version(), "harness": harness.as_record(),
                  "upstream": {"path": _relative(upstream.root, harness.root) if upstream.root else str(upstream_directory),
                               "matches_pin": upstream.commit == pin if upstream.commit else None,
                               **upstream.as_record()}}
    return RanFrom(provenance, harness.root)


def failures(provenance, pin):
    """List what keeps a record's ``provenance`` value from being a clean attestation at ``pin``."""
    found = [line for tree in ("harness", "upstream") for line in _tree_failures(tree, provenance.get(tree))]
    upstream = provenance.get("upstream") or {}
    if upstream.get("matches_pin") is False:
        found.append(f"upstream checkout {upstream['commit']} is not the pin {pin}")
    return found


def _tree_failures(tree, attested):
    """Say what keeps one attested checkout from being clean, if anything."""
    if attested is None:
        return [f"{tree} checkout: not attested"]
    if attested.get("error"):
        return [f"{tree} checkout: {attested['error']}"]
    differences = attested.get("modified_or_staged", []) + [f"untracked {path}" for path in attested.get("stray", [])]
    if differences or not attested.get("clean"):  # the lists decide; the writer's `clean` may only add a failure
        return [f"{tree} tree differs from {attested.get('commit')}: " + ("; ".join(differences) or "not clean")]
    return []


def _lines(text):
    """Split Git's output into its non-empty lines."""
    return [line for line in text.splitlines() if line]


def _allowed(directory, root):
    """Spell the directory where untracked files are tolerated relative to the tree's root."""
    if directory is None:
        return None
    try:
        return str(Path(directory).resolve().relative_to(root)) + "/"
    except ValueError:  # outside the tree, where nothing untracked inside it can lie
        return "/"


def _git(directory, *args):
    """Run Git in a directory and return its output, or raise Git's own complaint."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is not on PATH")
    completed = subprocess.run([git, "-C", str(directory), *args], capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError((completed.stderr or completed.stdout).strip() or f"git {' '.join(args)} exited {completed.returncode}")
    return completed.stdout


def _git_version():
    """Report the Git that attests, or why none can."""
    found = shutil.which("git")
    if found is None:
        return "unavailable (git is not on PATH)"
    try:
        return subprocess.run([found, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable ({type(error).__name__}: {error})"
