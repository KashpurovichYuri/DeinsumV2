"""Attest the two source trees a record depends on: this repository and the pinned upstream checkout.

A record's ``pin`` names the DaCe commit it means to reproduce, and ``capture.py`` imports
DaCe from ``build/dace``. Neither says what that checkout holds or whether a file in it was
edited since. This module asks Git instead: which commit a tree has checked out, which
tracked files differ from it, and which files it does not track. A record carries both
answers, so a reader can confirm that the harness commit exists with a clean tree and that
upstream is the pin, unmodified. Paths are relative to the tree's own root. Git runs from
the environment; without it, the attestation records the error instead of guessing.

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
    >>> clean["commit"] == commit, clean["clean"], clean["modified_or_staged"], clean["untracked"]
    (True, True, [], [])
    >>> writing["clean"], writing["untracked"], writing["stray"]
    (True, ['observed/gemm-open/gemm.log'], [])
    >>> elsewhere["clean"], elsewhere["stray"]
    (False, ['observed/gemm-open/gemm.log'])
    >>> staged["clean"], staged["modified_or_staged"]
    (False, ['A  capture.py'])
    >>> missing["clean"], missing["commit"], missing["error"].startswith("fatal:")
    (False, None, True)
"""

import shutil
import subprocess
from pathlib import Path


def git_version():
    """Report the Git that attests, or why none can."""
    found = shutil.which("git")
    if found is None:
        return "unavailable (git is not on PATH)"
    try:
        return subprocess.run([found, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable ({type(error).__name__}: {error})"


def repository_root(directory):
    """Return the absolute root, as Git spells it, of the repository holding ``directory``, or None outside any."""
    try:
        return _git(directory, "rev-parse", "--show-toplevel").strip()
    except (OSError, RuntimeError):
        return None


def attest(directory, allow_untracked_under=None):
    """Attest what one Git checkout holds and whether its tree differs from that commit.

    ``modified_or_staged`` lists the lines ``git status --porcelain`` prints for tracked
    files, ``untracked`` the files Git neither tracks nor ignores and ``stray`` those of
    them outside ``allow_untracked_under``, the directory a capture writes its records
    into while it runs. All paths are relative to the tree's root. The tree is clean when
    ``modified_or_staged`` and ``stray`` are empty. An error in place of a commit means
    Git could not answer.
    """
    try:
        root = Path(_git(directory, "rev-parse", "--show-toplevel").strip())
        commit = _git(directory, "rev-parse", "HEAD").strip()
        modified = [line for line in _git(root, "status", "--porcelain", "--untracked-files=no").splitlines() if line]
        untracked = [line for line in _git(root, "ls-files", "--others", "--exclude-standard").splitlines() if line]
    except (OSError, RuntimeError) as error:
        return {"root": None, "commit": None, "modified_or_staged": [], "untracked": [], "stray": [], "clean": False,
                "error": str(error)}
    allowed = _allowed(allow_untracked_under, root)
    stray = [path for path in untracked if allowed is None or not path.startswith(allowed)]
    return {"root": str(root), "commit": commit, "modified_or_staged": modified, "untracked": untracked, "stray": stray,
            "clean": not modified and not stray, "error": None}


def _git(directory, *args):
    """Run Git in a directory and return its output, or raise Git's own complaint."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is not on PATH")
    completed = subprocess.run([git, "-C", str(directory), *args], capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError((completed.stderr or completed.stdout).strip() or f"git {' '.join(args)} exited {completed.returncode}")
    return completed.stdout


def _allowed(directory, root):
    """Spell the directory where untracked files are tolerated relative to the tree's root."""
    if directory is None:
        return None
    try:
        return str(Path(directory).resolve().relative_to(root)) + "/"
    except ValueError:  # outside the tree, where nothing untracked inside it can lie
        return "/"
