"""Run the pinned upstream SOAP analysis on the three examples and record what it computes.

This is the reproduction that spec 06 asks for before any optimizer is
generalized: the pinned DaCe revision builds its statement graph for each of
our three programs, compares statement groups, and asks a solver for each
group's intensity and tile. Every fact it computes along the way is written to
``observed/<example>.json``; a failure records its stage and traceback.

Each record also attests what it ran from: the commit of this repository and of
the DaCe checkout under ``build/``, with every file that differs from them, the
environment's versions and the invocation, paths relative to the repository. A
record whose harness tree is not clean, or whose DaCe is not the pin, is not
complete, whatever the analysis found.

From this directory, on the machine that runs it::

    ./bootstrap.sh     once: create the environment and fetch the pinned DaCe source
    ./run.sh           all three examples, one process each; see observed/summary.md

The solver is a seam. ``--solver open`` (the default) answers with closed forms
that are derived here and checked numerically. ``--solver cache=PATH`` lets
upstream's own solver answer from a cache of replies; ``--solver upstream``
uses it as DaCe's configuration says. Each record names the solver that answered.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import open_solver  # noqa: E402
from provenance import attest_checkouts, failures  # noqa: E402
from recorder import Recorder, describe  # noqa: E402

PIN = (HERE / "PIN").read_text().strip()
DACE = HERE / "build" / "dace"
TIME_LIMIT = 1800  # seconds per example; upstream's own solver can wait forever for a MATLAB server
MODULES = ("numpy", "sympy", "networkx", "scipy", "opt_einsum", "dill", "astunparse", "ply", "aenum", "six", "yaml", "dace")
DISTRIBUTIONS = {"yaml": "pyyaml"}  # modules whose distribution is spelled differently from the import


class SolverKind(Enum):
    """Name the three ways a request can be answered, as ``--solver`` spells them."""

    OPEN = "open"
    UPSTREAM = "upstream"
    CACHE = "cache"


RESPONDERS = {SolverKind.OPEN: "open-solver", SolverKind.UPSTREAM: "upstream-solver",
               SolverKind.CACHE: "upstream-solver-cache"}  # the README's solver table gives each label


class SolverSpec(NamedTuple):
    """Name what answers upstream's requests: the open solver, or upstream's own, live or from a cache."""

    kind: SolverKind
    path: Path | None  # the cache file, for ``SolverKind.CACHE``

    def __str__(self):
        return f"cache={self.path}" if self.kind is SolverKind.CACHE else self.kind.value


def parse_solver(spec):
    """Read a ``--solver`` choice: ``open``, ``upstream`` or ``cache=PATH``.

    >>> parse_solver("open")
    SolverSpec(kind=<SolverKind.OPEN: 'open'>, path=None)
    >>> parse_solver("cache=replies.json")
    SolverSpec(kind=<SolverKind.CACHE: 'cache'>, path=PosixPath('replies.json'))
    >>> parse_solver("matlab")
    Traceback (most recent call last):
        ...
    ValueError: unknown solver 'matlab'; use open, upstream or cache=PATH
    """
    if spec in ("open", "upstream"):
        return SolverSpec(SolverKind(spec), None)
    if spec.startswith("cache="):
        return SolverSpec(SolverKind.CACHE, Path(spec.removeprefix("cache=")))
    raise ValueError(f"unknown solver {spec!r}; use open, upstream or cache=PATH")


class Command(NamedTuple):
    """Hold a command line and where it ran and wrote: what a record's ``invocation`` describes."""

    argv: list
    cwd: str
    out: str


@dataclass(frozen=True)
class Example:
    """Describe one program upstream is asked to analyze.

    ``requested_path`` lists the binary contractions of our sequential program, and
    ``sample_extents`` the shapes of the sample arrays, tried in order until upstream's
    own generator picks that path. opt_einsum, which chooses the path, charges a
    contraction the product of the extents of all its indices and doubles that when an
    index is summed; it keeps the first path of least total charge.
    """

    einsum: str
    requested_path: tuple[str, ...]
    sample_extents: tuple[dict[str, int], ...]


EXAMPLES = {
    "gemm": Example("ik,kj->ij", ("ik,kj->ij",), ({"i": 8, "k": 8, "j": 8},)),
    # At equal extents two other paths charge less than ours: the outer product v*w first
    # (j*k + 2*i*j*k against 2*i*j*k + 2*i*j), or T with w first. The first attempt records
    # what upstream builds there. Ours, T with v and then h with w, is strictly cheapest once
    # k exceeds 2*i and j is below k; the later attempts supply such extents.
    "fusion": Example("ijk,k,j->i", ("ijk,k->ij", "ij,j->i"),
                      ({"i": 8, "j": 8, "k": 8}, {"i": 4, "j": 4, "k": 64}, {"i": 2, "j": 2, "k": 512})),
    # The Khatri-Rao product v*w sums no index, so it is not doubled: j*k*l + 2*i*j*k*l
    # against 4*i*j*k*l for either path that contracts t first. It is always chosen.
    "mttkrp": Example("ijk,jl,kl->il", ("jl,kl->jkl", "ijk,jkl->il"), ({"i": 8, "j": 8, "k": 8, "l": 8},)),
}


def symbol_map(einsum):
    """Name the extent symbols upstream assigns, in order of first appearance in the inputs.

    >>> symbol_map("ik,kj->ij")
    {'S0': 'i', 'S1': 'k', 'S2': 'j'}
    """
    return {f"S{index}": axis for index, axis in enumerate(dict.fromkeys("".join(einsum.split("->")[0].split(","))))}


def canonical(contraction):
    """Reduce a contraction string to its operands and result as sets of indices.

    opt_einsum lists the operand at the higher position first and orders an
    intermediate's indices by first appearance; upstream then swaps the operands
    of its matrix-product-like contractions. The contraction is the same.

    >>> canonical("kj,ik->ij") == canonical("ik,kj->ij")
    True
    >>> canonical("k,ijk->ji") == canonical("ijk,k->ij"), canonical("k,ijk->ji") == canonical("ijk,k->i")
    (True, False)
    """
    operands, _, result = contraction.partition("->")
    return frozenset(frozenset(term) for term in operands.split(",")), frozenset(result)


def matches(chosen, requested):
    """Compare two contraction paths without depending on how their strings are spelled.

    A single contraction counts as a path of one step.

    >>> matches("kj,ik->ij", ("ik,kj->ij",))
    True
    """
    def steps(path):
        return [path] if isinstance(path, str) else list(path)
    return [canonical(step) for step in steps(chosen)] == [canonical(step) for step in steps(requested)]


def stage(function, *args):
    """Run one step and return its result, or the error that stopped it."""
    try:
        return {"ok": True, **function(*args)}
    except BaseException as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}


def environment():
    """Collect the versions that make a record reproducible."""
    found = {"python": platform.python_version(), "host": platform.node(), "system": platform.platform()}
    for module in MODULES:
        try:
            found[module] = version(module)
        except Exception as error:  # noqa: BLE001 - any import failure is part of the record
            found[module] = f"unavailable ({type(error).__name__}: {error})"
    return found


def version(module):
    """Read a module's version from the module, or from its installed distribution when it has none."""
    imported = __import__(module)
    try:
        return imported.__version__ or importlib.metadata.version(DISTRIBUTIONS.get(module, module))
    except AttributeError:
        return importlib.metadata.version(DISTRIBUTIONS.get(module, module))


def responder(spec):
    """Name, as the README's solver table does, what answers a ``--solver`` choice."""
    return RESPONDERS[spec.kind]


def soap_config():
    """Read the upstream switches that decide which code runs."""
    from dace import Config
    return {".".join(key): str(Config.get(*key)) for key in (
        ("soap", "analysis", "io_analysis"), ("soap", "analysis", "wd_analysis"), ("soap", "analysis", "all_injective"),
        ("soap", "solver", "only_db"), ("soap", "solver", "caching_solver_solutions"), ("soap", "solver", "db_path"),
        ("soap", "decomposition", "chosen_par_setup"))}


def make_solver(spec):
    """Build the object that answers upstream's solver requests."""
    if spec.kind is SolverKind.OPEN:
        return open_solver.OpenSolver()
    from dace import Config
    from dace.transformation.estimator.soap.solver import Solver
    if spec.kind is SolverKind.CACHE:
        # Upstream rewrites db_path in end_solver, even in cache-only mode.
        # Work on a private copy and leave the supplied MATLAB evidence intact.
        cache = Path.cwd() / "solver-replies.json"
        shutil.copyfile(spec.path, cache)
        settings = {"db_path": str(cache), "only_db": True, "caching_solver_solutions": True}
        for key, value in settings.items():
            Config.set("soap", "solver", key, value=value)
            actual = Config.get("soap", "solver", key)
            if (switch(actual) if isinstance(value, bool) else actual) != value:
                raise ValueError(f"the effective soap.solver.{key} setting overrides the requested cache configuration")
    check_upstream_solver(Config.get)
    return Solver()


def switch(value):
    """Read a DaCe setting, which arrives as a bool or, from the environment, as text."""
    return str(value).strip().lower() not in ("false", "0", "none", "")


def check_upstream_solver(get):
    """Reject a configuration in which upstream's own solver cannot answer.

    ``get`` is DaCe's ``Config.get``. With caching on, upstream's ``start_solver``
    measures the cache file before anything else, and an empty path stops it there.
    Without cache-only mode it retries a MATLAB connection forever.
    """
    path = str(get("soap", "solver", "db_path") or "")
    if switch(get("soap", "solver", "caching_solver_solutions")):
        if not (path and Path(path).is_file() and Path(path).stat().st_size):
            raise ValueError("upstream's Solver reads a reply cache at soap.solver.db_path before anything else; "
                             "pass --solver cache=PATH with an existing cache file, or --solver open")
    if not switch(get("soap", "solver", "only_db")):
        print("warning: upstream's solver is not in cache-only mode and will wait for a MATLAB server", file=sys.stderr)


def build_input(example):
    """Build the SDFG with upstream's own generator, steering its path choice through sample extents."""
    import numpy as np
    import opt_einsum
    from dace.transformation.estimator.soap.einsum_to_sdfg import sdfg_gen

    attempts = []
    for extents in example.sample_extents:
        rng = np.random.default_rng(0)
        arrays = [rng.random([extents[axis] for axis in term]) for term in example.einsum.split("->")[0].split(",")]
        path, info = opt_einsum.contract_path(example.einsum, *arrays, optimize="optimal")
        sdfg, contractions = sdfg_gen(example.einsum, arrays)
        chosen = tuple(contraction[2] for contraction in contractions)
        matched = matches(chosen, example.requested_path)
        attempts.append({"sample_extents": extents, "contraction_list": [str(contraction) for contraction in contractions],
                         "contraction_types": [str(contraction[4]) for contraction in contractions], "path": list(chosen),
                         "opt_einsum_path": [str(step) for step in path], "opt_einsum_summary": str(info).splitlines(),
                         "matches_requested_path": matched})
        if matched:
            break
    return {"sdfg": sdfg, "attempts": attempts, "path": list(chosen), "path_matches_requested": matched,
            "requested_path": list(example.requested_path), "states": state_labels(sdfg)}


def state_labels(sdfg):
    """Name the SDFG's states when it has them; they locate the tasklets upstream analyzes."""
    try:
        return [str(state.label) for state in sdfg.nodes()]
    except Exception:  # noqa: BLE001 - a descriptive extra, never a reason to stop
        return []


def graph_record(sdg):
    """Describe upstream's statement graph: tensors with versions, and access-annotated edges."""
    graph = sdg.graph
    return {"nodes": [{"name": node, "transient": graph.nodes[node].get("transient"),
                       "statement": getattr(graph.nodes[node].get("st"), "name", None)} for node in graph.nodes],
            "edges": [{"from": source, "to": target, "label": data.get("label"), "base_access": data.get("base_access"),
                       "wcr": data.get("wcr")} for source, target, _, data in graph.edges(keys=True, data=True)]}


def analyze(sdfg, solver, recorder):
    """Build upstream's statement graph, let it compare statement groups, and return what it selected."""
    from dace.transformation.estimator.soap.sdg import SDG
    from dace.transformation.estimator.soap.soap import SoapStatement

    recorder.attach(SoapStatement)
    # The same calls upstream's own entry point makes; its Solver loads its cache in start_solver.
    solver.start_solver()
    solver.set_timeout(300)
    try:
        recorder.phase = "build_statement_graph"
        sdg = SDG(sdfg, solver)
        built = graph_record(sdg)
        recorder.phase = "compare_statement_groups"
        total, selected = sdg.calculate_IO_of_SDG()
    finally:
        solver.end_solver()
    return {"total_Q": str(total), "graph_after_building": built, "graph_after_comparison": graph_record(sdg),
            "selected": [selection_record(statement) for statement in selected], "statements": list(selected)}


def selection_record(statement):
    """Describe one statement group that upstream selected, without the object itself."""
    described = describe(statement)
    keys = ("name", "subgraph", "phis", "output_accesses", "Q", "rhoOpts", "V", "variables", "inner_tile", "outer_tile",
            "xpart_dims", "stream_dim")
    return {key: described[key] for key in keys if key in described}


def decomposition(statement, letters):
    """Ask upstream for an integer local domain and process grid at our reference capacity of eight words.

    The symbolic extents are eight, the reference size of the sequential examples.
    """
    from dace import config

    params = [("p", 1), ("Ss", 8)] + [(f"S{index}", 8) for index in range(len(letters))] + [(axis, 8) for axis in letters]
    result = {"group": str(statement.name), "params": params}
    if not hasattr(statement, "varsOpt"):
        result.update(ok=True, skipped="no tile: this group returned before reaching a solver")
        return result
    # Upstream floors the outer tile, the tile as if the whole budget were fast memory.
    # The inner tile is the tile at the best budget; both are recorded as numbers at Ss.
    import sympy as sp
    memory = sp.symbols("Ss")
    for name in ("inner_tile", "outer_tile"):
        try:
            result[f"{name}_at_Ss"] = [str(sp.N(sp.sympify(str(tile)).subs(memory, 8))) for tile in getattr(statement, name)]
        except Exception as error:  # noqa: BLE001 - descriptive only
            result[f"{name}_at_Ss"] = f"not evaluated ({type(error).__name__}: {error})"
    try:
        with config.set_temporary("soap", "decomposition", "chosen_par_setup", value="memory_independent"):
            statement.init_decomposition(params)
        result.update(ok=True, local_domain_dims=[str(size) for size in statement.loc_domain_dims],
                      p_grid=[str(size) for size in statement.p_grid])
    except BaseException as error:  # noqa: BLE001 - upstream's failure is itself a recorded fact
        result.update(ok=False, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    return result


def capture(name, spec, out_dir, command=None):
    """Analyze one example in the worker's scratch directory and write its record.

    ``spec`` is a parsed ``SolverSpec``. ``command`` is what the record's ``invocation``
    describes: the parent's, handed on when a parent started this worker, since the worker's own
    only names the staging directory; without one, a worker describes itself. The record spells
    the command against the attested repository root.
    """
    example = EXAMPLES[name]
    if not (DACE / "dace" / "__init__.py").exists():
        raise SystemExit(f"the pinned DaCe source is not under {DACE}; run bootstrap.sh first")
    sys.path.insert(0, str(DACE))
    ran = attest_checkouts(HERE, DACE, PIN, allow_untracked_under=out_dir)
    command = command if command is not None else Command(sys.argv, Path.cwd(), out_dir)
    record = {"example": name, "einsum": example.einsum, "requested_path": list(example.requested_path),
              "symbols": symbol_map(example.einsum), "pin": PIN, "solver": str(spec),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "invocation": ran.describe_invocation(*command),
              "provenance": ran.provenance, "stages": {}}
    recorder = Recorder()
    try:
        solver = recorder.watch(make_solver(spec), responder(spec))
    except BaseException as error:  # noqa: BLE001
        record["stages"]["solver"] = {"ok": False, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        solver = None
    record["environment"] = environment()
    record["soap_config"] = soap_config()
    record["dace_source"] = ran.relative(Path(__import__("dace").__file__).resolve().parent)
    built = stage(build_input, example)
    if built["ok"] and not built["path_matches_requested"]:
        built.update(ok=False, error="upstream chose a different contraction path on every attempt")
    record["stages"]["input"] = {key: value for key, value in built.items() if key != "sdfg"}
    if built["ok"] and solver is not None:
        analyzed = stage(analyze, built["sdfg"], solver, recorder)
        record["stages"]["analysis"] = {key: value for key, value in analyzed.items() if key != "statements"}
        if analyzed["ok"]:
            letters = sorted(set(record["symbols"].values()))
            record["stages"]["decomposition"] = [decomposition(statement, letters) for statement in analyzed["statements"]]
    record["solves"] = recorder.solves
    record["solver_log"] = getattr(solver, "log", None)
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    record["ok"] = not _failures(record)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    return record


def write_summary(out_dir, names=EXAMPLES):
    """Summarize only the requested records from this invocation."""
    lines = ["# Upstream SOAP reproduction", ""]
    for name in names:
        example = EXAMPLES[name]
        path = out_dir / f"{name}.json"
        if not path.exists():
            lines += [f"## {name}", "", "No record was written; see the log.", ""]
            continue
        record = json.loads(path.read_text())
        built = record["stages"].get("input", {})
        lines += [f"## {name}: `{example.einsum}`", "",
                  f"- solver: `{record['solver']}`; complete: {record['ok']}",
                  f"- path upstream chose: `{' -> '.join(built.get('path', []))}`; "
                  f"matches ours: {built.get('path_matches_requested')}",
                  f"- total Q with this solver: `{record['stages'].get('analysis', {}).get('total_Q')}`", ""]
        lines += _provenance_lines(record) + [""]
        lines += ["| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |",
                  "|---|---|---|---|---|---|---|---|"]
        for entry in record.get("solves", []):
            lines.append("| {phase} | `{name}` | `{dom}` | `{work}` | `{v}` | {branch} | `{rho}` | `{q}` |".format(
                phase=entry.get("phase"), name=entry.get("name"), dom=entry.get("Dom_size", ""), work=entry.get("H_size", ""),
                v=entry.get("V", ""), branch=entry.get("branch"), rho=entry.get("rhoOpts", ""), q=entry.get("Q", "")))
        analysis = record["stages"].get("analysis", {})
        for failure in _failures(record):
            lines += ["", f"- **failed:** {failure}"]
        for group in _groups(analysis):
            lines += ["", f"- tile for `{group['name']}`: inner {group['inner_tile']}, outer {group['outer_tile']}, "
                          f"streaming `{group.get('stream_dim')}`"]
        for step in record["stages"].get("decomposition", []):
            lines += [f"- decomposition of `{step['group']}` at eight words: "
                      + (f"local domain {step['local_domain_dims']}, grid {step['p_grid']}" if step.get("ok") and "local_domain_dims" in step
                         else step.get("skipped") or step.get("error"))]
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines))


def _groups(analysis):
    """Return the selected statement groups with a tile."""
    return [group for group in analysis.get("selected", []) if group.get("inner_tile")]


def _provenance_lines(record):
    """State what a record ran from: both checkouts, the command and the host."""
    attested = record.get("provenance", {})
    harness, upstream = attested.get("harness", {}), attested.get("upstream", {})
    invoked, versions = record.get("invocation", {}), record.get("environment", {})
    return [f"- harness commit `{harness.get('commit')}`, tree clean: {harness.get('clean')}",
            f"- upstream `{upstream.get('path')}` at `{upstream.get('commit')}`, which is the pin: "
            f"{upstream.get('matches_pin')}, tree clean: {upstream.get('clean')}",
            f"- invoked as `{' '.join(invoked.get('argv', []))}` from `{invoked.get('cwd')}`, "
            f"hash seed `{invoked.get('PYTHONHASHSEED')}`",
            f"- host `{versions.get('host')}`, Python {versions.get('python')}, SymPy {versions.get('sympy')}, "
            f"opt_einsum {versions.get('opt_einsum')}, {attested.get('git')}"]


def _failures(record):
    """List every recorded stage error and every defect in what the record attests, once."""
    found = []
    for label, value in record["stages"].items():
        for step in value if isinstance(value, list) else [value]:
            if isinstance(step, dict) and not step.get("ok", True):
                found.append(f"{label}: {step.get('error')}")
    for entry in record.get("solves", []):
        if entry.get("error"):
            found.append(f"solve of {entry['name']}: {entry['error']}")
    return found + failures(record.get("provenance", {}), record.get("pin"))


def run_worker(name, solver, staging, command):
    """Run one bounded child and retain a current failure record even if it writes no JSON.

    The child is given ``command``, its parent's, to describe in its record.
    """
    work = staging / name
    work.mkdir()
    child = [sys.executable, str(HERE / "capture.py"), "--worker", "--solver", str(solver),
             "--example", name, "--out", str(staging), "--command", json.dumps(command._asdict())]
    path = staging / f"{name}.json"
    with (staging / f"{name}.log").open("w") as log:
        try:
            completed = subprocess.run(child, cwd=work, stdout=log, stderr=subprocess.STDOUT, timeout=TIME_LIMIT)
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                error = f"worker exited {completed.returncode} without a readable record: {exc}"
            else:
                if completed.returncode == 0 and record.get("ok") is True:
                    return True
                if completed.returncode == 1 and record.get("ok") is False:
                    return False
                error = f"worker exit {completed.returncode} disagrees with record status {record.get('ok')}"
        except subprocess.TimeoutExpired:
            error = f"timeout after {TIME_LIMIT} seconds"
        print(error, file=log)
    record = {"example": name, "solver": str(solver), "pin": PIN, "ok": False,
              "stages": {"worker": {"ok": False, "error": error}}}
    path.write_text(json.dumps(record, indent=2) + "\n")
    return False


@contextmanager
def capture_directory(out_dir):
    """Isolate worker files and prevent simultaneous runs publishing into the same directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"a capture is already running under {out_dir}; choose another --out") from None
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".capture-") as tmp:
            yield Path(tmp)
    finally:
        os.close(fd)


def main(argv=None):
    """Parse the command line and capture the requested examples."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--solver", default="open", help="open (default), upstream, or cache=PATH to upstream's own cached replies")
    parser.add_argument("--example", choices=[*EXAMPLES, "all"], default="all")
    parser.add_argument("--out", default="observed", help="directory for the records, relative to this file")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--command", default=None, help=argparse.SUPPRESS)  # the parent's command, as JSON
    args = parser.parse_args(argv)
    spec = parse_solver(args.solver)
    out_dir = (HERE / args.out).resolve()
    if args.worker:
        record = capture(args.example, spec, out_dir, Command(**json.loads(args.command)) if args.command else None)
        return 0 if record["ok"] else 1
    if spec.kind is SolverKind.CACHE:  # resolve the cache before handing it to workers in another directory
        spec = spec._replace(path=spec.path.resolve())
    names = list(EXAMPLES) if args.example == "all" else [args.example]
    command = Command(sys.argv if argv is None else [sys.argv[0], *argv], str(Path.cwd()), str(out_dir))
    with capture_directory(out_dir) as staging:
        outcomes = [run_worker(name, spec, staging, command) for name in names]
        write_summary(staging, names)
        for name, ok in zip(names, outcomes):
            for suffix in ("json", "log"):
                artifact = f"{name}.{suffix}"
                (staging / artifact).replace(out_dir / artifact)
            print(f"{name}: {'complete' if ok else 'failed'} ({out_dir / f'{name}.json'})")
        (staging / "summary.md").replace(out_dir / "summary.md")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
