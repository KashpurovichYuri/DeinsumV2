"""Check the capture's plumbing: its helpers, its summary and whole runs against a stand-in pipeline.

The stand-in is not upstream. It is a few dozen lines that speak the same protocol: the same
request string and reply format, and the same method names. Running the capture against it
exercises the stages, records and summary before the pinned source is run on another machine.
With that source under ``build/``, two captures of it are compared as well.
"""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import capture
from provenance import failures

STAND_IN = {
    # A port of opt_einsum 3.3.0's contract_path. paths.optimal searches depth-first over pairs in
    # ascending order, charges a contraction the product of the extents of all its indices doubled
    # when an index is summed, and lets only a strictly better path replace the best. contract_path
    # spells the operand at the higher position first and orders an intermediate's indices by first
    # appearance.
    "opt_einsum.py": '''
import math

__version__ = "0.0.0-stand-in"


def contract_path(subscripts, *arrays, optimize=None):
    import itertools
    sizes = {axis: extent for term, array in zip(terms_of(subscripts), arrays) for axis, extent in zip(term, array.shape)}
    output_subscript = subscripts.split("->")[1]
    output = frozenset(output_subscript)
    best = [float("inf"), None]

    def charge(either, summed):
        return math.prod(sizes[axis] for axis in either) * (2 if summed else 1)

    def iterate(path, inputs, remaining, flops):
        if len(remaining) == 1:
            best[0], best[1] = flops, list(path)
            return
        for i, j in itertools.combinations(sorted(remaining), 2):
            either, shared = inputs[i] | inputs[j], inputs[i] & inputs[j]
            keep = output | frozenset().union(*[inputs[r] for r in remaining - {i, j}])
            cost = charge(either, bool(shared - keep))
            if flops + cost >= best[0]:
                continue
            iterate(path + [(i, j)], inputs + (either & keep,), (remaining - {i, j}) | {len(inputs)}, flops + cost)

    iterate([], tuple(frozenset(term) for term in terms_of(subscripts)), frozenset(range(len(arrays))), 0)

    # paths.ssa_to_linear: the search names a new tensor by the next unused id; the path it returns
    # recycles the positions of the tensors already contracted.
    ids = list(range(1 + max(max(step) for step in best[1])))
    linear = []
    for step in best[1]:
        linear.append(tuple(ids[ssa_id] for ssa_id in step))
        for ssa_id in step:
            for position in range(ssa_id, len(ids)):
                ids[position] -= 1

    terms, strings = terms_of(subscripts), []
    for step, (a, b) in enumerate(linear):
        first, second = terms.pop(max(a, b)), terms.pop(min(a, b))
        kept = set("".join(terms)) | output
        result = "".join(dict.fromkeys(first + second)) if step == len(best[1]) - 1 else "".join(
            axis for axis in dict.fromkeys(first + second) if axis in kept)
        result = output_subscript if step == len(best[1]) - 1 else result
        terms.append(result)
        strings.append(f"{first},{second}->{result}")
    return list(zip(linear, strings)), "stand-in path: " + "; ".join(strings)


def terms_of(subscripts):
    return subscripts.split("->")[0].split(",")
''',
    "dace/__init__.py": '''
__version__ = "0.0.0-stand-in"
from . import config

class Config:
    values = {"soap.solver.only_db": "True", "soap.decomposition.chosen_par_setup": "0"}

    @staticmethod
    def get(*key):
        import os
        return os.environ.get("DACE_" + "_".join(key), Config.values.get(".".join(key), 0))

    @staticmethod
    def set(*key, value):
        Config.values[".".join(key)] = value
''',
    "dace/config.py": '''
import contextlib

@contextlib.contextmanager
def set_temporary(*path, value):
    yield
''',
    "dace/transformation/__init__.py": "",
    "dace/transformation/estimator/__init__.py": "",
    "dace/transformation/estimator/soap/__init__.py": "",
    "dace/transformation/estimator/soap/einsum_to_sdfg.py": '''
def sdfg_gen(subscripts, arrays=None, inp_dim=10):
    import opt_einsum
    if arrays is None:  # like upstream: every extent equals inp_dim when no arrays are given
        arrays = [type("Array", (), {"shape": (inp_dim,) * len(term)})() for term in subscripts.split("->")[0].split(",")]
    path, info = opt_einsum.contract_path(subscripts, *arrays, optimize="optimal")
    terms = subscripts.split("->")[0].split(",")
    names = [f"inp{index}" for index in range(len(terms))]
    axes = dict(zip(names, terms))
    contractions, wiring = [], []
    for step, (positions, string) in enumerate(path):
        first, second = positions
        left, right = names[max(first, second)], names[min(first, second)]
        if first > second:
            names.pop(first), names.pop(second)
        else:
            names.pop(second), names.pop(first)
        result = f"out{step}"
        names.append(result)
        axes[result] = string.split("->")[1]
        # like upstream: the pair contracted, the indices summed as a frozenset, whose printed order
        # follows the hash seed of the process, and the subscript string; upstream's last two
        # elements, the operands left and the BLAS class, are stand-in values here
        summed = frozenset(set(axes[left] + axes[right]) - set(axes[result]))
        contractions.append((positions, summed, string, (8, 8), "GEMM"))
        wiring.append((left, right, result))
    return type("SDFG", (), {"contractions": contractions, "axes": axes, "wiring": wiring})(), contractions
''',
    "dace/transformation/estimator/soap/soap.py": '''
import json
import sympy as sp

class AccessParams:
    def __init__(self, ssa_dim=(), offsets=()):
        self.ssa_dim, self.offsets = list(ssa_dim), set(offsets)

class OutputArrayParams:
    def __init__(self, baseAccess, wcr, ssa_dim=()):
        self.baseAccess, self.wcr, self.ssa_dim = baseAccess, wcr, list(ssa_dim)

class SoapStatement:
    def __init__(self):
        self.variables, self.inner_tile, self.outer_tile = [], [], []
        self.phis, self.output_accesses, self.subgraph, self.name = {}, {}, set(), ""

    def calculate_dominator_size(self):
        self.Dom_size = " + ".join(sorted({"*".join(sorted(access)) for accesses in self.phis.values()
                                            for access in accesses}))

    def calculate_H_size(self):
        accesses = [access for accesses in self.phis.values() for access in accesses]
        letters = {axis for access in accesses + [p.baseAccess for p in self.output_accesses.values()]
                   for axis in access.replace("*", "")}
        self.H_size = "*".join(sorted(letters))

    def count_V(self):
        self.V = sp.sympify(self.H_size)  # upstream keeps symbolic expressions here

    def solve(self, solver):
        self.calculate_dominator_size()
        self.calculate_H_size()
        self.count_V()
        dom, work = sp.sympify(self.Dom_size), sp.sympify(self.H_size)
        same_order = sum(sp.degree_list(sp.LT(dom))) == sum(sp.degree_list(sp.LT(work)))
        if dom.free_symbols and not same_order and len(dom.free_symbols) == len(work.free_symbols):
            self.parse_solution(solver.send_command(self.Dom_size + ";" + self.H_size))
            self.create_schedule()
        else:
            self.rhoOpts = sp.Integer(1)
        self.Q = self.V / self.rhoOpts

    def parse_solution(self, text):
        data = json.loads(text.replace("S", "Ss"))
        self.variables = sp.symbols(data["variables"], positive=True)
        self.rhoOpts = sp.sympify(data["rhoOpts"][0])
        self.Xopts = [sp.sympify(t) for t in data["Xopts"]]
        self.varsOpt = [sp.sympify(t) for t in data["varsOpt"]]
        self.inner_tile = [sp.sympify(t) for t in data["inner_tile"]]
        self.outer_tile = [sp.sympify(t) for t in data["outer_tile"]]
        self.xpart_dims = list(self.outer_tile)

    def create_schedule(self):
        self.stream_dim = str(self.variables[0])

    def init_decomposition(self, subs_list):
        values = {str(sp.sympify(name)): value for name, value in subs_list}
        self.loc_domain_dims = [int(sp.floor(dim.subs(sp.Symbol("Ss"), values["Ss"]))) for dim in self.xpart_dims]
        self.p_grid = [values["p"]] + [1] * (len(self.variables) - 1)  # upstream spreads the ranks; this puts them all in one
        print("\\n\\nUsing all {} processors.\\n\\n".format(values["p"]))
''',
    "dace/transformation/estimator/soap/sdg.py": '''
import copy
import sympy as sp
from dace.transformation.estimator.soap.soap import AccessParams, OutputArrayParams, SoapStatement

class _Graph:
    def __init__(self):
        self._nodes, self._edges = {}, []

    def add_node(self, node, **data):
        self._nodes[node] = data

    def add_edge(self, source, target, **data):
        self._edges.append((source, target, 0, data))

    @property
    def nodes(self):
        return self

    def __iter__(self):
        return iter(self._nodes)

    def __getitem__(self, node):
        return self._nodes[node]

    def edges(self, keys=False, data=False):
        return iter(self._edges)

def number(expression):
    return float(expression.xreplace({s: (1000.0 if s.name == "Ss" else 10.0) for s in expression.free_symbols}))

class SDG:
    def __init__(self, sdfg, solver):
        self.solver, self.sdfg, self.atomic = solver, sdfg, {}
        self.graph = _Graph()
        for contraction, wiring in zip(sdfg.contractions, sdfg.wiring):
            statement = self._statement(contraction, wiring)
            statement.solve(solver)
            self.atomic[statement.name] = statement
            self.graph.add_node(statement.name, st=statement, transient=False)
            for array, accesses in statement.phis.items():
                for access, params in accesses.items():
                    self.graph.add_edge(array, statement.name, label=access, base_access=access,
                                        wcr=array.split("_")[0] in statement.output_accesses)

    def _statement(self, contraction, wiring):
        left, right, result = wiring
        axes = self.sdfg.axes
        statement = SoapStatement()
        statement.name, statement.subgraph = result + "_1", {result + "_1"}
        statement.phis = {left + "_0": {axes[left]: AccessParams(offsets=[(0,) * len(axes[left])])},
                         right + "_0": {axes[right]: AccessParams(offsets=[(0,) * len(axes[right])])}}
        reduced = "".join(a for a in dict.fromkeys(axes[left] + axes[right]) if a not in axes[result])
        statement.output_accesses = {result: OutputArrayParams(axes[result], bool(reduced))}
        if reduced:
            statement.phis[result + "_0"] = {axes[result]: AccessParams([[reduced, reduced, 1]])}
        return statement

    def calculate_IO_of_SDG(self):
        # Like upstream: every statement on its own, then a statement fused with the one before it. As observed
        # on the pinned upstream for 2MM, MTTKRP and the chain, nothing is fused with a statement whose
        # output is an accumulator; upstream still compares one such candidate for fusion, this does not.
        order, selected = list(self.atomic.values()), []
        for index, statement in enumerate(order):
            fused = None
            producer = order[index - 1] if index else None
            if producer is not None and not any(params.wcr for params in producer.output_accesses.values()):
                base = producer.name.rsplit("_", 1)[0]
                if any(key.startswith(base + "_") for key in statement.phis):
                    fused = copy.deepcopy(statement)
                    for key in [key for key in fused.phis if key.startswith(base + "_")]:
                        del fused.phis[key]
                    fused.phis.update({k: v for k, v in producer.phis.items() if not k.startswith(base + "_")})
                    fused.output_accesses.update(producer.output_accesses)
                    fused.name, fused.subgraph = statement.name + ";" + producer.name, statement.subgraph | producer.subgraph
                    fused.solve(self.solver)
                    if number(fused.Q) > number(statement.Q) + number(producer.Q):
                        fused = None
            if fused is not None:
                selected[-1:] = [fused]
            else:
                selected.append(statement)
        total = sum(q.Q for q in selected)
        return sp.sympify(total), selected
''',
    "dace/transformation/estimator/soap/solver.py": '''
class Solver:
    def start_solver(self):
        import json
        from pathlib import Path
        from dace import Config
        assert Config.get("soap", "solver", "only_db")
        assert Config.get("soap", "solver", "caching_solver_solutions")
        self.cache = Path(Config.get("soap", "solver", "db_path"))
        self.replies = json.loads(self.cache.read_text())

    def set_timeout(self, timeout):
        pass

    def end_solver(self):
        import json
        self.cache.write_text(json.dumps(self.replies))

    def send_command(self, command):
        return self.replies[command]
''',
    "dace/transformation/estimator/soap/io_analysis.py": '''
class IOAnalysisSubgraph:
    def __init__(self, name, tasklets=()):
        self.name, self.tasklets, self.pgrid = name, list(tasklets), {}
''',
    "dace/transformation/estimator/soap/deinsum.py": '''
import os
from dace import config
from dace.transformation.estimator.soap.einsum_to_sdfg import sdfg_gen
from dace.transformation.estimator.soap.io_analysis import IOAnalysisSubgraph
from dace.transformation.estimator.soap.sdg import SDG
from dace.transformation.estimator.soap.solver import Solver


def deinsum(desc):
    # Like upstream: its own SDFG at equal extents, its own analysis with a solver it builds itself, a
    # grid per sampled rank count, and a program written beside itself that nothing here compiles.
    if isinstance(desc, str):
        desc = [desc]
    sdfg, contractions = sdfg_gen(desc[0])
    solver = Solver()
    solver.start_solver()
    solver.set_timeout(300)
    _, subgraphs = SDG(sdfg, solver).calculate_IO_of_SDG()
    solver.end_solver()
    results = []
    for subgraph in subgraphs:
        result = IOAnalysisSubgraph(subgraph.name, contractions)
        if hasattr(subgraph, "varsOpt"):
            for p in [1, 2, 4, 8]:
                with config.set_temporary("soap", "decomposition", "chosen_par_setup", value="memory_independent"):
                    subgraph.init_decomposition([("p", p), ("Ss", 1024)] + [(f"S{i}", 1024) for i in range(20)])
                    result.pgrid[p] = subgraph.p_grid
        results.append(result)
    code = [f"pgrid{i} = {result.pgrid}" for i, result in enumerate(reversed(results))]
    code += [f"grid{i} = dace.comm.Cart_create(the grid of pgrid{i})" for i, result in enumerate(reversed(results))]
    code += [f"grid0_{contraction[2]} = np.tensordot(...)" for contraction in contractions]
    if os.environ.get("STAND_IN_GENERATOR_FAILS"):
        raise RuntimeError("the stand-in generator stops before its program")
    open("tensor_tmp.py", "w").write("\\n".join(code))
''',
}

# What every stand-in process does first: import the capture beside the stand-in, and place it in a
# harness directory of its own. The capture attests the repository it runs from and the checkout it
# analyzes, so the stand-in needs both: this repository holds the stand-in DaCe, and its HEAD stands
# in for the pin.
PREPARE = '''
import subprocess, sys
from pathlib import Path

root, repro = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repro), str(root / "dace")]  # the stand-in's opt_einsum lies beside its dace package
import capture
git = lambda *args: subprocess.run(["git", "-C", str(root), "-c", "user.name=stand-in", "-c", "user.email=stand-in@t",
                                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()
capture.HERE, capture.DACE = root / "here", root / "dace"
capture.HERE.mkdir(exist_ok=True)
'''

# Every kind of run, once, into directories outside the stand-in repository.
RUNNER = PREPARE + '''
import json, os
git("init", "-q")
git("add", "-A")
git("commit", "-q", "-m", "stand-in")
capture.PIN = git("rev-parse", "HEAD")
open_solver = capture.parse_solver("open")
out = root.parent / "out"
for name in capture.EXAMPLES:
    capture.capture(name, open_solver, out)
capture.write_summary(out)
from dataclasses import replace
capture.EXAMPLES["fusion"] = replace(capture.EXAMPLES["fusion"], sample_extents=({"i": 8, "j": 8, "k": 8},))
capture.capture("fusion", open_solver, root.parent / "mismatch")
exchange, = json.loads((out / "gemm.json").read_text())["solves"][0]["exchanges"]
cache = root.parent / "cached.json"
cache.write_text(json.dumps({exchange["request"]: exchange["response"]}, indent=2))
capture.capture("gemm", capture.parse_solver("cache=" + str(cache)), root.parent / "cached")
# A public generator that stops before its program has that stage recorded as its failure; the
# analysis before it stands.
os.environ["STAND_IN_GENERATOR_FAILS"] = "1"
capture.capture("gemm", open_solver, root.parent / "no-program")
del os.environ["STAND_IN_GENERATOR_FAILS"]
# A modified file keeps the record incomplete and makes the worker exit non-zero, although the
# analysis itself ran; an upstream commit other than the pin does the same.
dirty = root.parent / "dirty"
(root / "dace" / "dace" / "__init__.py").write_text("__version__ = '0.0.0-edited'")
dirty_exit = capture.main(["--worker", "--solver", "open", "--example", "gemm", "--out", str(dirty)])
git("checkout", "--", "dace/dace/__init__.py")
capture.PIN = "0" * 40
capture.capture("gemm", open_solver, root.parent / "wrong-pin")
print(json.dumps({"dirty_exit": dirty_exit}))
'''

# One capture of one example, as run.sh starts one: a process of its own.
ONCE = PREPARE + '''
capture.PIN = git("rev-parse", "HEAD")
capture.capture(sys.argv[3], capture.parse_solver("open"), Path(sys.argv[4]))
'''


def without_when_and_where(record):
    """Return a record as JSON without what tells when and where it was written."""
    record = json.loads(json.dumps(record))
    for moment in ("started", "finished"):
        del record[moment]
    out = record["invocation"].pop("out")
    record["invocation"]["argv"] = [argument for argument in record["invocation"]["argv"] if argument != out]
    return record


def own_solves(record):
    """Return the solves of the capture's own analysis, without the public generator's analysis of its own SDFG."""
    return [solve for solve in record["solves"] if solve["phase"] != "generator"]


def grids_written(program):
    """Read the ``pgrid`` lines of a generated program as ``{group index: {ranks: grid}}``.

    The public generator numbers groups from the last it selected, so index ``i`` belongs to the
    ``i``-th group from the end of the selection.
    """
    found = {}
    for line in program.splitlines():
        name, separator, value = line.partition(" = ")
        if separator and name.startswith("pgrid"):
            found[int(name.removeprefix("pgrid"))] = {ranks: [str(size) for size in grid] for ranks, grid in ast.literal_eval(value).items()}
    return found


def grids_sampled(record):
    """Return the grids the capture sampled as the generator does, per group from the last selected."""
    sampled = []
    for step in reversed(record["stages"].get("generator_grids", [])):
        sampled.append({} if step.get("skipped") else {grid["p"]: grid["p_grid"] for grid in step["grids"]})
    return sampled


class HelperTests(unittest.TestCase):
    def test_symbols_follow_first_appearance_in_the_inputs(self):
        self.assertEqual(capture.symbol_map("ik,kj->ij"), {"S0": "i", "S1": "k", "S2": "j"})
        self.assertEqual(capture.symbol_map("ijk,jl,kl->il"), {"S0": "i", "S1": "j", "S2": "k", "S3": "l"})

    def test_each_example_requests_the_path_of_our_sequential_program(self):
        self.assertEqual(capture.EXAMPLES["fusion"].requested_path, ("ijk,k->ij", "ij,j->i"))
        self.assertEqual(capture.EXAMPLES["mttkrp"].requested_path, ("jl,kl->jkl", "ijk,jkl->il"))
        self.assertEqual(capture.EXAMPLES["2mm"].requested_path, ("ij,jk->ik", "ik,kl->il"))
        self.assertEqual(capture.EXAMPLES["chain"].requested_path, ("ja,ka->jka", "ijk,jka->ia", "ia,al->il"))
        self.assertEqual(capture.EXAMPLES["ritk"].requested_path, ("is,msp->imp", "imp,inp->mn"))
        self.assertTrue(all(example.sample_extents for example in capture.EXAMPLES.values()))
        # the chains name distinct primes, so that a wrong axis shows in the expressions recorded
        for name in ("2mm", "chain", "ritk"):
            extents, = capture.EXAMPLES[name].sample_extents
            self.assertEqual(len(set(extents.values())), len(extents), name)

    def test_paths_compare_as_contractions_not_as_spellings(self):
        # opt_einsum writes the higher operand first; upstream swaps and permutes its BLAS-like cases.
        self.assertTrue(capture.matches(("kj,ik->ij"), ("ik,kj->ij")))
        self.assertTrue(capture.matches(("k,ijk->ji", "j,ji->i"), ("ijk,k->ij", "ij,j->i")))
        self.assertTrue(capture.matches(("kl,jl->klj", "klj,ijk->il"), ("jl,kl->jkl", "ijk,jkl->il")))
        self.assertFalse(capture.matches(("j,k->jk", "jk,ijk->i"), ("ijk,k->ij", "ij,j->i")))

    def test_each_solver_choice_round_trips_through_its_text(self):
        for choice in ("open", "upstream", "cache=replies.json"):
            with self.subTest(choice=choice):
                self.assertEqual(str(capture.parse_solver(choice)), choice)
        self.assertEqual(capture.parse_solver("cache=replies.json").path, Path("replies.json"))

    def test_each_solver_choice_names_the_responder_that_answers(self):
        self.assertEqual([capture.responder(capture.parse_solver(choice)) for choice in ("open", "upstream", "cache=replies.json")],
                         ["open-solver", "upstream-solver", "upstream-solver-cache"])

    def test_unknown_solver_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown solver"):
            capture.parse_solver("matlab")

    def test_doctests(self):
        import doctest
        self.assertEqual(doctest.testmod(capture).failed, 0)


class SummaryTests(unittest.TestCase):
    def test_timed_out_single_example_replaces_stale_success_and_summarizes_only_this_run(self):
        # the parent starts the worker and nothing else; only the worker can time out
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "gemm.json").write_text(json.dumps({"ok": True, "solver": "stale", "stages": {}}))
            (out / "fusion.json").write_text("unrelated prior run")
            timed_out = subprocess.TimeoutExpired("worker", capture.TIME_LIMIT)
            with patch("capture.subprocess.run", side_effect=timed_out) as run:
                status = capture.main(["--example", "gemm", "--out", tmp, "--solver", "cache=example.json"])
            self.assertNotEqual(status, 0)
            worker, = [call for call in run.call_args_list if "--worker" in call.args[0]]
            self.assertEqual(worker.kwargs["timeout"], capture.TIME_LIMIT)
            self.assertIn("cache=" + str(Path("example.json").resolve()), worker.args[0])
            self.assertFalse(json.loads((out / "gemm.json").read_text())["ok"])
            summary = (out / "summary.md").read_text()
            self.assertIn("timeout", summary)
            self.assertNotIn("stale", summary)
            self.assertNotIn("## fusion", summary)
            self.assertEqual((out / "fusion.json").read_text(), "unrelated prior run")

    def test_summary_lists_each_tile_and_each_kind_of_failure(self):
        pin = "7688e07e522aaeeae91d216bd856d3fcfa2b9a97"
        record = {"solver": "open", "pin": pin, "ok": False, "stages": {
            "input": {"ok": True, "path": ["ik,kj->ij"], "path_matches_requested": True},
            "analysis": {"ok": True, "total_Q": "2*i*j*k/sqrt(S)", "selected": [
                {"name": "out0_1", "inner_tile": ["sqrt(S)"], "outer_tile": ["sqrt(S/3)"], "stream_dim": "k"}]},
            "decomposition": [{"group": "out0_1", "ok": True, "local_domain_dims": ["2", "2", "2"], "p_grid": ["1", "1", "1"]},
                              {"group": "x", "ok": False, "error": "ValueError: no"}],
            "generator": {"ok": True, "path": ["ik,kj->ij"], "path_matches_requested": True,
                          "sdfg": [{"extents": 10, "path": ["ik,kj->ij"]}],
                          "program": "pgrid0 = {1: [1, 1, 1]}\ngrid0 = dace.comm.Cart_create([1, 1, 1])\n"},
            "generator_grids": [
                {"group": "out0_1", "ranks": [1, 2, 4, 8], "size": 1024, "ok": True, "grids": [
                    {"p": 1, "p_grid": ["1", "1", "1"], "local_domain_dims": ["8", "8", "8"], "printed": ["Using all 1 processors."]},
                    {"p": 2, "p_grid": ["2", "1", "1"], "local_domain_dims": ["4", "8", "8"],
                     "printed": ["[1, 1, 1] S0*S1*S2 - X", "Using all 2 processors."]}]},
                {"group": "y", "ok": False, "error": "ValueError: no grid"}]},
            "provenance": {"git": "git version 2.56.1",
                           "harness": {"commit": "deadbeef", "clean": False, "modified_or_staged": [" M repro/capture.py"],
                                       "stray": ["repro/notes.md"], "error": None},
                           "upstream": {"path": "repro/build/dace", "commit": "abc", "matches_pin": False, "clean": True}},
            "invocation": {"argv": ["capture.py", "--example", "gemm"], "cwd": "repro", "PYTHONHASHSEED": "0"},
            "environment": {"host": "host01", "python": "3.10.22", "sympy": "1.9", "opt_einsum": "3.4.0"},
            "solves": [{"name": "out0_1", "phase": "build_statement_graph", "branch": "solver", "Dom_size": "i*j + i*k + j*k",
                        "H_size": "i*j*k", "V": "i*j*k", "rhoOpts": "sqrt(S)/2", "Q": "2*i*j*k/sqrt(S)", "error": None}]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "gemm.json").write_text(json.dumps(record))
            (out / "fusion.json").write_text(json.dumps({"solver": "open", "ok": True, "stages": {}}))  # attests nothing
            capture.write_summary(out)
            summary = (out / "summary.md").read_text()
        gemm, fusion = summary.split("## fusion")
        for expected in ("`ik,kj->ij`", "build_statement_graph", "`i*j + i*k + j*k`", "sqrt(S)/2", "streaming `k`",
                         "local domain ['2', '2', '2']", "**failed:** decomposition: ValueError: no",
                         "**failed:** generator_grids: ValueError: no grid",
                         "- the public generator, given the string alone at extent 10: path `ik,kj->ij`; matches ours: True; "
                         "a program of 2 lines, which is kept and not run",
                         "- grids of `out0_1` as the generator samples them, at 1024 words and extents: "
                         "1: ['1', '1', '1'], 2: ['2', '1', '1']; upstream printed: Using all 1 processors. / Using all 2 processors.",
                         "**failed:** harness tree differs from deadbeef:  M repro/capture.py; untracked repro/notes.md",
                         f"**failed:** upstream checkout abc is not the pin {pin}",
                         "harness commit `deadbeef`, tree clean: False", "which is the pin: False", "hash seed `0`",
                         "host `host01`, Python 3.10.22, SymPy 1.9, opt_einsum 3.4.0, git version 2.56.1"):
            self.assertIn(expected, gemm)
        self.assertIn("**failed:** harness checkout: not attested", fusion)
        self.assertIn("## mttkrp\n\nNo record was written", fusion)
        self.assertNotIn("S0*S1*S2 - X", gemm)  # upstream's other prints stay in the record

    def test_the_parent_hands_its_own_command_on_to_the_worker(self):
        stopped = RuntimeError("stop at the worker")  # the call is recorded before its effect
        with tempfile.TemporaryDirectory() as tmp, patch("capture.run_worker", side_effect=stopped) as run_worker:
            with self.assertRaises(RuntimeError):
                capture.main(["--example", "mttkrp", "--out", tmp])
        command, = [call.args[3] for call in run_worker.call_args_list]
        self.assertEqual(command, capture.Command([sys.argv[0], "--example", "mttkrp", "--out", tmp],
                                                  str(Path.cwd()), str(Path(tmp).resolve())))


def run_in_stand_in(script, cwd, *arguments, seed=None):
    """Run ``script`` in a fresh interpreter against the stand-in and return its stdout, or the failure."""
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if seed is not None:
        environment["PYTHONHASHSEED"] = seed
    completed = subprocess.run([sys.executable, "-c", script, *map(str, arguments)], capture_output=True, text=True,
                               cwd=cwd, env=environment)
    if completed.returncode:
        raise AssertionError(f"the stand-in process failed:\n{completed.stderr}")
    return completed.stdout


class TwoCaptures:
    """Check the claim that two captures of one commit differ only in when and where they were written."""

    SET_ORDER = r"frozenset\(\{'[jk]', '[jk]'\}\)"  # how a record spells a two-letter set upstream iterates

    def check(self, first, second, contraction):
        """Assert the claim for two records of one commit under seed 0.

        ``contraction`` picks from a record the entry that spells such a set, so the comparison
        is known to meet an order the seed decides.
        """
        self.assertEqual((first["invocation"]["PYTHONHASHSEED"], second["invocation"]["PYTHONHASHSEED"]), ("0", "0"))
        self.assertRegex(contraction(first), self.SET_ORDER)  # so the comparison meets an order the seed decides
        self.assertEqual(without_when_and_where(first), without_when_and_where(second))


@unittest.skipUnless(shutil.which("git"), "the capture attests its checkouts with Git")
class StandInPipelineTests(TwoCaptures, unittest.TestCase):
    """Run the stand-in pipeline once and let each test read what it recorded."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name).resolve()
        repro = Path(capture.__file__).resolve().parent
        cls.repo = root / "repo"
        for relative, text in STAND_IN.items():
            (cls.repo / "dace" / relative).parent.mkdir(parents=True, exist_ok=True)
            (cls.repo / "dace" / relative).write_text(text)
        # the stand-in generator prints as upstream does, so its reply is read from the last line
        cls.dirty_exit = json.loads(run_in_stand_in(RUNNER, root, cls.repo, repro).splitlines()[-1])["dirty_exit"]
        cls.commit = subprocess.run(["git", "-C", str(cls.repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                                    text=True).stdout.strip()
        def recorded(directory, name):
            return json.loads((root / directory / f"{name}.json").read_text())
        cls.records = {name: recorded("out", name) for name in capture.EXAMPLES}
        cls.summary = (root / "out" / "summary.md").read_text()
        cls.dirty, cls.wrong_pin = recorded("dirty", "gemm"), recorded("wrong-pin", "gemm")
        cls.mismatch, cls.cached = recorded("mismatch", "fusion"), recorded("cached", "gemm")
        cls.no_program = recorded("no-program", "gemm")
        cls.cache = root / "cached.json"
        cls.again = []
        for letter in "ab":  # one process per record, under the seed run.sh fixes
            run_in_stand_in(ONCE, root, cls.repo, repro, "mttkrp", root / f"again-{letter}", seed="0")
            cls.again.append(json.loads((root / f"again-{letter}" / "mttkrp.json").read_text()))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_each_example_completes_every_stage_and_records_its_solves_with_their_branches(self):
        branches = {"gemm": ["solver"], "fusion": ["constant_intensity"] * 2, "mttkrp": ["solver"] * 3,
                    "2mm": ["solver"] * 2, "chain": ["solver"] * 4, "ritk": ["solver"] * 2}
        for name, record in self.records.items():
            with self.subTest(example=name):
                self.assertTrue(record["ok"], record.get("provenance"))
                self.assertTrue(record["stages"]["input"]["ok"] and record["stages"]["analysis"]["ok"])
                self.assertEqual([solve["branch"] for solve in own_solves(record)], branches[name])
                self.assertEqual(record["symbols"], capture.symbol_map(capture.EXAMPLES[name].einsum))
                self.assertEqual(record["environment"]["dace"], "0.0.0-stand-in")
        self.assertEqual([solve["phase"] for solve in own_solves(self.records["mttkrp"])],
                         ["build_statement_graph", "build_statement_graph", "compare_statement_groups"])

    def test_every_path_attempt_is_recorded_with_whether_it_takes_ours(self):
        for name, record in self.records.items():
            with self.subTest(example=name):
                built = record["stages"]["input"]
                self.assertTrue(built["path_matches_requested"])
                self.assertTrue(capture.matches(built["path"], capture.EXAMPLES[name].requested_path))
                self.assertEqual([attempt["matches_requested_path"] for attempt in built["attempts"]],
                                 [attempt is built["attempts"][-1] for attempt in built["attempts"]])
        # the equal-extent attempt is recorded, and shows the other program upstream would build
        first = self.records["fusion"]["stages"]["input"]["attempts"][0]
        self.assertEqual((first["sample_extents"], first["matches_requested_path"]), ({"i": 8, "j": 8, "k": 8}, False))
        self.assertTrue(capture.matches(first["path"], ("j,k->jk", "jk,ijk->i")))

    def test_a_path_other_than_ours_on_every_attempt_stops_before_the_analysis(self):
        # at equal extents opt_einsum builds the other program, the outer product first
        mismatch, built = self.mismatch, self.mismatch["stages"]["input"]
        self.assertEqual((mismatch["ok"], built["path_matches_requested"], len(built["attempts"])), (False, False, 1))
        self.assertEqual(built["error"], "upstream chose a different contraction path on every attempt")
        self.assertNotIn("analysis", mismatch["stages"])

    def test_every_exchange_names_its_request_and_the_open_solver_that_answered(self):
        exchanges = {name: [exchange for solve in own_solves(record) for exchange in solve["exchanges"]]
                     for name, record in self.records.items()}
        self.assertEqual({exchange["responder"] for found in exchanges.values() for exchange in found}, {"open-solver"})
        self.assertEqual(exchanges["fusion"], [])
        self.assertEqual([exchange["request"] for exchange in exchanges["mttkrp"]],
                         ["j*l + k*l;j*k*l", "i*j*k + i*l + j*k*l;i*j*k*l", "i*j*k + i*l + j*l + k*l;i*j*k*l"])
        self.assertEqual([entry["check"]["passed"] for entry in self.records["mttkrp"]["solver_log"]], [True] * 6)

    def test_the_stand_ins_expressions_tiles_and_decomposition_are_recorded_as_computed(self):
        mttkrp = self.records["mttkrp"]
        self.assertEqual([solve["Dom_size"] for solve in own_solves(mttkrp)],
                         ["j*l + k*l", "i*j*k + i*l + j*k*l", "i*j*k + i*l + j*l + k*l"])
        self.assertEqual(self.records["gemm"]["stages"]["analysis"]["selected"][0]["inner_tile"], ["sqrt(Ss)"] * 3)
        group, = mttkrp["stages"]["analysis"]["selected"]
        self.assertEqual((group["name"], group["inner_tile"]),
                         ("out1_1;out0_1", ["Ss**(1/3)", "Ss**(1/3)", "Ss**(1/3)", "Ss**(2/3)/2"]))
        # the integer local domain floors the outer tile, (2*8/5)**(1/3) at eight words; the inner tile is 8**(1/3)
        decomposition, = mttkrp["stages"]["decomposition"]
        self.assertEqual((decomposition["local_domain_dims"], decomposition["p_grid"]), (["1"] * 4, ["1"] * 4))
        self.assertEqual([float(text) for text in decomposition["inner_tile_at_Ss"][:3]], [2.0, 2.0, 2.0])
        gemm, = self.records["gemm"]["stages"]["decomposition"]
        self.assertEqual((gemm["local_domain_dims"], gemm["outer_tile_at_Ss"]), (["1"] * 3, ["1.63299316185545"] * 3))
        self.assertEqual(gemm["printed"], ["Using all 1 processors."])  # what upstream said is kept, blank lines dropped

    def test_fusion_returns_directly_without_asking_or_tiling(self):
        fusion = self.records["fusion"]
        self.assertEqual(len(own_solves(fusion)), 2)
        self.assertEqual([exchange for solve in own_solves(fusion) for exchange in solve["exchanges"]], [])
        self.assertTrue(all(group["inner_tile"] == [] for group in fusion["stages"]["analysis"]["selected"]))
        selected = [group["name"] for group in fusion["stages"]["analysis"]["selected"]]
        self.assertEqual([step["group"] for step in fusion["stages"]["decomposition"]], selected)  # one per selected group
        self.assertTrue(selected)
        self.assertEqual({step["skipped"] for step in fusion["stages"]["decomposition"]},
                         {"no tile: this group returned before reaching a solver"})

    def test_the_generator_runs_as_the_public_entry_point_and_its_program_stays_out_of_the_harness(self):
        for name, record in self.records.items():
            with self.subTest(example=name):
                generated = record["stages"]["generator"]
                self.assertTrue(generated["ok"], generated)
                # it takes the string alone and builds at its own equal extents; only fusion's other program differs
                self.assertEqual((generated["sdfg"], generated["path_matches_requested"]),
                                 ([{"extents": 10, "path": generated["path"]}], name != "fusion"))
                self.assertIn("dace.comm.Cart_create", generated["program"])
                self.assertFalse((Path.cwd() / capture.GENERATOR_PROGRAM).exists())
                # its analysis is recorded under its own phase, after the capture's; on our path it visits the same groups
                own = own_solves(record)
                theirs = [solve for solve in record["solves"] if solve["phase"] == "generator"]
                self.assertEqual([solve["phase"] for solve in record["solves"]], [solve["phase"] for solve in own] + ["generator"] * len(theirs))
                if generated["path_matches_requested"]:
                    self.assertEqual([solve["name"] for solve in theirs], [solve["name"] for solve in own])
                exchanges = [exchange for solve in record["solves"] for exchange in solve["exchanges"]]
                self.assertEqual(len(record["solver_log"]), len(exchanges))

    def test_the_grids_sampled_as_the_generator_samples_them_are_the_ones_its_program_names(self):
        for name, record in self.records.items():
            with self.subTest(example=name):
                generated = record["stages"]["generator"]
                for step in record["stages"]["generator_grids"]:
                    self.assertEqual((step["ok"], step["ranks"], step["size"]), (True, [1, 2, 4, 8], 1024))
                if not generated["path_matches_requested"]:  # the generator built another program
                    continue
                self.assertEqual(grids_written(generated["program"]), dict(enumerate(grids_sampled(record))))
                tiled = [step for step in record["stages"]["generator_grids"] if not step.get("skipped")]
                self.assertTrue(tiled)
                for step in tiled:  # one grid per rank count, each with what upstream said about the ranks
                    self.assertEqual([grid["p"] for grid in step["grids"]], [1, 2, 4, 8])
                    self.assertTrue(all(grid["printed"] == [f"Using all {grid['p']} processors."] for grid in step["grids"]))

    def test_a_generator_that_stops_before_its_program_has_that_stage_recorded_as_the_failure(self):
        record = self.no_program
        self.assertEqual((record["ok"], record["stages"]["analysis"]["ok"]), (False, True))
        generated = record["stages"]["generator"]
        self.assertEqual((generated["ok"], generated["error"]),
                         (False, "RuntimeError: the stand-in generator stops before its program"))
        self.assertTrue(generated["traceback"].rstrip().endswith("RuntimeError: the stand-in generator stops before its program"))
        self.assertNotIn("program", generated)
        # what ran before it stands: its analysis is logged, and the sampling needs no program
        self.assertEqual(failures(record["provenance"], record["pin"]), [])
        self.assertEqual(len(record["solver_log"]), sum(len(solve["exchanges"]) for solve in record["solves"]))
        self.assertTrue(all(step["ok"] for step in record["stages"]["generator_grids"]))

    def test_upstreams_solver_answers_from_a_cache_of_replies_and_leaves_the_cache_as_it_was(self):
        exchange, = self.records["gemm"]["solves"][0]["exchanges"]
        cached = self.cached
        self.assertEqual((cached["ok"], cached["solver"]), (True, f"cache={self.cache}"))
        # the same exchange, now with upstream's solver named as the responder
        self.assertEqual(cached["solves"][0]["exchanges"], [{**exchange, "responder": "upstream-solver-cache"}])
        self.assertEqual(self.cache.read_text(), json.dumps({exchange["request"]: exchange["response"]}, indent=2))

    def test_capture_attests_a_clean_harness_whose_head_is_the_pin_and_the_command(self):
        for name, record in self.records.items():
            with self.subTest(example=name):
                attested = record["provenance"]
                self.assertEqual((attested["harness"]["commit"], record["pin"]), (self.commit, self.commit))
                self.assertEqual((attested["harness"]["clean"], attested["harness"]["modified_or_staged"], attested["harness"]["stray"]), (True, [], []))
                self.assertEqual((attested["upstream"]["clean"], attested["upstream"]["matches_pin"]), (True, True))
                # the stand-in DaCe is a directory of the same repository, so its checkout is the repository itself
                self.assertEqual((attested["upstream"]["path"], record["dace_source"]), (".", "dace/dace"))
                self.assertEqual((record["solver"], record["invocation"]["out"], record["invocation"]["PYTHONHASHSEED"]),
                                 ("open", str(self.repo.parent / "out"), os.environ.get("PYTHONHASHSEED")))

    def test_summary_states_the_harness_commit_and_a_clean_tree(self):
        self.assertIn("harness commit `" + self.commit + "`, tree clean: True", self.summary)
        self.assertIn("which is the pin: True, tree clean: True", self.summary)
        self.assertIn("hash seed `" + str(os.environ.get("PYTHONHASHSEED")) + "`", self.summary)

    def test_a_modified_file_keeps_the_record_incomplete_with_a_non_zero_exit_and_is_named(self):
        # the analysis itself ran; what keeps the record incomplete is the attestation, which names the file
        dirty = self.dirty
        self.assertEqual((dirty["ok"], dirty["stages"]["analysis"]["ok"], self.dirty_exit), (False, True, 1))
        # the stand-in's two checkouts are one repository, so each attestation names it
        self.assertEqual(failures(dirty["provenance"], dirty["pin"]),
                         [f"{tree} tree differs from {self.commit}:  M dace/dace/__init__.py" for tree in ("harness", "upstream")])

    def test_an_upstream_commit_other_than_the_pin_keeps_the_record_incomplete(self):
        wrong = self.wrong_pin
        self.assertEqual((wrong["ok"], wrong["stages"]["analysis"]["ok"]), (False, True))
        self.assertEqual(failures(wrong["provenance"], "0" * 40),
                         ["upstream checkout " + self.commit + " is not the pin " + "0" * 40])

    def test_against_the_stand_in_two_captures_in_separate_processes_under_one_hash_seed_agree_but_for_when_and_where(self):
        first, second = self.again
        self.check(first, second, lambda record: record["stages"]["input"]["attempts"][0]["contraction_list"][1])


@unittest.skipUnless(shutil.which("git") and (capture.DACE / "dace" / "__init__.py").exists(),
                     "needs Git and the pinned DaCe source under build/; run bootstrap.sh")
class PinnedUpstreamTests(TwoCaptures, unittest.TestCase):
    """Capture the pinned upstream twice, as run.sh starts it, in separate processes under the fixed seed."""

    @classmethod
    def setUpClass(cls):
        # mttkrp: the example whose record holds the most that upstream iterates from sets
        cls.temp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temp.name).resolve()
        cls.script = Path(capture.__file__).resolve()
        cls.root = subprocess.run(["git", "-C", str(cls.script.parent), "rev-parse", "--show-toplevel"], check=True,
                                  capture_output=True, text=True).stdout.strip()
        cls.records = []
        for letter in "ab":
            completed = subprocess.run([sys.executable, str(cls.script), "--example", "mttkrp", "--solver", "open",
                                        "--out", str(cls.out / letter)], capture_output=True, text=True,
                                       env={**os.environ, "PYTHONHASHSEED": "0"})
            if not (cls.out / letter / "mttkrp.json").exists():
                raise AssertionError(f"the capture into {cls.out / letter} wrote no record:\n{completed.stdout}{completed.stderr}")
            cls.records.append(json.loads((cls.out / letter / "mttkrp.json").read_text()))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_against_the_pinned_upstream_two_captures_in_separate_processes_under_one_hash_seed_agree_but_for_when_and_where(self):
        first, second = self.records
        self.assertTrue(first["stages"]["analysis"]["ok"] and second["stages"]["analysis"]["ok"])
        self.check(first, second, lambda record: record["stages"]["input"]["attempts"][0]["contraction_list"][1])

    def test_a_workers_record_describes_the_command_of_its_parent(self):
        # the worker's own command line names only the staging directory and the handed-on command
        given = Path.cwd()
        self.assertEqual(self.records[0]["invocation"], {
            "argv": [str(self.script.relative_to(self.root)), "--example", "mttkrp", "--solver", "open", "--out", str(self.out / "a")],
            "cwd": os.path.relpath(given, self.root) if given.is_relative_to(self.root) else str(given),
            "python": sys.executable, "PYTHONHASHSEED": "0", "out": str(self.out / "a")})

    def test_the_sampled_grids_are_the_generators_own_and_no_program_is_left_in_the_harness(self):
        # the capture replays the generator's sampling on the group it selected; the generator's own
        # program, written from the group it selected itself, names the grids it computed
        record = self.records[0]
        generated = record["stages"]["generator"]
        self.assertTrue(generated["ok"] and generated["path_matches_requested"], generated.get("error"))
        self.assertEqual(grids_written(generated["program"]), dict(enumerate(grids_sampled(record))))
        self.assertFalse((Path.cwd() / capture.GENERATOR_PROGRAM).exists())


if __name__ == "__main__":
    unittest.main()
