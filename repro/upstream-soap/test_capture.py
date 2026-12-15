"""Check the capture's plumbing: its helpers, its summary and a whole run against a stand-in pipeline.

The stand-in is not upstream. It is a few dozen lines that speak the same protocol: the same
request string and reply format, and the same method names. Running the capture against it
exercises the stages, records and summary before the pinned source is run on another machine.
"""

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

STAND_IN = {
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
        # like upstream: the contraction keeps its subscript string, here "ik,kj->ij"
        contractions.append((positions, (), string, (8, 8), "GEMM"))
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
        self.p_grid = [1] * len(self.variables)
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
        # Like upstream: every statement on its own, then a statement fused with the one before it.
        order, selected = list(self.atomic.values()), []
        for index, statement in enumerate(order):
            fused = None
            if index:
                producer, base = order[index - 1], order[index - 1].name.rsplit("_", 1)[0]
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
}

RUNNER = '''
import json, math, subprocess, sys, types
from pathlib import Path

root = Path(sys.argv[1])
# The capture attests the repository it runs from and the checkout it analyzes, so the stand-in
# needs both: this repository holds the stand-in DaCe, and its HEAD stands in for the pin.
git = lambda *args: subprocess.run(["git", "-C", str(root), "-c", "user.name=stand-in", "-c", "user.email=stand-in@t",
                                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()
git("init", "-q")
git("add", "-A")
git("commit", "-q", "-m", "stand-in")
terms_of = lambda subscripts: subscripts.split("->")[0].split(",")

def contract_path(subscripts, *arrays, optimize=None):
    # A port of opt_einsum 3.3.0 for the stand-in. paths.optimal searches depth-first over
    # pairs in ascending order, charges a contraction the product of the extents of all its
    # indices doubled when an index is summed, and lets only a strictly better path replace
    # the best. contract_path spells the operand at the higher position first and orders an
    # intermediate's indices by first appearance.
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

    # paths.ssa_to_linear: the search names a new tensor by the next unused id; the
    # path it returns recycles the positions of the tensors already contracted.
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

stub = types.ModuleType("opt_einsum")
stub.contract_path = contract_path
sys.modules["opt_einsum"] = stub
sys.path.insert(0, sys.argv[2])
import capture
spec = capture.parse_solver
capture.PIN = git("rev-parse", "HEAD")
capture.HERE = root / "here"
capture.HERE.mkdir()
capture.DACE = root / "dace"
out = root.parent / "out"  # records stay outside the stand-in repository
records = {name: capture.capture(name, spec("open"), out) for name in capture.EXAMPLES}
capture.write_summary(out)
from dataclasses import replace
capture.EXAMPLES["fusion"] = replace(capture.EXAMPLES["fusion"], sample_extents=({"i": 8, "j": 8, "k": 8},))
mismatch = capture.capture("fusion", spec("open"), root.parent / "mismatch")
assert not mismatch["ok"] and not mismatch["stages"]["input"]["path_matches_requested"]
assert mismatch["stages"]["input"]["attempts"] and "analysis" not in mismatch["stages"]
exchange, = records["gemm"]["solves"][0]["exchanges"]
cache = root.parent / "cached.json"
content = json.dumps({exchange["request"]: exchange["response"]}, indent=2)
cache.write_text(content)
cached = capture.capture("gemm", spec("cache=" + str(cache)), root.parent / "cached")
assert cached["ok"], cached
# the same exchange, now answered by upstream's solver from the cache of the open solver's reply
assert cached["solves"][0]["exchanges"] == [{**exchange, "responder": "upstream-solver-cache"}], cached
assert cache.read_text() == content
# A modified harness file keeps the record incomplete and makes the worker exit non-zero, although
# the analysis itself ran; an upstream commit other than the pin does the same.
dirty = root.parent / "dirty"
(root / "dace" / "dace" / "__init__.py").write_text("__version__ = '0.0.0-edited'")
status = capture.main(["--worker", "--solver", "open", "--example", "gemm", "--out", str(dirty)])
assert status == 1, status
git("checkout", "--", "dace/dace/__init__.py")
capture.write_summary(dirty)
wrong = root.parent / "wrong-pin"
capture.PIN = "0" * 40
assert not capture.capture("gemm", spec("open"), wrong)["ok"]
capture.write_summary(wrong)
print(json.dumps({name: record["ok"] for name, record in records.items()}))
'''


class HelperTests(unittest.TestCase):
    def test_symbols_follow_first_appearance_in_the_inputs(self):
        self.assertEqual(capture.symbol_map("ik,kj->ij"), {"S0": "i", "S1": "k", "S2": "j"})
        self.assertEqual(capture.symbol_map("ijk,jl,kl->il"), {"S0": "i", "S1": "j", "S2": "k", "S3": "l"})

    def test_each_example_requests_the_path_of_our_sequential_program(self):
        self.assertEqual(capture.EXAMPLES["fusion"].requested_path, ("ijk,k->ij", "ij,j->i"))
        self.assertEqual(capture.EXAMPLES["mttkrp"].requested_path, ("jl,kl->jkl", "ijk,jkl->il"))
        self.assertTrue(all(example.sample_extents for example in capture.EXAMPLES.values()))

    def test_paths_compare_as_contractions_not_as_spellings(self):
        # opt_einsum writes the higher operand first; upstream swaps and permutes its BLAS-like cases.
        self.assertTrue(capture.matches(("kj,ik->ij"), ("ik,kj->ij")))
        self.assertTrue(capture.matches(("k,ijk->ji", "j,ji->i"), ("ijk,k->ij", "ij,j->i")))
        self.assertTrue(capture.matches(("kl,jl->klj", "klj,ijk->il"), ("jl,kl->jkl", "ijk,jkl->il")))
        self.assertFalse(capture.matches(("j,k->jk", "jk,ijk->i"), ("ijk,k->ij", "ij,j->i")))

    def test_solver_choice_is_parsed_once_and_labels_its_responder(self):
        choices = ("open", "upstream", "cache=replies.json")
        self.assertEqual([capture.parse_solver(choice) for choice in choices],
                         [capture.SolverSpec("open", None), capture.SolverSpec("upstream", None), capture.SolverSpec("cache", Path("replies.json"))])
        self.assertEqual([str(capture.parse_solver(choice)) for choice in choices], list(choices))
        self.assertEqual([capture.responder(capture.parse_solver(choice)) for choice in choices],
                         ["open-solver", "upstream-solver", "upstream-solver-cache"])

    def test_unknown_solver_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown solver"):
            capture.parse_solver("matlab")

    def test_doctests(self):
        import doctest
        self.assertEqual(doctest.testmod(capture).failed, 0)


class SummaryTests(unittest.TestCase):
    def test_timed_out_single_example_replaces_stale_success_and_summarizes_only_this_run(self):
        run_worker_process = subprocess.run  # the parent also asks Git before launching; only the worker times out

        def time_out_worker(command, **kwargs):
            if "--worker" in command:
                raise subprocess.TimeoutExpired("worker", 1800)
            return run_worker_process(command, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "gemm.json").write_text(json.dumps({"ok": True, "solver": "stale", "stages": {}}))
            (out / "fusion.json").write_text("unrelated prior run")
            with patch("capture.subprocess.run", side_effect=time_out_worker) as run:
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
                              {"group": "x", "ok": False, "error": "ValueError: no"}]},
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
                         "**failed:** harness tree differs from deadbeef:  M repro/capture.py; untracked repro/notes.md",
                         f"**failed:** upstream checkout abc is not the pin {pin}",
                         "harness commit `deadbeef`, tree clean: False", "which is the pin: False", "hash seed `0`",
                         "host `host01`, Python 3.10.22, SymPy 1.9, opt_einsum 3.4.0, git version 2.56.1"):
            self.assertIn(expected, gemm)
        self.assertIn("**failed:** harness checkout: not attested", fusion)
        self.assertIn("## mttkrp\n\nNo record was written", fusion)


@unittest.skipUnless(shutil.which("git"), "the capture attests its checkouts with Git")
class StandInPipelineTests(unittest.TestCase):
    """Run the stand-in pipeline once and let each test read what it recorded."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        repro = Path(capture.__file__).resolve().parent
        root = Path(cls.temp.name)
        cls.repo = root / "repo"  # the stand-in repository the capture attests; its HEAD stands in for the pin
        for relative, text in STAND_IN.items():
            (cls.repo / "dace" / relative).parent.mkdir(parents=True, exist_ok=True)
            (cls.repo / "dace" / relative).write_text(text)
        completed = subprocess.run([sys.executable, "-c", RUNNER, str(cls.repo), str(repro)], capture_output=True,
                                    text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, cwd=root)
        if completed.returncode:
            raise AssertionError(f"the stand-in pipeline failed:\n{completed.stderr}")
        cls.outcomes = json.loads(completed.stdout)
        cls.records = {name: json.loads((root / "out" / f"{name}.json").read_text()) for name in capture.EXAMPLES}
        cls.summary = (root / "out" / "summary.md").read_text()
        cls.commit = subprocess.run(["git", "-C", str(cls.repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                                    text=True).stdout.strip()
        cls.dirty = json.loads((root / "dirty" / "gemm.json").read_text())
        cls.dirty_summary = (root / "dirty" / "summary.md").read_text()
        cls.wrong_pin = json.loads((root / "wrong-pin" / "gemm.json").read_text())
        cls.wrong_pin_summary = (root / "wrong-pin" / "summary.md").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_every_stage_is_recorded_against_a_stand_in_that_speaks_upstreams_protocol(self):
        self.assertEqual(self.outcomes, {"gemm": True, "fusion": True, "mttkrp": True})
        self.assertEqual([s["branch"] for s in self.records["gemm"]["solves"]], ["solver"])
        self.assertEqual([s["branch"] for s in self.records["fusion"]["solves"]],
                         ["constant_intensity", "constant_intensity", "constant_intensity"])
        mttkrp = self.records["mttkrp"]
        self.assertEqual([s["branch"] for s in mttkrp["solves"]], ["solver", "solver", "solver"])
        self.assertEqual([s["phase"] for s in mttkrp["solves"]],
                         ["build_statement_graph", "build_statement_graph", "compare_statement_groups"])
        self.assertTrue(all(entry["check"]["passed"] for entry in mttkrp["solver_log"]))
        self.assertEqual(len(mttkrp["solver_log"]), 3)
        for name, record in self.records.items():
            built = record["stages"]["input"]
            self.assertTrue(built["path_matches_requested"], name)
            self.assertTrue(capture.matches(built["path"], capture.EXAMPLES[name].requested_path))
            self.assertTrue(all(attempt["matches_requested_path"] == (attempt is built["attempts"][-1])
                                for attempt in built["attempts"]))
            self.assertEqual(record["symbols"], capture.symbol_map(capture.EXAMPLES[name].einsum))
            self.assertEqual(record["environment"]["dace"], "0.0.0-stand-in")
        self.assertEqual([s["Dom_size"] for s in mttkrp["solves"]],
                         ["j*l + k*l", "i*j*k + i*l + j*k*l", "i*j*k + i*l + j*l + k*l"])
        self.assertEqual(self.records["gemm"]["stages"]["analysis"]["selected"][0]["inner_tile"], ["sqrt(Ss)"] * 3)
        self.assertEqual(mttkrp["stages"]["analysis"]["selected"][0]["name"], "out1_1;out0_1")
        self.assertEqual(mttkrp["stages"]["analysis"]["selected"][0]["inner_tile"],
                         ["Ss**(1/3)", "Ss**(1/3)", "Ss**(1/3)", "Ss**(2/3)/2"])
        # the integer local domain floors the outer tile, (2*8/5)**(1/3) at eight words; the inner tile is 8**(1/3)
        decomposition, = mttkrp["stages"]["decomposition"]
        self.assertEqual(decomposition["local_domain_dims"], ["1", "1", "1", "1"])
        self.assertEqual([float(text) for text in decomposition["inner_tile_at_Ss"][:3]], [2.0, 2.0, 2.0])
        gemm_decomposition, = self.records["gemm"]["stages"]["decomposition"]
        self.assertEqual((gemm_decomposition["local_domain_dims"], gemm_decomposition["outer_tile_at_Ss"]),
                         (["1", "1", "1"], ["1.63299316185545", "1.63299316185545", "1.63299316185545"]))
        self.assertEqual([s["exchanges"][0]["request"] for s in mttkrp["solves"]],
                         ["j*l + k*l;j*k*l", "i*j*k + i*l + j*k*l;i*j*k*l", "i*j*k + i*l + j*l + k*l;i*j*k*l"])
        # the equal-extent attempt is recorded, and shows the other program upstream would build
        first = self.records["fusion"]["stages"]["input"]["attempts"][0]
        self.assertEqual((first["sample_extents"], first["matches_requested_path"]), ({"i": 8, "j": 8, "k": 8}, False))
        self.assertTrue(capture.matches(first["path"], ("j,k->jk", "jk,ijk->i")))

    def test_capture_attests_a_clean_harness_whose_head_is_the_pin_and_the_command(self):
        for name, record in self.records.items():
            with self.subTest(example=name):
                attested = record["provenance"]
                self.assertEqual((attested["harness"]["commit"], record["pin"]), (self.commit, self.commit))
                self.assertTrue(attested["harness"]["clean"], attested)
                self.assertEqual((attested["harness"]["modified_or_staged"], attested["harness"]["stray"]), ([], []))
                self.assertTrue(attested["upstream"]["clean"] and attested["upstream"]["matches_pin"], attested)
                # the stand-in DaCe is a directory of the same repository, so its checkout is the repository itself
                self.assertEqual((attested["upstream"]["path"], record["dace_source"]), (".", "dace/dace"))
                self.assertEqual((record["solver"], record["invocation"]["out"], record["invocation"]["PYTHONHASHSEED"]),
                                 ("open", str(self.repo.parent / "out"), os.environ.get("PYTHONHASHSEED")))

    def test_each_exchange_names_the_solver_that_answered(self):
        self.assertEqual({exchange["responder"] for record in self.records.values()
                          for solve in record["solves"] for exchange in solve["exchanges"]}, {"open-solver"})

    def test_fusion_returns_directly_without_asking_or_tiling(self):
        fusion = self.records["fusion"]
        self.assertEqual((fusion["solver_log"], len(fusion["solves"])), ([], 3))
        self.assertTrue(all(group["inner_tile"] == [] for group in fusion["stages"]["analysis"]["selected"]))
        self.assertTrue(fusion["stages"]["decomposition"])  # one entry per selected group, each without a tile
        self.assertEqual({step["skipped"] for step in fusion["stages"]["decomposition"]},
                         {"no tile: this group returned before reaching a solver"})

    def test_summary_states_the_harness_commit_and_a_clean_tree(self):
        self.assertIn("harness commit `" + self.commit + "`, tree clean: True", self.summary)
        self.assertIn("which is the pin: True, tree clean: True", self.summary)
        self.assertIn("hash seed `" + str(os.environ.get("PYTHONHASHSEED")) + "`", self.summary)

    def test_a_modified_harness_file_keeps_the_record_incomplete_and_the_exit_non_zero(self):
        # the runner asserted the worker's exit status; the record shows why, with the analysis itself complete
        dirty = self.dirty
        self.assertEqual((dirty["ok"], dirty["stages"]["analysis"]["ok"]), (False, True))
        self.assertEqual((dirty["provenance"]["harness"]["clean"], dirty["provenance"]["harness"]["modified_or_staged"]),
                         (False, [" M dace/dace/__init__.py"]))
        self.assertIn("**failed:** harness tree differs from " + self.commit + ":  M dace/dace/__init__.py", self.dirty_summary)

    def test_an_upstream_commit_other_than_the_pin_keeps_the_record_incomplete(self):
        wrong = self.wrong_pin
        self.assertEqual((wrong["ok"], wrong["provenance"]["upstream"]["clean"], wrong["provenance"]["upstream"]["matches_pin"]),
                         (False, True, False))
        self.assertIn("**failed:** upstream checkout " + self.commit + " is not the pin " + "0" * 40, self.wrong_pin_summary)


if __name__ == "__main__":
    unittest.main()
