"""Check that the recorder files a statement's facts under the right solve call, using a stand-in."""

import json
import unittest

from recorder import Recorder, branch, describe

REPLY = '{"variables": ["i", "j", "k"], "rhoOpts": ["sqrt(S)/2"]}'


class AccessParams:
    """Hold what upstream's access parameters hold."""

    def __init__(self, ssa_dim=(), offsets=()):
        self.ssa_dim, self.offsets = list(ssa_dim), set(offsets)


class OutputArrayParams:
    """Hold what upstream's output access parameters hold."""

    def __init__(self, base_access, wcr, ssa_dim=()):
        self.baseAccess, self.wcr, self.ssa_dim = base_access, wcr, list(ssa_dim)


class Statement:
    """Offer the methods and attributes of upstream's ``SoapStatement`` that the recorder reads."""

    def __init__(self, name, dom="i*j + i*k + j*k", work="i*j*k"):
        self.name, self.subgraph, self.dom, self.work = name, {name}, dom, work
        self.variables = []  # upstream's default until parse_solution assigns them
        self.inner_tile, self.outer_tile = [], []  # upstream's dataclass fields, empty until a reply fills them
        self.phis = {"inp0_0": {"i*k": AccessParams(offsets=[(0, 0)])}}
        self.output_accesses = {"out0_1": OutputArrayParams("i*j", True, [["k", "k", 1]])}

    def calculate_dominator_size(self):
        self.Dom_size = self.dom

    def calculate_H_size(self):
        self.H_size = self.work

    def count_V(self):
        self.V = self.work

    def solve(self, solver):
        self.calculate_dominator_size()
        self.calculate_H_size()
        self.count_V()
        if self.dom == "i*j*k + i*j":  # upstream returns at constant intensity before its solver
            self.rhoOpts, self.Q = "1", "i*j*k"
            return
        if solver is not None:
            self.parse_solution(solver.send_command(f"{self.Dom_size};{self.H_size}"))
            self.H_size = "i*j*k"
        self.Q = "i*j*k/2"

    def parse_solution(self, reply):
        self.variables = json.loads(reply)["variables"]  # upstream: sp.symbols(...), in the reply's order
        self.rhoOpts = "sqrt(S)/2"
        self.replies_seen = reply


class Solver:
    """Answer like upstream's solver, or fail on request."""

    def __init__(self, error=None, reply=REPLY):
        self.error, self.reply, self.requests = error, reply, []

    def send_command(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.reply


class RecorderTests(unittest.TestCase):
    def test_solver_path_records_expressions_exchange_and_result(self):
        recorder, solver = Recorder(), Solver()
        recorder.attach(Statement)
        Statement("c_1").solve(recorder.watch(solver, "open-solver"))
        record, = recorder.solves
        self.assertEqual((record["name"], record["branch"], record["phase"]), ("c_1", "solver", None))
        self.assertEqual((record["Dom_size"], record["H_size"], record["V"]), ("i*j + i*k + j*k", "i*j*k", "i*j*k"))
        self.assertEqual(record["H_size_after_solve"], "i*j*k")
        self.assertEqual(record["exchanges"],
                         [{"request": "i*j + i*k + j*k;i*j*k", "responder": "open-solver", "response": REPLY}])
        self.assertEqual(record["replies"], [REPLY])
        self.assertEqual((record["Q"], record["rhoOpts"]), ("i*j*k/2", "sqrt(S)/2"))
        self.assertEqual(record["variables"], ["i", "j", "k"])
        self.assertEqual(record["phis"]["inp0_0"]["i*k"]["offsets"], [[0, 0]])
        self.assertEqual(record["output_accesses"]["out0_1"],
                         {"baseAccess": "i*j", "wcr": True, "ssa_dim": ["['k', 'k', 1]"]})
        self.assertEqual(solver.requests, ["i*j + i*k + j*k;i*j*k"])

    def test_first_solve_keeps_the_variables_in_the_order_of_the_raw_reply(self):
        # Upstream assigns the variables inside parse_solution, so the statement has none before
        # the first solve; the record must show them afterwards, as the reply spells them.
        reply = '{"variables": ["k", "j", "i"], "rhoOpts": ["sqrt(S)/2"]}'
        recorder = Recorder()
        recorder.attach(Statement)
        Statement("c_1").solve(recorder.watch(Solver(reply=reply), "open-solver"))
        record, = recorder.solves
        self.assertEqual(record["replies"], [reply])
        self.assertEqual(record["variables"], ["k", "j", "i"])
        self.assertEqual(record["variables"], json.loads(record["replies"][0])["variables"])

    def test_direct_return_records_no_reply_no_variables_and_no_tile(self):
        # Fusion's statements return at constant intensity: upstream never asks its solver.
        recorder = Recorder()
        recorder.attach(Statement)
        solver = recorder.watch(Solver(), "open-solver")
        Statement("h_1", "i*j*k + i*j", "i*j*k").solve(solver)
        record, = recorder.solves
        self.assertEqual((record["branch"], record["rhoOpts"], record["Q"]), ("constant_intensity", "1", "i*j*k"))
        self.assertEqual((record["replies"], record["exchanges"], record["variables"], solver.requests), ([], [], [], []))
        self.assertEqual((record["inner_tile"], record["outer_tile"]), ([], []))
        self.assertFalse({"Xopts", "xpart_dims", "stream_dim"} & record.keys())

    def test_each_direct_return_branch_is_named(self):
        recorder = Recorder()
        recorder.attach(Statement)
        Statement("a_1", "i*j*k + i*j").solve(None)
        Statement("b_1", "i*j", "i*j*k").solve(None)
        Statement("c_1", "5", "i*j*k").solve(None)
        self.assertEqual([record["branch"] for record in recorder.solves],
                         ["constant_intensity", "free_parameter", "no_free_symbols"])

    def test_an_error_inside_solve_is_recorded_and_reraised(self):
        recorder = Recorder()
        recorder.attach(Statement)
        with self.assertRaises(RuntimeError):
            Statement("c_1").solve(recorder.watch(Solver(RuntimeError("solver gone")), "test-solver"))
        record, = recorder.solves
        self.assertEqual(record["error"], "RuntimeError: solver gone")
        self.assertIn("Traceback", record["traceback"])
        self.assertEqual(record["exchanges"][0]["error"], "RuntimeError: solver gone")
        self.assertEqual(record["branch"], "solver")
        self.assertEqual(Recorder()._stack, [])  # nothing is left on the recorder's stack

    def test_phase_names_the_stage_that_asked(self):
        recorder = Recorder()
        recorder.attach(Statement)
        recorder.phase = "build_statement_graph"
        Statement("c_1").solve(None)
        recorder.phase = "compare_statement_groups"
        Statement("c_1;c_2").solve(None)
        self.assertEqual([record["phase"] for record in recorder.solves], ["build_statement_graph", "compare_statement_groups"])
        self.assertEqual(recorder.solves[1]["subgraph"], ["c_1;c_2"])

    def test_describe_keeps_upstream_absent_results_absent(self):
        described = describe(Statement("c_1"))
        self.assertNotIn("Q", described)
        self.assertNotIn("stream_dim", described)
        self.assertEqual(described["variables"], [])

    def test_doctests(self):
        import doctest
        import recorder
        self.assertEqual(doctest.testmod(recorder).failed, 0)


if __name__ == "__main__":
    unittest.main()
