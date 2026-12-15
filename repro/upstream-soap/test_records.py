"""Check that the committed host01 records are complete, attested and agree with what spec 06 observed.

The controls below spell the rows of the spec's findings table as data. A record replaced by one
from another solver, a dirty harness tree or a different upstream commit fails here, as does one
that disagrees with the observation. Upstream prints some sets in hash order; `run.sh` fixes the
seed, but such entries are still compared as sets, never as text, so a capture started another
way is judged by its content.
"""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

import capture

HERE = Path(__file__).resolve().parent
PIN = (HERE / "PIN").read_text().strip()
HARNESS_COMMIT = "14c75892e6b35dcab0996c3ecb59f957cd7e571a"  # the harness the records attest; restate it when recapturing
NO_TILE = "no tile: this group returned before reaching a solver"
SOLVE_KEYS = ("phase", "name", "Dom_size", "H_size", "V", "branch", "rhoOpts", "Q")

CONTROLS = {
    "gemm": {
        "attempts": [({"i": 8, "k": 8, "j": 8}, True)],
        "path": ("ik,kj->ij",),
        "selected": ["out0_1"],
        "total_Q": "2*S0*S1*S2/sqrt(Ss)",
        "solves": [
            ("build_statement_graph", "contraction_inp0_inp1", "i*j + i*k + j*k", "i*j*k", "S0*S1*S2", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2/sqrt(Ss)"),
            ("compare_statement_groups", "out0_1", "i*j + i*k + j*k", "i*j*k", "S0*S1*S2", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2/sqrt(Ss)")],
        "requests": ["i*j + i*k + j*k;i*j*k", "i*j + i*k + j*k;i*j*k"],
        "tile": (["out0_1"], ["sqrt(Ss)", "sqrt(Ss)", "streaming"], "k"),
        "decomposition": [("out0_1", ["8", "8", "8"], ["1", "1", "1"])],
    },
    "fusion": {
        # equal extents build the other program, the outer product first; ours needs k above 2*i with j below k
        "attempts": [({"i": 8, "j": 8, "k": 8}, False), ({"i": 4, "j": 4, "k": 64}, True)],
        "path": ("ijk,k->ij", "ij,j->i"),
        "selected": ["out1_1", "out0_1"],  # separate groups, although the fused candidate was compared
        "total_Q": "S0*S1*(S2 + 1)",
        "solves": [
            ("build_statement_graph", "contraction_inp0_inp1", "i*j*k + i*j", "i*j*k", "S0*S1*S2", "constant_intensity", "1", "S0*S1*S2"),
            ("build_statement_graph", "contraction_out0_inp2", "i*j + i + j", "i*j", "S0*S1", "constant_intensity", "1", "S0*S1"),
            ("compare_statement_groups", "out1_1", "i*j + i + j", "i*j", "S0*S1", "constant_intensity", "1", "S0*S1"),
            ("compare_statement_groups", "out1_1;out0_1", "i*j*k", "i*j*k", "S0*S1*S2", "constant_intensity", "1", "S0*S1*S2"),
            ("compare_statement_groups", "out0_1", "i*j*k + i*j", "i*j*k", "S0*S1*S2", "constant_intensity", "1", "S0*S1*S2")],
        "requests": [],
        "tile": ([], [], None),
        "decomposition": [("out1_1", NO_TILE), ("out0_1", NO_TILE)],
    },
    "mttkrp": {
        "attempts": [({"i": 8, "j": 8, "k": 8, "l": 8}, True)],
        "path": ("jl,kl->jkl", "ijk,jkl->il"),
        "selected": ["out1_1;out0_1"],
        "total_Q": "3*S0*S1*S2*S3/Ss**(2/3)",
        "solves": [
            ("build_statement_graph", "contraction_inp2_inp1", "j*l + k*l", "j*k*l", "S1*S2*S3", "solver", "Ss", "S1*S2*S3/Ss"),
            ("build_statement_graph", "contraction_inp0_out0", "i*j*k + i*l + j*k*l", "i*j*k*l", "S0*S1*S2*S3", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2*S3/sqrt(Ss)"),
            ("compare_statement_groups", "out1_1", "i*j*k + i*l + j*k*l", "i*j*k*l", "S0*S1*S2*S3", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2*S3/sqrt(Ss)"),
            ("compare_statement_groups", "out1_1;out0_1", "i*j*k + i*l + j*l + k*l", "i*j*k*l", "S0*S1*S2*S3", "solver",
             "Ss**(2/3)/3", "3*S0*S1*S2*S3/Ss**(2/3)")],
        # four exchanges, three distinct requests: the consumer alone was solved twice; the fused group has i*l
        "requests": ["j*l + k*l;j*k*l", "i*j*k + i*l + j*k*l;i*j*k*l", "i*j*k + i*l + j*k*l;i*j*k*l",
                     "i*j*k + i*l + j*l + k*l;i*j*k*l"],
        "tile": (["out1_1;out0_1"], ["Ss**(1/3)", "streaming", "Ss**(1/3)", "Ss**(2/3)/2"], "j"),
        "decomposition": [("out1_1;out0_1", ["8", "8", "8", "8"], ["1", "1", "1", "1"])],
    },
}


class RecordTests(unittest.TestCase):
    def load_records(self):
        """Load the three committed records."""
        return {name: json.loads((HERE / "observed" / f"{name}-open" / f"{name}.json").read_text()) for name in CONTROLS}

    def test_each_record_is_complete_and_attests_a_clean_harness_at_the_pin(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                self.assertEqual((record["example"], record["solver"], record["ok"], record["pin"]), (name, "open", True, PIN))
                harness, upstream = record["provenance"]["harness"], record["provenance"]["upstream"]
                self.assertEqual((harness["commit"], harness["clean"], harness["error"]),
                                 (HARNESS_COMMIT, True, None))
                self.assertEqual((harness["modified_or_staged"], harness["stray"]), ([], []))
                # the capture's own files in the making are listed but tolerated
                self.assertTrue(all(path.startswith(f"repro/upstream-soap/observed/{name}-open/") for path in harness["untracked"]),
                                harness["untracked"])
                self.assertEqual((upstream["path"], upstream["commit"], upstream["matches_pin"], upstream["clean"], upstream["error"]),
                                 ("repro/upstream-soap/build/dace", PIN, True, True, None))
                self.assertEqual((upstream["modified_or_staged"], upstream["untracked"], upstream["stray"]), ([], [], []))
                self.assertEqual(record["dace_source"], "repro/upstream-soap/build/dace/dace")

    def test_each_record_names_its_invocation_and_the_pinned_environment_on_host01(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                self.assertEqual(record["invocation"], {
                    "argv": ["repro/upstream-soap/capture.py", "--example", name, "--solver", "open", "--out", f"observed/{name}-open"],
                    "cwd": "repro/upstream-soap", "python": record["invocation"]["python"], "PYTHONHASHSEED": "0",
                    "out": f"repro/upstream-soap/observed/{name}-open"})
                self.assertTrue(record["invocation"]["python"].endswith("/envs/deinsum-upstream-soap/bin/python"))
                found = record["environment"]
                self.assertEqual((found["host"], found["python"], found["sympy"], found["numpy"], found["networkx"], found["dace"]),
                                 ("host01", "3.10.22", "1.9", "1.23.5", "2.8.8", "0.14.1"))
                self.assertEqual({key: found[key] for key in ("opt_einsum", "scipy", "dill", "astunparse", "ply", "aenum", "six", "yaml")},
                                 {"opt_einsum": "3.4.0", "scipy": "1.15.2", "dill": "0.4.1", "astunparse": "1.6.3", "ply": "3.11",
                                  "aenum": "3.1.18", "six": "1.17.0", "yaml": "6.0.3"})

    def test_every_path_attempt_and_the_chosen_binary_path_match_the_observation(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                built, control = record["stages"]["input"], CONTROLS[name]
                self.assertEqual([(attempt["sample_extents"], attempt["matches_requested_path"]) for attempt in built["attempts"]],
                                 [(extents, matched) for extents, matched in control["attempts"]])
                self.assertTrue(built["path_matches_requested"])
                self.assertEqual(len(built["path"]), len(control["path"]))
                self.assertTrue(capture.matches(built["path"], control["path"]))
                self.assertEqual(built["requested_path"], list(capture.EXAMPLES[name].requested_path))
                if name == "fusion":  # the first attempt records the program upstream builds at equal extents
                    first = built["attempts"][0]
                    self.assertTrue(capture.matches(first["path"], ("j,k->jk", "jk,ijk->i")))
                    self.assertEqual(first["sample_extents"], {"i": 8, "j": 8, "k": 8})

    def test_every_solve_matches_its_observed_expressions_branch_intensity_and_bound(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                solves = record["solves"]
                self.assertEqual([tuple(solve[key] for key in SOLVE_KEYS) for solve in solves], CONTROLS[name]["solves"])
                self.assertEqual([exchange["request"] for solve in solves for exchange in solve["exchanges"]], CONTROLS[name]["requests"])
                self.assertTrue(all(solve["error"] is None for solve in solves))

    def test_every_exchange_came_from_the_open_solver_passed_its_numerical_check_and_set_the_variables(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                exchanges = [exchange for solve in record["solves"] for exchange in solve["exchanges"]]
                self.assertEqual({exchange["responder"] for exchange in exchanges}, {"open-solver"} if exchanges else set())
                self.assertTrue(all("error" not in exchange for exchange in exchanges))
                for solve in record["solves"]:
                    self.assertEqual(solve["replies"], [exchange["response"] for exchange in solve["exchanges"]])
                    self.assertEqual(solve["variables"], [variable for exchange in solve["exchanges"]
                                                          for variable in json.loads(exchange["response"])["variables"]])
                    if not solve["exchanges"]:  # a direct return: no reply, no variables, no tile and no budget
                        self.assertEqual((solve["variables"], solve["inner_tile"], solve["outer_tile"]), ([], [], []))
                        self.assertFalse({"Xopts", "xpart_dims", "stream_dim"} & solve.keys())
                self.assertEqual(len(record["solver_log"]), len(exchanges))
                self.assertEqual([entry["request"] for entry in record["solver_log"]], [exchange["request"] for exchange in exchanges])
                self.assertEqual([entry["response"] for entry in record["solver_log"]], [exchange["response"] for exchange in exchanges])
                for entry in record["solver_log"]:
                    check = entry["check"]
                    self.assertTrue(check["passed"], entry)
                    self.assertEqual([row["X"] for row in check["tile"]], [64, 1000, 10000])
                    self.assertTrue(all(abs(row["relative_gap"]) < 1e-6 for row in check["tile"]), check)
                    self.assertTrue(check["budget"] is None or abs(check["budget"]["relative_gap"]) < 1e-4, check)

    def test_the_selected_groups_their_tiles_and_the_decomposition_match_the_observation(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                control, analysis = CONTROLS[name], record["stages"]["analysis"]
                selected = analysis["selected"]
                self.assertEqual([group["name"] for group in selected], control["selected"])
                self.assertEqual(analysis["total_Q"], control["total_Q"])
                tiled, inner, stream = control["tile"]
                self.assertEqual([group["name"] for group in selected if group["inner_tile"]], tiled)
                for group in selected:
                    if group["inner_tile"]:
                        self.assertEqual((group["inner_tile"], group["stream_dim"]), (inner, stream))
                steps = record["stages"]["decomposition"]
                self.assertEqual([step["group"] for step in steps], [group for group, *_ in control["decomposition"]])
                for step, (_, *expected) in zip(steps, control["decomposition"]):
                    if expected[0] == NO_TILE:
                        self.assertEqual((step["ok"], step["skipped"]), (True, NO_TILE))
                    else:
                        self.assertEqual((step["ok"], step["local_domain_dims"], step["p_grid"]), (True, *expected))

    def test_gemm_statement_graph_keeps_the_accumulator_reduction_edge(self):
        # the accumulator reduction edge supplies i*j alongside the operands' i*k and j*k
        gemm = self.load_records()["gemm"]
        edges = {(edge["from"], edge["base_access"], edge["wcr"]) for edge in gemm["stages"]["analysis"]["graph_after_building"]["edges"]}
        self.assertEqual(edges, {("inp0_0", "i*k", False), ("inp1_0", "k*j", False), ("out0_0", "i*j", True)})

    def test_gemms_two_exchanges_are_identical_at_budget_three_s(self):
        gemm = self.load_records()["gemm"]
        self.assertEqual(gemm["solves"][0]["Xopts"], ["3*Ss"])
        self.assertEqual([solve["replies"] for solve in gemm["solves"]], [gemm["solves"][0]["replies"]] * 2)

    def test_mttkrp_inner_tile_at_eight_words_is_two_streaming_j_two_two(self):
        mttkrp = self.load_records()["mttkrp"]
        step, = mttkrp["stages"]["decomposition"]
        tile = step["inner_tile_at_Ss"]
        self.assertEqual(tile[1], "streaming")
        self.assertEqual([float(text) for text in tile[:1] + tile[2:]], [2.0, 2.0, 2.0])

    def test_mttkrp_solves_the_consumer_twice_among_three_distinct_requests(self):
        mttkrp = self.load_records()["mttkrp"]
        requests = [exchange["request"] for solve in mttkrp["solves"] for exchange in solve["exchanges"]]
        self.assertEqual(len(set(requests)), 3)
        self.assertEqual(requests[1], requests[2])
        self.assertIn("i*l", requests[3])  # the fused group's request carries the output projection


@unittest.skipUnless(shutil.which("git"), "Git names the harness commit in the repository's history")
class HistoryTests(unittest.TestCase):
    def test_the_attested_harness_commit_is_in_this_repositorys_history(self):
        repository = HERE.parent.parent
        present = subprocess.run(["git", "-C", str(repository), "merge-base", "--is-ancestor", HARNESS_COMMIT, "HEAD"])
        self.assertEqual(present.returncode, 0, f"{HARNESS_COMMIT} is not an ancestor of HEAD")


if __name__ == "__main__":
    unittest.main()
