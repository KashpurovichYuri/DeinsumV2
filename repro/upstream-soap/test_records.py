"""Check that the committed records are complete, attested and agree with what was observed.

The controls below spell the spec's findings table and the engine plan's captures as data. A
record replaced by one from another solver, a dirty harness tree or a different upstream commit
fails here, as does one that disagrees with the observation. Upstream prints some sets in hash
order; `run.sh` fixes the seed, but such entries are still compared as sets, never as text, so a
capture started another way is judged by its content.

The public generator's own analysis is recorded under the phase ``generator`` after the capture's.
Where it takes our path it visits the same groups in the same order, so a control lists the
capture's solves once; fusion's other program is listed apart.
"""

import json
import math
from pathlib import Path
import shutil
import subprocess
import unittest

import capture
from test_capture import grids_sampled, grids_written

HERE = Path(__file__).resolve().parent
PIN = (HERE / "PIN").read_text().strip()
HARNESS_COMMIT = "e5ad976c3558e696d18dc45fb9c76ea3c56e5ea9"  # the harness the records attest; restate it when recapturing
NO_TILE = "no tile: this group returned before reaching a solver"
SOLVE_KEYS = ("phase", "name", "Dom_size", "H_size", "V", "branch", "rhoOpts", "Q")
GENERATOR = "generator"
CUBE = (1, 2, 4, 8)  # the process counts the public generator samples
SQUARE_GRIDS = dict(zip(CUBE, ([1, 1, 1], [1, 1, 2], [1, 2, 2], [2, 2, 2])))  # a GEMM's grid, cut along its streaming axis last
CUBOID_GRIDS = dict(zip(CUBE, ([1, 1, 1, 1], [1, 1, 1, 2], [1, 1, 2, 2], [1, 2, 2, 2])))
OUTER_PRODUCT = ("a*j + a*k", "a*j*k", "S1*S2*S3", "solver", "Ss", "S1*S2*S3/Ss")
CHAIN_T = ("a*i + a*j*k + i*j*k", "a*i*j*k", "S0*S1*S2*S3", "solver", "sqrt(Ss)/2", "2*S0*S1*S2*S3/sqrt(Ss)")
CHAIN_FUSED = ("a*i + a*j + a*k + i*j*k", "a*i*j*k", "S0*S1*S2*S3", "solver", "Ss**(2/3)/3", "3*S0*S1*S2*S3/Ss**(2/3)")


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
        "requests": ["i*j + i*k + j*k;i*j*k"] * 2,
        "tile": {"out0_1": (["sqrt(Ss)", "sqrt(Ss)", "streaming"], "k")},
        "decomposition": [("out0_1", ["8", "8", "8"], ["1", "1", "1"])],
        "generator": (("ik,kj->ij",), True),
        "grids": {"out0_1": SQUARE_GRIDS},
        "idle": {},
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
        # the public generator, given the string alone, analyzes the other program
        "generator_solves": [
            (GENERATOR, "contraction_inp2_inp1", "j + k", "j*k", "S1*S2", "solver", "Ss", "S1*S2/Ss"),
            (GENERATOR, "contraction_inp0_out0", "i*j*k + j*k", "i*j*k", "S0*S1*S2", "constant_intensity", "1", "S0*S1*S2"),
            (GENERATOR, "out1_1", "i*j*k + j*k", "i*j*k", "S0*S1*S2", "constant_intensity", "1", "S0*S1*S2"),
            (GENERATOR, "out1_1;out0_1", "i*j*k", "i*j*k", "S0*S1*S2", "constant_intensity", "1", "S0*S1*S2")],
        "generator_requests": ["j + k;j*k"],
        "tile": {},
        "decomposition": [("out1_1", NO_TILE), ("out0_1", NO_TILE)],
        "generator_failure": "ValueError: 'SiG0' is not in list",  # its driver cannot place an input on the group's grid
        "generator_path": ["j,k->jk", "ijk,jk->i"],
        "grids": {},
        "idle": {},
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
        "tile": {"out1_1;out0_1": (["Ss**(1/3)", "streaming", "Ss**(1/3)", "Ss**(2/3)/2"], "j")},
        "decomposition": [("out1_1;out0_1", ["8", "8", "8", "8"], ["1", "1", "1", "1"])],
        "generator": (("kl,jl->klj", "ijk,klj->il"), True),
        "grids": {"out1_1;out0_1": dict(zip(CUBE, ([1, 1, 1, 1], [1, 1, 2, 1], [1, 2, 2, 1], [2, 2, 2, 1])))},
        "idle": {},
    },
    "2mm": {
        "attempts": [({"i": 2, "j": 3, "k": 5, "l": 7}, True)],
        "path": ("ij,jk->ik", "ik,kl->il"),
        "selected": ["out1_1", "out0_1"],  # two GEMMs: the intermediate is an accumulator, which no group crosses
        "total_Q": "2*S0*S2*(S1 + S3)/sqrt(Ss)",  # the sum of the two GEMM bounds
        "solves": [
            ("build_statement_graph", "contraction_inp0_inp1", "i*j + i*k + j*k", "i*j*k", "S0*S1*S2", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2/sqrt(Ss)"),
            ("build_statement_graph", "contraction_out0_inp2", "i*k + i*l + k*l", "i*k*l", "S0*S2*S3", "solver",
             "sqrt(Ss)/2", "2*S0*S2*S3/sqrt(Ss)"),
            ("compare_statement_groups", "out1_1", "i*k + i*l + k*l", "i*k*l", "S0*S2*S3", "solver",
             "sqrt(Ss)/2", "2*S0*S2*S3/sqrt(Ss)"),
            ("compare_statement_groups", "out0_1", "i*j + i*k + j*k", "i*j*k", "S0*S1*S2", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2/sqrt(Ss)")],
        "requests": ["i*j + i*k + j*k;i*j*k", "i*k + i*l + k*l;i*k*l", "i*k + i*l + k*l;i*k*l", "i*j + i*k + j*k;i*j*k"],
        "tile": {"out1_1": (["sqrt(Ss)", "streaming", "sqrt(Ss)"], "k"), "out0_1": (["sqrt(Ss)", "streaming", "sqrt(Ss)"], "j")},
        "decomposition": [("out1_1", ["8", "8", "8"], ["1", "1", "1"]), ("out0_1", ["8", "8", "8"], ["1", "1", "1"])],
        "generator": (("ij,jk->ik", "ik,kl->il"), True),
        "grids": {"out1_1": SQUARE_GRIDS, "out0_1": SQUARE_GRIDS},
        "idle": {},
    },
    "chain": {
        "attempts": [({"i": 5, "j": 3, "k": 2, "a": 7, "l": 11}, True)],
        "path": ("ja,ka->jka", "ijk,jka->ia", "ia,al->il"),
        "selected": ["out2_1", "out1_1;out0_1"],  # the outer product fuses into the tensor contraction, as in MTTKRP
        "total_Q": "3*S0*S1*S2*S3/Ss**(2/3) + 2*S0*S3*S4/sqrt(Ss)",
        "solves": [
            ("build_statement_graph", "contraction_inp2_inp1", *OUTER_PRODUCT),
            ("build_statement_graph", "contraction_out0_inp0", *CHAIN_T),
            ("build_statement_graph", "contraction_inp3_out1", "a*i + a*l + i*l", "a*i*l", "S0*S3*S4", "solver",
             "sqrt(Ss)/2", "2*S0*S3*S4/sqrt(Ss)"),
            ("compare_statement_groups", "out2_1", "a*i + a*l + i*l", "a*i*l", "S0*S3*S4", "solver",
             "sqrt(Ss)/2", "2*S0*S3*S4/sqrt(Ss)"),
            ("compare_statement_groups", "out1_1", *CHAIN_T),
            ("compare_statement_groups", "out1_1;out0_1", *CHAIN_FUSED)],
        "requests": ["a*j + a*k;a*j*k", "a*i + a*j*k + i*j*k;a*i*j*k", "a*i + a*l + i*l;a*i*l", "a*i + a*l + i*l;a*i*l",
                     "a*i + a*j*k + i*j*k;a*i*j*k", "a*i + a*j + a*k + i*j*k;a*i*j*k"],
        "tile": {"out2_1": (["streaming", "sqrt(Ss)", "sqrt(Ss)"], "a"),
                 "out1_1;out0_1": (["Ss**(2/3)/2", "Ss**(1/3)", "streaming", "Ss**(1/3)"], "j")},
        "decomposition": [("out2_1", ["8", "8", "8"], ["1", "1", "1"]), ("out1_1;out0_1", ["8", "8", "8", "8"], ["1", "1", "1", "1"])],
        "generator": (("ka,ja->kaj", "kaj,ijk->ai", "al,ai->il"), True),
        "grids": {"out2_1": SQUARE_GRIDS, "out1_1;out0_1": CUBOID_GRIDS},
        "idle": {},
    },
    "ritk": {
        "attempts": [({"i": 2, "m": 3, "s": 5, "p": 7, "n": 11}, True)],
        "path": ("is,msp->imp", "imp,inp->mn"),
        "selected": ["out1_1", "out0_1"],  # the intermediate is an accumulator, which no group crosses
        "total_Q": "2*S0*S2*S3*(S1 + S4)/sqrt(Ss)",  # the sum of the two statements' bounds
        "solves": [
            ("build_statement_graph", "contraction_inp1_inp0", "i*m*p + i*s + m*p*s", "i*m*p*s", "S0*S1*S2*S3", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2*S3/sqrt(Ss)"),
            ("build_statement_graph", "contraction_out0_inp2", "i*m*p + i*n*p + m*n", "i*m*n*p", "S0*S2*S3*S4", "solver",
             "sqrt(Ss)/2", "2*S0*S2*S3*S4/sqrt(Ss)"),
            ("compare_statement_groups", "out1_1", "i*m*p + i*n*p + m*n", "i*m*n*p", "S0*S2*S3*S4", "solver",
             "sqrt(Ss)/2", "2*S0*S2*S3*S4/sqrt(Ss)"),
            ("compare_statement_groups", "out0_1", "i*m*p + i*s + m*p*s", "i*m*p*s", "S0*S1*S2*S3", "solver",
             "sqrt(Ss)/2", "2*S0*S1*S2*S3/sqrt(Ss)")],
        "requests": ["i*m*p + i*s + m*p*s;i*m*p*s", "i*m*p + i*n*p + m*n;i*m*n*p", "i*m*p + i*n*p + m*n;i*m*n*p",
                     "i*m*p + i*s + m*p*s;i*m*p*s"],
        "tile": {"out1_1": (["streaming", "sqrt(Ss)", "sqrt(Ss)", "Ss**(1/4)"], "i"),
                 "out0_1": (["sqrt(Ss)", "Ss**(1/4)", "Ss**(1/4)", "streaming"], "s")},
        "decomposition": [("out1_1", ["8", "8", "8", "8"], ["1", "1", "1", "1"]), ("out0_1", ["8", "8", "8", "8"], ["1", "1", "1", "1"])],
        "generator": (("msp,is->mpi", "mpi,inp->mn"), True),
        # each statement's grid is computed on its own, and each leaves two of eight ranks idle
        "grids": {"out1_1": dict(zip(CUBE, ([1, 1, 1, 1], [1, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 3]))),
                  "out0_1": dict(zip(CUBE, ([1, 1, 1, 1], [1, 1, 2, 1], [1, 2, 2, 1], [1, 2, 3, 1])))},
        "idle": {"out1_1": [8], "out0_1": [8]},
    },
}


def rows(solves):
    """Spell recorded solves as the controls list them."""
    return [tuple(solve[key] for key in SOLVE_KEYS) for solve in solves]


class RecordTests(unittest.TestCase):
    def load_records(self):
        """Load the six committed records."""
        return {name: json.loads((HERE / "observed" / f"{name}-open" / f"{name}.json").read_text()) for name in CONTROLS}

    def test_each_record_attests_a_clean_harness_at_the_pin_and_is_complete_but_for_fusions_generator(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                # the public generator fails on the program it builds from fusion's string alone: that stage is
                # the record's one failure, and the test below holds it to that
                self.assertEqual((record["example"], record["solver"], record["ok"], record["pin"]), (name, "open", name != "fusion", PIN))
                harness, upstream = record["provenance"]["harness"], record["provenance"]["upstream"]
                self.assertEqual((harness["commit"], harness["clean"], harness["error"]),
                                 (HARNESS_COMMIT, True, None))
                self.assertEqual((harness["modified_or_staged"], harness["stray"]), ([], []))
                # the capture's own staging directory, inside the repository, is listed but tolerated:
                # its open log is the one untracked file while the record is being written
                self.assertEqual(len(harness["untracked"]), 1)
                for path in harness["untracked"]:
                    self.assertRegex(path, rf"repro/upstream-soap/observed/{name}-open/\.capture-[^/]+/{name}\.log")
                self.assertEqual((upstream["path"], upstream["commit"], upstream["matches_pin"], upstream["clean"], upstream["error"]),
                                 ("repro/upstream-soap/build/dace", PIN, True, True, None))
                self.assertEqual((upstream["modified_or_staged"], upstream["untracked"], upstream["stray"]), ([], [], []))
                self.assertEqual(record["dace_source"], "repro/upstream-soap/build/dace/dace")

    def test_each_record_names_its_invocation_and_one_pinned_environment(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                self.assertEqual(record["invocation"], {
                    "argv": ["repro/upstream-soap/capture.py", "--example", name, "--solver", "open", "--out", f"observed/{name}-open"],
                    "cwd": "repro/upstream-soap", "python": record["invocation"]["python"], "PYTHONHASHSEED": "0",
                    "out": f"repro/upstream-soap/observed/{name}-open"})
                self.assertTrue(record["invocation"]["python"].endswith("/envs/deinsum-upstream-soap/bin/python"))
                found = record["environment"]
                self.assertEqual((found["host"], found["python"], found["sympy"], found["numpy"], found["networkx"], found["dace"]),
                                 ("Kashpur", "3.10.22", "1.9", "1.23.5", "2.8.8", "0.14.1"))
                self.assertEqual({key: found[key] for key in ("opt_einsum", "scipy", "dill", "astunparse", "ply", "aenum", "six", "yaml")},
                                 {"opt_einsum": "3.4.0", "scipy": "1.14.1", "dill": "0.4.1", "astunparse": "1.6.3", "ply": "3.11",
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
                control, solves = CONTROLS[name], record["solves"]
                self.assertEqual(rows(solve for solve in solves if solve["phase"] != GENERATOR), control["solves"])
                # on our path the generator's analysis repeats the capture's, group for group; fusion's is another program's
                self.assertEqual(rows(solve for solve in solves if solve["phase"] == GENERATOR),
                                 control.get("generator_solves") or [(GENERATOR, *row[1:]) for row in control["solves"]])
                self.assertEqual([exchange["request"] for solve in solves for exchange in solve["exchanges"]],
                                 control["requests"] + control.get("generator_requests", control["requests"]))
                self.assertTrue(all(solve["error"] is None for solve in solves))

    def test_every_exchange_came_from_the_open_solver_passed_its_numerical_check_and_set_the_variables(self):
        for name, record in self.load_records().items():
            with self.subTest(example=name):
                solves = record["solves"]
                exchanges = [exchange for solve in solves for exchange in solve["exchanges"]]
                self.assertEqual({exchange["responder"] for exchange in exchanges}, {"open-solver"} if exchanges else set())
                self.assertTrue(all("error" not in exchange for exchange in exchanges))
                for solve in solves:
                    self.assertEqual(solve["replies"], [exchange["response"] for exchange in solve["exchanges"]])
                    self.assertEqual(solve["variables"], [variable for exchange in solve["exchanges"]
                                                          for variable in json.loads(exchange["response"])["variables"]])
                    if not solve["exchanges"]:  # a direct return: no reply, no variables, no tile and no budget
                        self.assertEqual((solve["variables"], solve["inner_tile"], solve["outer_tile"]), ([], [], []))
                        self.assertFalse({"Xopts", "xpart_dims", "stream_dim"} & solve.keys())
                # one log in call order: the capture's analysis, then the generator's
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
                self.assertEqual([group["name"] for group in selected if group["inner_tile"]], list(control["tile"]))
                for group in selected:
                    if group["inner_tile"]:
                        self.assertEqual((group["inner_tile"], group["stream_dim"]), control["tile"][group["name"]])
                steps = record["stages"]["decomposition"]
                self.assertEqual([step["group"] for step in steps], [group for group, *_ in control["decomposition"]])
                for step, (_, *expected) in zip(steps, control["decomposition"]):
                    self.assertTrue(step["ok"])
                    if expected[0] == NO_TILE:
                        self.assertEqual(step["skipped"], NO_TILE)
                    else:
                        self.assertEqual((step["local_domain_dims"], step["p_grid"], step["printed"][-1]),
                                         (*expected, "Using all 1 processors."))

    def test_the_generator_takes_our_path_and_the_grids_sampled_as_it_samples_them_match_the_observation(self):
        for name, record in self.load_records().items():
            if name == "fusion":  # the generator fails there; the next test holds its record to that
                continue
            with self.subTest(example=name):
                control, generated = CONTROLS[name], record["stages"]["generator"]
                self.assertEqual((generated["ok"], tuple(generated["path"]), generated["path_matches_requested"]), (True, *control["generator"]))
                self.assertEqual(generated["sdfg"], [{"extents": 10, "path": list(control["generator"][0])}])
                self.assertIn("dace.comm.Cart_create", generated["program"])
                # its own program names the grids it computed, numbered from the last group; the sampling agrees
                self.assertEqual(grids_written(generated["program"]), dict(enumerate(grids_sampled(record))))
                steps = {step["group"]: step for step in record["stages"]["generator_grids"]}
                self.assertEqual(list(steps), control["selected"])
                for group, step in steps.items():
                    self.assertEqual((step["ok"], step["ranks"], step["size"]), (True, [1, 2, 4, 8], 1024))
                    if group not in control["grids"]:
                        self.assertEqual(step["skipped"], NO_TILE)
                        continue
                    grids = {grid["p"]: grid for grid in step["grids"]}
                    self.assertEqual({ranks: [int(size) for size in grid["p_grid"]] for ranks, grid in grids.items()}, control["grids"][group])
                    # upstream says which ranks it uses: all of them, or a warning that it uses fewer, once per count
                    self.assertEqual([ranks for ranks, grid in grids.items() if "Warning!!!" in grid["printed"]], control["idle"].get(group, []))
                    for ranks, grid in grids.items():
                        used = control["grids"][group][ranks]
                        count = math.prod(used)
                        self.assertEqual(grid["printed"][-1], f"Using all {ranks} processors." if count == ranks
                                         else f"Using {count} out of {ranks} processors")
                        self.assertEqual([int(size) for size in grid["local_domain_dims"]], [-(-1024 // size) for size in used])

    def test_the_public_generator_fails_on_fusions_other_program_and_only_there(self):
        fusion = self.load_records()["fusion"]
        generated = fusion["stages"]["generator"]
        self.assertEqual((generated["ok"], generated["error"]), (False, CONTROLS["fusion"]["generator_failure"]))
        self.assertIn('deinsum.py", line 336, in deinsum', generated["traceback"])
        self.assertNotIn("program", generated)
        # given the string alone it built the other program, the outer product first, and analyzed it first
        self.assertEqual(generated["sdfg"], [{"extents": 10, "path": CONTROLS["fusion"]["generator_path"]}])
        self.assertEqual([entry["request"] for entry in fusion["solver_log"]], CONTROLS["fusion"]["generator_requests"])
        failed = [stage for stage, value in fusion["stages"].items()
                  if (value.get("ok") is False if isinstance(value, dict) else any(step.get("ok") is False for step in value))]
        self.assertEqual(failed, ["generator"])
        summary = (HERE / "observed" / "fusion-open" / "summary.md").read_text()
        self.assertEqual([line for line in summary.splitlines() if line.startswith("- **failed:**")],
                         [f"- **failed:** generator: {CONTROLS['fusion']['generator_failure']}"])

    def test_gemm_statement_graph_keeps_the_accumulator_reduction_edge(self):
        # the accumulator reduction edge supplies i*j alongside the operands' i*k and j*k
        gemm = self.load_records()["gemm"]
        edges = {(edge["from"], edge["base_access"], edge["wcr"]) for edge in gemm["stages"]["analysis"]["graph_after_building"]["edges"]}
        self.assertEqual(edges, {("inp0_0", "i*k", False), ("inp1_0", "k*j", False), ("out0_0", "i*j", True)})

    def test_gemms_exchanges_are_identical_at_budget_three_s(self):
        gemm = self.load_records()["gemm"]
        self.assertEqual(gemm["solves"][0]["Xopts"], ["3*Ss"])
        self.assertEqual([solve["replies"] for solve in gemm["solves"]], [gemm["solves"][0]["replies"]] * 4)

    def test_mttkrp_inner_tile_at_eight_words_is_two_streaming_j_two_two(self):
        mttkrp = self.load_records()["mttkrp"]
        step, = mttkrp["stages"]["decomposition"]
        tile = step["inner_tile_at_Ss"]
        self.assertEqual(tile[1], "streaming")
        self.assertEqual([float(text) for text in tile[:1] + tile[2:]], [2.0, 2.0, 2.0])


@unittest.skipUnless(shutil.which("git"), "Git names the harness commit in the repository's history")
class HistoryTests(unittest.TestCase):
    def test_the_attested_harness_commit_is_in_this_repositorys_history(self):
        repository = HERE.parent.parent
        present = subprocess.run(["git", "-C", str(repository), "merge-base", "--is-ancestor", HARNESS_COMMIT, "HEAD"])
        self.assertEqual(present.returncode, 0, f"{HARNESS_COMMIT} is not an ancestor of HEAD")


if __name__ == "__main__":
    unittest.main()
