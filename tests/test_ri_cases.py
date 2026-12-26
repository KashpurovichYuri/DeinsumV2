"""Check the shared RI inputs and accounting without loading any of the three implementations."""

import doctest
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from benchmarks.ri import cases
from benchmarks.ri.cases import compulsory_words, load_case, require_match

README = Path(__file__).resolve().parent.parent / "benchmarks" / "ri" / "README.md"
FIXTURES = ("unit", "odd", "unequal", "eight", "symmetric", "rounding")


def python_block(heading):
    """Extract the first Python code block that follows a heading of the reader guide."""
    return README.read_text().split(heading, 1)[1].split("```python", 1)[1].split("```", 1)[0]

# The operations as Eqs. 8-10 and 6-7 print them, in the order each path requests them.
TRANSFORM = [{"output": "G", "inputs": ["B", "L"], "einsum": "mnb,bp->mnp", "reduce": "b"}]
COULOMB = [{"output": "V", "inputs": ["D", "G"], "einsum": "rs,rsp->p", "reduce": "rs"},
           {"output": "J", "inputs": ["G", "V"], "einsum": "mnp,p->mn", "reduce": "p"}]
EXCHANGE = [{"output": "H", "inputs": ["C", "G"], "einsum": "is,msp->imp", "reduce": "s"},
            {"output": "K2", "inputs": ["H", "H"], "einsum": "imp,inp->mn", "reduce": "pi"}]
RAW_COULOMB = [{"output": "Vb", "inputs": ["D", "B"], "einsum": "rs,rsb->b", "reduce": "rs"},
               {"output": "W", "inputs": ["X", "Vb"], "einsum": "cb,b->c", "reduce": "b"},
               {"output": "J", "inputs": ["B", "W"], "einsum": "mnc,c->mn", "reduce": "c"}]
RAW_EXCHANGE = [{"output": "U", "inputs": ["C", "B"], "einsum": "is,msb->imb", "reduce": "s"},
                {"output": "H", "inputs": ["U", "L"], "einsum": "imb,bp->imp", "reduce": "b"},
                {"output": "K2", "inputs": ["H", "H"], "einsum": "imp,inp->mn", "reduce": "pi"}]
SCALE_AND_SUBTRACT = [{"output": "K", "inputs": ["K2"], "expression": "0.5 * K2"},
                      {"output": "Y", "inputs": ["J", "K"], "expression": "J - K"}]


def described(axes, *shape):
    """Give a tensor's axes and shape as the reader publishes them."""
    return {"axes": axes, "shape": list(shape)}


G, D, C = described("mnp", 3, 3, 5), described("rs", 3, 3), described("is", 2, 3)
MN = described("mn", 3, 3)  # every AO matrix: J, K, Y, F and h
ITERATION = {"name": "iteration", "inputs": {"G": "G", "D": "D", "C": "C"}, "outputs": {"Y": "Y"},
             "path": COULOMB + EXCHANGE + SCALE_AND_SUBTRACT}
LOCAL = {"p": 1, "S": 8, "M": None, "fast_entry": "empty", "initial": "slow", "final": "slow", "placement": "supplied",
         "replicated": [], "redistribution": "none",
         "between_stages": "retain in slow memory; charge stores and subsequent reads; empty fast memory"}
EXACT = {"atol": 0, "rtol": 0, "reassociation": False}


def contract(fixture, route="iteration", **options):
    """Load a case without its input values, so the rest of its contract can be compared with a literal."""
    case = load_case(fixture, route, **options)
    for tensor in case["inputs"].values():
        del tensor["values"]
    return case


def published(boundary, inputs, outputs, stages, **changed):
    """Build the contract an `odd` case should publish from what its route changes."""
    return {"revision": "dense-ri-v2", "seed": 42, "storage": {"scalar": "FP64", "bytes_per_word": 8, "layout": "dense C"},
            "fixture": "odd", "shape": [3, 5, 2], "kind": "integer", "boundary": boundary, "distribution": LOCAL,
            "R": 1, "retain": [], "invariant": [], "arithmetic": EXACT, "recomputation": False,
            "inputs": inputs, "outputs": outputs, "stages": stages, **changed}


def copy_data(directory):
    """Copy the manifest and fixtures into a scratch directory for a test to change."""
    for name in ("manifest.json", "fixtures.json"):
        shutil.copy(cases.HERE / name, Path(directory) / name)


def reversed_keys(value):
    """Reverse every object's keys and keep every array, as another writer's JSON may order them."""
    if isinstance(value, dict):
        return {key: reversed_keys(value[key]) for key in reversed(value)}
    return [reversed_keys(item) for item in value] if isinstance(value, list) else value


def load_tests(loader, tests, pattern):
    """Add the reader's docstring examples to discovery."""
    tests.addTests(doctest.DocTestSuite(cases))
    return tests


class SharedCasesTests(unittest.TestCase):
    def test_unequal_extents_preserve_both_ao_axes_and_repeated_operand_identities(self):
        case = load_case("unequal")
        self.assertEqual((case["revision"], case["seed"]), ("dense-ri-v2", 42))
        self.assertEqual(case["storage"], {"scalar": "FP64", "bytes_per_word": 8, "layout": "dense C"})
        inputs = case["inputs"]
        self.assertEqual({name: (t["axes"], t["shape"]) for name, t in inputs.items()},
                         {"G": ("mnp", [4, 4, 2]), "D": ("rs", [4, 4]), "C": ("is", [3, 4])})
        path = case["stages"][0]["path"]
        self.assertEqual([(op["output"], op["inputs"]) for op in path], [
            ("V", ["D", "G"]), ("J", ["G", "V"]), ("H", ["C", "G"]),
            ("K2", ["H", "H"]), ("K", ["K2"]), ("Y", ["J", "K"]),
        ])
        self.assertEqual((path[2]["einsum"], path[3]["reduce"]), ("is,msp->imp", "pi"))
        self.assertEqual([op["expression"] for op in path[4:]], ["0.5 * K2", "J - K"])
        self.assertEqual(set(case["outputs"]), {"Y"})

    def test_fixtures_distinguish_half_scaling_orientation_and_rounding(self):
        # A scalar H = -1 gives K2 = 1, hence K = 1/2, not zero or one.
        unit = load_case("unit", "fock")
        self.assertEqual({name: t["values"] for name, t in unit["inputs"].items()},
                         {"G": [-1], "D": [2], "C": [1], "h": [1]})
        self.assertEqual(unit["stages"][0]["path"][-1]["expression"], "h + Y")
        for name, symmetric in (("odd", False), ("symmetric", True)):
            case = load_case(name)
            self.assertEqual(case["shape"], [3, 5, 2])
            G = case["inputs"]["G"]["values"]
            self.assertEqual(all(G[(3*m+n)*5+p] == G[(3*n+m)*5+p]
                                 for m in range(3) for n in range(3) for p in range(5)), symmetric)
            # H[0,0,0] distinguishes the two AO orientations on the nonsymmetric fixture.
            C = case["inputs"]["C"]["values"]
            canonical = sum(C[s] * G[s*5] for s in range(3))
            transposed = sum(C[s] * G[s*15] for s in range(3))
            self.assertEqual((canonical, transposed), (-6, -6 if symmetric else -3))
            self.assertEqual(case["arithmetic"]["atol"], 0)
        fractional = load_case("rounding")
        self.assertIn(0.3, fractional["inputs"]["D"]["values"])
        self.assertEqual((fractional["arithmetic"]["atol"], fractional["arithmetic"]["rtol"]),
                         (1e-12, 1e-12))

    def test_supplied_integrals_and_inverse_metric_match_the_raw_inputs(self):
        for fixture in FIXTURES:
            with self.subTest(fixture=fixture):
                raw = load_case(fixture, "raw")
                n, a, _ = raw["shape"]
                B, L, X = (raw["inputs"][key]["values"] for key in ("B", "L", "X"))
                G = load_case(fixture)["inputs"]["G"]["values"]
                expected_G = [
                    sum(B[(m*n+s)*a+b] * L[b*a+p] for b in range(a))
                    for m in range(n) for s in range(n) for p in range(a)
                ]
                expected_X = [
                    sum(L[c*a+p] * L[b*a+p] for p in range(a))
                    for c in range(a) for b in range(a)
                ]
                policy = raw["arithmetic"]
                for name, values, reference in (("G", G, expected_G), ("X", X, expected_X)):
                    for index, (actual, expected) in enumerate(zip(values, reference, strict=True)):
                        tolerance = policy["atol"] + policy["rtol"] * abs(expected)
                        self.assertAlmostEqual(actual, expected, delta=tolerance, msg=f"{name}[{index}]")

    def test_floor_counts_distinct_inputs_and_only_the_observable_stores(self):
        # 512 integrals, 64 words per AO matrix, 16 coefficients. Repeated G and H reads add no inputs.
        for route, outputs, words in [
            ("transform", ["G"], 512 + 64 + 512),
            ("iteration", ["Y"], 512 + 64 + 16 + 64),
            ("pair", ["J", "K"], 512 + 64 + 16 + 128),
            ("fock", ["F"], 512 + 64 + 16 + 64 + 64),
            ("TJ", ["J"], 512 + 64 + 64), ("TK", ["K2"], 592), ("exchange", ["K"], 592),
            ("TJK", ["J", "K2"], 720),
            ("J", ["J"], 704), ("K", ["K2"], 656), ("JK", ["J", "K2"], 848),
        ]:
            with self.subTest(route=route):
                case = load_case("eight", route)
                self.assertCountEqual(case["outputs"], outputs)
                self.assertEqual(compulsory_words(case), words)
        # The ticket's table at the small shapes: T, iteration, diagnostic pair and Fock. The eight-AO row is above.
        for fixture, floors in [("unit", (3, 4, 5, 5)), ("odd", (115, 69, 78, 78)), ("unequal", (68, 76, 92, 92))]:
            with self.subTest(fixture=fixture):
                self.assertEqual([compulsory_words(load_case(fixture, route))
                                  for route in ("transform", "iteration", "pair", "fock")], list(floors))

    def test_full_and_raw_iterations_share_changing_inputs_and_observables(self):
        full = load_case("unequal", "full", iterations=2)
        raw = load_case("unequal", "raw", iterations=2)
        setup, first, second = full["stages"]
        self.assertEqual((setup["name"], first["name"], second["name"]), ("transform", "iteration", "iteration"))
        self.assertEqual(set(full["inputs"]), {"B", "L", "D", "C", "D2", "C2"})
        self.assertEqual(first["inputs"]["G"], setup["outputs"]["G"])
        self.assertEqual(second["inputs"], {"G": "G", "D": "D2", "C": "C2"})
        self.assertNotEqual(full["inputs"]["D"]["values"], full["inputs"]["D2"]["values"])
        self.assertEqual((raw["R"], set(raw["outputs"])), (2, {"Y", "Y2"}))
        self.assertEqual(raw["outputs"], full["outputs"])
        self.assertEqual(set(raw["inputs"]), set(full["inputs"]) | {"X"})
        for name in full["inputs"]:
            self.assertEqual(raw["inputs"][name], full["inputs"][name])
        self.assertEqual(len(raw["stages"]), 2)
        with self.assertRaisesRegex(ValueError, "one sequential stage"):
            compulsory_words(full)
        # A recorded change to one iteration must not rewrite the other.
        second["path"][0]["inputs"][0] = "D_copy"
        self.assertEqual(first["path"][0]["inputs"], ["D", "G"])

    def test_equal_floor_or_equal_result_name_does_not_make_a_matched_pair(self):
        primary = load_case("eight")
        # A capture can carry a JSON copy of the exact case, independent of the pilot.
        require_match(primary, json.loads(json.dumps(primary)))
        require_match(primary, reversed_keys(primary))
        with self.assertRaisesRegex(ValueError, "revision"):
            require_match(primary, dict(primary, revision="dense-ri-v1"))
        with self.assertRaisesRegex(ValueError, "outputs"):
            require_match(load_case("eight", "pair"), load_case("eight", "fock"))
        with self.assertRaisesRegex(ValueError, "boundary"):
            require_match(primary, load_case("eight", "full"))
        with self.assertRaisesRegex(ValueError, "outputs"):
            require_match(primary, dict(primary, outputs={"J": primary["outputs"]["Y"]}))
        with self.assertRaisesRegex(ValueError, "outputs"):
            compulsory_words(dict(primary, outputs={}))
        copy = load_case("eight")
        copy["inputs"]["G"]["values"][0] += 1
        with self.assertRaisesRegex(ValueError, "inputs"):
            require_match(primary, copy)

    def test_supplied_slices_and_charged_root_placement_are_distinct_contracts(self):
        supplied = load_case("odd", ranks=3)
        charged = load_case("odd", ranks=3, placement="charged")
        self.assertEqual(supplied["distribution"]["G_slices"], [[0, 2], [2, 4], [4, 5]])
        self.assertEqual(supplied["distribution"]["replicated"], ["D", "C"])
        self.assertEqual(charged["distribution"]["replicated"], [])
        self.assertEqual(charged["distribution"]["initial"], "rank 0")
        self.assertEqual(charged["distribution"]["final"], "Y on every rank")
        for case in (supplied, charged):
            require_match(case, json.loads(json.dumps(case)))
        with self.assertRaisesRegex(ValueError, "distribution"):
            require_match(supplied, charged)
        with self.assertRaisesRegex(ValueError, "one sequential stage"):
            compulsory_words(supplied)
        with self.assertRaisesRegex(ValueError, "iteration"):
            load_case("odd", "raw", ranks=3)

    def test_captures_must_match_the_published_contract_even_when_they_agree(self):
        case = load_case("unit")
        incomplete = case.copy()
        del incomplete["boundary"]
        # JSON true is not a rank count, even though Python equates True with 1.
        bad_rank = dict(case, distribution=dict(case["distribution"], p=True))
        for field, invalid in [("boundary", incomplete), ("distribution", bad_rank),
                               ("distribution", dict(case, distribution=[])),
                               ("recomputation", dict(case, recomputation=0))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                require_match(invalid, json.loads(json.dumps(invalid)))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                require_match(case, invalid)

    def test_published_local_contract_is_this_record(self):
        self.assertEqual(contract("odd"), published("iteration", {"G": G, "D": D, "C": C}, {"Y": MN}, [ITERATION]))

    def test_multi_rank_contract_changes_only_the_distribution_and_permits_reassociation(self):
        split = {"S": 8, "M": None, "fast_entry": "empty", "final": "Y on every rank",
                 "required": "G[:,:,start:stop] and complete D,C in each rank's slow memory"}
        for ranks, placement, G_slices, placement_fields in [
            (2, "supplied", [[0, 3], [3, 5]],
             {"initial": "required placement", "replicated": ["D", "C"], "redistribution": "none"}),
            (3, "charged", [[0, 2], [2, 4], [4, 5]],
             {"initial": "rank 0", "replicated": [], "redistribution": "charge scatter of G and replication of D,C"}),
            (4, "supplied", [[0, 2], [2, 3], [3, 4], [4, 5]],
             {"initial": "required placement", "replicated": ["D", "C"], "redistribution": "none"}),
        ]:
            with self.subTest(ranks=ranks, placement=placement):
                self.assertEqual(
                    contract("odd", ranks=ranks, placement=placement),
                    published("iteration", {"G": G, "D": D, "C": C}, {"Y": MN}, [ITERATION],
                              distribution=dict(split, **placement_fields, p=ranks, placement=placement, G_slices=G_slices),
                              arithmetic=dict(EXACT, reassociation=True)))

    def test_raw_route_keeps_its_inputs_for_a_second_iteration(self):
        B, L, X = described("mnb", 3, 3, 5), described("bp", 5, 5), described("cb", 5, 5)
        inputs = {"B": B, "L": L, "X": X, "D": D, "C": C, "D2": D, "C2": C}
        first = {"name": "raw", "inputs": {"B": "B", "L": "L", "X": "X", "D": "D", "C": "C"}, "outputs": {"Y": "Y"},
                 "path": RAW_COULOMB + RAW_EXCHANGE + SCALE_AND_SUBTRACT}
        second = dict(first, inputs={"B": "B", "L": "L", "X": "X", "D": "D2", "C": "C2"}, outputs={"Y": "Y2"})
        self.assertEqual(contract("odd", "raw", iterations=2),
                         published("raw", inputs, {"Y": MN, "Y2": MN}, [first, second], R=2,
                                   retain=["B", "L", "X"], invariant=["B", "L", "X"]))
        self.assertEqual(contract("odd", "raw"),
                         published("raw", {name: inputs[name] for name in "BLXDC"}, {"Y": MN}, [first], invariant=["B", "L", "X"]))

    def test_transform_then_iteration_and_the_fock_build_match_their_records(self):
        B, L = described("mnb", 3, 3, 5), described("bp", 5, 5)
        transform = {"name": "transform", "inputs": {"B": "B", "L": "L"}, "outputs": {"G": "G"}, "path": TRANSFORM}
        self.assertEqual(contract("odd", "transform"),
                         published("transform", {"B": B, "L": L}, {"G": G}, [transform], R=0))
        self.assertEqual(contract("odd", "full"),
                         published("full", {"B": B, "L": L, "D": D, "C": C}, {"Y": MN}, [transform, ITERATION],
                                   retain=["G"], invariant=["B", "L"]))
        second = dict(ITERATION, inputs={"G": "G", "D": "D2", "C": "C2"}, outputs={"Y": "Y2"})
        self.assertEqual(contract("odd", "full", iterations=2),
                         published("full", {"B": B, "L": L, "D": D, "C": C, "D2": D, "C2": C}, {"Y": MN, "Y2": MN},
                                   [transform, ITERATION, second], R=2, retain=["G"], invariant=["B", "L"]))
        fock = dict(ITERATION, name="fock", inputs={"G": "G", "D": "D", "C": "C", "h": "h"}, outputs={"F": "F"},
                    path=ITERATION["path"] + [{"output": "F", "inputs": ["h", "Y"], "expression": "h + Y"}])
        self.assertEqual(contract("odd", "fock"), published("fock", {"G": G, "D": D, "C": C, "h": MN}, {"F": MN}, [fock]))

    def test_diagnostic_pair_publishes_both_AO_matrices_with_their_AO_axes(self):
        # K is square, so only its axes, not its shape, tell an AO-pair layout from its transpose.
        pair = dict(ITERATION, name="pair", path=COULOMB + EXCHANGE + SCALE_AND_SUBTRACT[:1], outputs={"J": "J", "K": "K"})
        self.assertEqual(contract("odd", "pair"), published("pair", {"G": G, "D": D, "C": C}, {"J": MN, "K": MN}, [pair]))

    def test_each_fixture_publishes_its_shape_and_kind(self):
        # The kind selects the tolerance: exact data is compared with none, rounding data with 1e-12.
        self.assertEqual({name: (load_case(name)["shape"], load_case(name)["kind"]) for name in FIXTURES}, {
            "unit": ([1, 1, 1], "integer"), "odd": ([3, 5, 2], "integer"), "unequal": ([4, 2, 3], "integer"),
            "eight": ([8, 8, 2], "integer"), "symmetric": ([3, 5, 2], "symmetric"), "rounding": ([3, 5, 2], "rounding"),
        })

    def test_component_routes_run_the_paper_s_equations_under_their_own_names(self):
        # The diagnostics keep J alone, K alone and the unscaled contraction: each pair of AO indices in
        # J and K2 is square, so a route that published one under the other's name would change no shape.
        B, L, X = described("mnb", 3, 3, 5), described("bp", 5, 5), described("cb", 5, 5)
        for route, inputs, outputs, path in [
            ("TJ", {"G": G, "D": D}, {"J": MN}, COULOMB),
            ("TK", {"G": G, "C": C}, {"K2": MN}, EXCHANGE),
            ("exchange", {"G": G, "C": C}, {"K": MN}, EXCHANGE + SCALE_AND_SUBTRACT[:1]),
            ("TJK", {"G": G, "D": D, "C": C}, {"J": MN, "K2": MN}, COULOMB + EXCHANGE),
            ("J", {"B": B, "D": D, "X": X}, {"J": MN}, RAW_COULOMB),
            ("K", {"B": B, "C": C, "L": L}, {"K2": MN}, RAW_EXCHANGE),
            ("JK", {"B": B, "D": D, "X": X, "C": C, "L": L}, {"J": MN, "K2": MN}, RAW_COULOMB + RAW_EXCHANGE),
        ]:
            with self.subTest(route=route):
                stage = {"name": route, "inputs": {name: name for name in inputs},
                         "outputs": {name: name for name in outputs}, "path": path}
                self.assertEqual(contract("odd", route), published(route, inputs, outputs, [stage]))

    def test_reader_refuses_what_this_revision_does_not_publish(self):
        for refusal, message, request in [
            ("a second iteration of another route", "second iteration", lambda: load_case("odd", "TJ", iterations=2)),
            ("a third iteration", "second iteration", lambda: load_case("odd", "full", iterations=3)),
            ("no iteration", "second iteration", lambda: load_case("odd", "full", iterations=0)),
            ("a boolean iteration count", "second iteration", lambda: load_case("odd", "full", iterations=True)),
            ("a fifth rank", "one to four ranks", lambda: load_case("odd", ranks=5)),
            ("no rank at all", "one to four ranks", lambda: load_case("odd", ranks=0)),
            ("a negative rank count", "one to four ranks", lambda: load_case("odd", ranks=-1)),
            ("a boolean rank count", "one to four ranks", lambda: load_case("odd", ranks=True)),
            ("an unknown fixture", "unknown RI fixture or route", lambda: load_case("none")),
            ("an unknown route", "unknown RI fixture or route", lambda: load_case("odd", "TJK2")),
            ("a charged placement at one rank", "only a multi-rank", lambda: load_case("odd", placement="charged")),
            ("an unknown placement", "only a multi-rank", lambda: load_case("odd", ranks=2, placement="elsewhere")),
        ]:
            with self.subTest(refusal=refusal), self.assertRaisesRegex(ValueError, message):
                request()

    def test_reader_refuses_changed_data_or_values_that_do_not_fill_a_shape(self):
        def older(data):
            """Stamp a file with the revision this reader no longer publishes."""
            data.update(revision="dense-ri-v1")

        def reading():
            """Load the default case from wherever the reader is pointed."""
            return load_case("odd")

        def floor():
            """Count the floor of the default case, wherever the reader is pointed."""
            return compulsory_words(load_case("odd"))

        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch)
            for refusal, changes, request, message in [
                ("an older manifest", [("manifest.json", older)], reading, "RI revision"),
                ("fixtures of another revision", [("fixtures.json", older)], reading, "RI revision"),
                ("a manifest and fixtures of another revision", [("manifest.json", older), ("fixtures.json", older)],
                 reading, "RI revision"),
                ("a transposed raw exchange layout",
                 [("manifest.json", lambda data: data["operations"]["raw_H"].update(einsum="imb,bp->mpi"))],
                 reading, "conflicting RI storage axes for H: mpi and imp"),
                ("values short of a shape",
                 [("fixtures.json", lambda data: data["fixtures"]["odd"]["D"].pop())], reading, "D values do not fill"),
                ("a value beyond a shape",
                 [("fixtures.json", lambda data: data["fixtures"]["odd"]["D"].append(0))], reading, "D values do not fill"),
                ("fast memory not empty at entry",
                 [("manifest.json", lambda data: data["local"].update(fast_entry="dirty"))],
                 floor, "one sequential stage with empty fast memory"),
            ]:
                copy_data(copy)
                for file, edit in changes:
                    changed = json.loads((copy / file).read_text())
                    edit(changed)
                    (copy / file).write_text(json.dumps(changed))
                with self.subTest(refusal=refusal):
                    with mock.patch.object(cases, "HERE", copy), self.assertRaisesRegex(ValueError, message):
                        request()

    def test_an_observable_a_later_stage_reads_stays_one_when_the_last_stage_stores_it(self):
        # A Fock build that consumes the diagnostic pair still delivers J, which its last stage also stores.
        with tempfile.TemporaryDirectory() as scratch:
            copy_data(scratch)
            manifest_path = Path(scratch) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["repeat"]["pair_then_fock"] = {"setup": "pair", "body": "from_pair"}
            manifest["stages"]["from_pair"] = {"inputs": ["J", "K", "h"], "path": ["Y", "F"], "outputs": ["J", "F"]}
            manifest_path.write_text(json.dumps(manifest))
            with mock.patch.object(cases, "HERE", Path(scratch)):
                case = load_case("odd", "pair_then_fock")
        self.assertEqual([stage["outputs"] for stage in case["stages"]], [{"J": "J", "K": "K"}, {"J": "J", "F": "F"}])
        self.assertEqual((sorted(case["outputs"]), case["retain"]), (["F", "J"], ["J", "K"]))
        self.assertEqual(sorted(case["inputs"]), ["C", "D", "G", "h"])

    def test_intro_block_runs_as_printed(self):
        exec(compile(python_block("# Dense RI cases"), str(README), "exec"), {})

    def test_reference_block_runs_as_printed(self):
        exec(compile(python_block("## Reference values"), str(README), "exec"), {})
