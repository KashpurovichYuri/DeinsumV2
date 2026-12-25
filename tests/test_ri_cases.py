"""Check the shared RI inputs and accounting without loading any of the three implementations."""

import json
import unittest

from benchmarks.ri.cases import compulsory_words, load_case, require_match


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
        for fixture in ("unit", "odd", "unequal", "eight", "symmetric", "rounding"):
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

    def test_retention_counts_only_identities_carried_between_stages(self):
        raw = load_case("odd", "raw")
        repeated = load_case("odd", "raw", iterations=2)
        self.assertEqual(raw["invariant"], ["B", "L", "X"])
        self.assertEqual(raw["retain"], [])
        self.assertEqual(repeated["retain"], ["B", "L", "X"])
        # Even with one iteration, the transform precedes it in a separate stage.
        self.assertEqual(load_case("odd", "full")["retain"], ["G"])
        self.assertEqual(load_case("odd", "full", iterations=2)["retain"], ["G"])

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
                               ("recomputation", dict(case, recomputation=0))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                require_match(invalid, json.loads(json.dumps(invalid)))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                require_match(case, invalid)
