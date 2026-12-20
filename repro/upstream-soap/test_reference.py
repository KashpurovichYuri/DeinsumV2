"""Compare the reference the package derives from a declaration with the replies recorded here, field for field.

The package's ``SoapReference`` is built to map onto upstream's ``IOAnalysisSubgraph`` one for one (the decisions of
[08/02](../../.scratch/tickets/08-analyze-io/02-projections-and-tile.md)). This reads a committed record and the
package's reference for the same declaration and capacity, and evaluates the recorded SymPy expressions at that
instance: each symbolic quantity must lie in the rational enclosure the package certifies. The package is not
installed in this environment; its source is imported by path, and nothing here is needed to install or run it.
"""

from fractions import Fraction
import json
from math import prod
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))  # the package's source, read by path as the adapter's tests read it by PYTHONPATH

import sympy  # noqa: E402

from deinsum import Access, Program, Statement, analyze_io, fusion, gemm, mttkrp, optimal_cover, rational_power, tile_constants  # noqa: E402

GEMM = json.loads((HERE / "observed" / "gemm-open" / "gemm.json").read_text())
FUSION = json.loads((HERE / "observed" / "fusion-open" / "fusion.json").read_text())
MTTKRP = json.loads((HERE / "observed" / "mttkrp-open" / "mttkrp.json").read_text())


def encloses(enclosure, value):
    """Tell whether a value lies in a rational enclosure the package certifies, to floating point."""
    return float(enclosure[0]) <= float(value) + 1e-12 and float(value) <= float(enclosure[1]) + 1e-12


def terms(expression):
    """List the products of an expression up to the order of its factors and terms, which upstream takes from sets."""
    return sorted("".join(sorted(term)) for term in expression.split(" + "))


def at_instance(text, capacity, extents, budget=3):
    """Evaluate a recorded expression at one instance: ``Ss`` (``S`` in a reply) is the capacity, ``S0``.. the extents and ``X`` the budget in multiples of the capacity."""
    symbols = {"Ss": capacity, "S": capacity, "X": budget * capacity, **{f"S{n}": extent for n, extent in enumerate(extents)}}
    # The reply's ``S`` is a symbol of its own, not SymPy's singleton registry of the same name.
    return sympy.sympify(text, locals={"sqrt": sympy.sqrt, "S": sympy.Symbol("S"), "Ss": sympy.Symbol("Ss")}).subs(symbols)


class ReferenceTests(unittest.TestCase):
    def test_gemms_derived_reference_maps_onto_the_recorded_reply_field_for_field(self):
        solve = GEMM["solves"][0]
        (exchange,) = solve["exchanges"]
        reply = json.loads(exchange["response"])
        (group,) = GEMM["stages"]["analysis"]["selected"]
        capacity = 8
        (reference,) = analyze_io(gemm(*([capacity] * 3)), capacity=capacity).soap_reference

        # The request and the record's fields that name the group.
        self.assertEqual((reference.group, reference.statements), ("C", ("C",)))  # upstream's out0_1 is our C.
        self.assertEqual((terms(reference.required_data), reference.work), (terms(solve["Dom_size"]), solve["H_size"]))
        self.assertEqual((reference.variables, reference.branch), (tuple(solve["variables"]), solve["branch"]))
        # The request upstream sent: the package spells its terms in the declared access order, A[i,k], B[k,j], C[i,j].
        requested_data, requested_work = exchange["request"].split(";")
        self.assertEqual((terms(requested_data), requested_work), (terms(reference.required_data), reference.work))

        # The reply's symbolic quantities, evaluated at S=8, each inside the enclosure the package certifies.
        # The reply spells the capacity S; the record's solve spells it Ss. Both give sqrt(S)/2 and 3*S.
        self.assertEqual((solve["rhoOpts"], solve["Xopts"]), ("sqrt(Ss)/2", ["3*Ss"]))
        self.assertEqual((reply["rhoOpts"], reply["Xopts"]), (["sqrt(S)/2"], ["3*S"]))
        self.assertTrue(encloses(reference.intensity, at_instance(solve["rhoOpts"], capacity, [8] * 3)))
        self.assertTrue(encloses(reference.intensity, at_instance(reply["rhoOpts"][0], capacity, [8] * 3)))
        self.assertEqual(reference.budget, at_instance(solve["Xopts"][0], capacity, [8] * 3))
        self.assertEqual(reference.lengths, (sympy.Rational(1, 2),) * 3)  # varsOpt (X/3)**(1/2) on each axis: the dual exponents.
        for axis, name in enumerate(reference.variables):
            if name != solve["stream_dim"]:  # upstream streams k; the cover's length for it is the tile that attains the cap.
                self.assertTrue(encloses(reference.inner_tile[axis], at_instance(reply["varsOpt"][axis], capacity, [8] * 3)))
                self.assertEqual(group["inner_tile"][axis], "sqrt(Ss)")  # The selected group's tile at S=8 is sqrt(8) on i and j.
        self.assertTrue(encloses(reference.leading_term, at_instance(group["Q"], capacity, [8] * 3)))  # 2*S0*S1*S2/sqrt(Ss).
        # The finite certificate at the recorded budget: 368 at X=24, the count notes 1 and 3 publish.
        self.assertEqual((reference.count.value, reference.count.budget), (368, 24))
        self.assertEqual((reference.responder, reference.count.cover.proposer), ("vertex enumeration", "vertex enumeration"))

    def test_fusions_direct_returns_are_derived_from_its_statements(self):
        # Upstream returns each of fusion's statements at a constant intensity without a solver exchange, in its statement
        # solves and its selected groups; the package derives the same return from each statement's least cover, whose
        # exponent is one. Work, branch, intensity and leading term are compared as recorded. Upstream's Dom of the first
        # statement omits its k access, which the package's required_data keeps, so that access is added back there.
        capacity = 8
        references = dict(zip(("h", "y"), analyze_io(fusion(*([capacity] * 3)), capacity=capacity).soap_reference, strict=True))
        names = {"contraction_inp0_inp1": "h", "out0_1": "h", "contraction_out0_inp2": "y", "out1_1": "y"}
        for solve in FUSION["solves"]:
            if ";" in solve["name"]:
                continue  # The two-statement group is the declaration of ticket 08/03, not one statement's reference.
            reference = references[names[solve["name"]]]
            with self.subTest(solve=solve["name"]):
                self.assertEqual((reference.branch, reference.work), (solve["branch"], solve["H_size"]))
                self.assertEqual((solve["rhoOpts"], solve["exchanges"], reference.budget, reference.responder), ("1", [], None, None))
                self.assertTrue(encloses(reference.intensity, solve["rhoOpts"]))
                self.assertEqual(terms(reference.required_data), terms(solve["Dom_size"] + (" + k" if names[solve["name"]] == "h" else "")))
        selected = FUSION["stages"]["analysis"]["selected"]
        self.assertEqual(sorted(names[group["name"]] for group in selected), ["h", "y"])
        for group in selected:
            self.assertTrue(encloses(references[names[group["name"]]].leading_term, at_instance(group["Q"], capacity, [8] * 3)))
            self.assertEqual(group["rhoOpts"], "1")

    def test_mttkrps_references_map_onto_the_recorded_replies(self):
        # Upstream's path is our declaration: x[j,k,l] = v[j,l] w[k,l], then u[i,l] reduced over (j, k) by t[i,j,k] x[j,k,l].
        # The consumer's reference maps onto its reply field for field, and the fused group's cover gives its reply's
        # intensity, budget, tile and term. The product's reply answers a different question: upstream's data leaves out
        # the written x, so its term is below the traffic of writing x once, and the package derives the constant intensity.
        capacity = 8
        program = mttkrp(*([capacity] * 4))
        product, consumer = analyze_io(program, capacity=capacity).soap_reference
        solves = {solve["name"]: solve for solve in MTTKRP["solves"]}

        for name in ("contraction_inp0_out0", "out1_1"):  # The consumer alone, asked once per phase.
            solve = solves[name]
            reply = json.loads(solve["exchanges"][0]["response"])
            with self.subTest(solve=name):
                self.assertEqual((solve["exchanges"][0]["request"], solve["branch"]), ("i*j*k + i*l + j*k*l;i*j*k*l", "solver"))
                self.assertEqual((consumer.group, consumer.statements, consumer.inputs, consumer.variables), ("u", ("u",), ("t",), tuple(solve["variables"])))
                self.assertEqual((terms(consumer.required_data), consumer.work), (terms(solve["Dom_size"]), solve["H_size"]))
                self.assertEqual((consumer.branch, consumer.responder), ("solver", "vertex enumeration"))
                self.assertEqual(consumer.lengths, (sympy.Rational(1, 2), sympy.Rational(1, 4), sympy.Rational(1, 4), sympy.Rational(1, 2)))
                self.assertTrue(encloses(consumer.intensity, at_instance(solve["rhoOpts"], capacity, [8] * 4)))
                self.assertTrue(encloses(consumer.intensity, at_instance(reply["rhoOpts"][0], capacity, [8] * 4)))
                self.assertEqual(consumer.budget, at_instance(solve["Xopts"][0], capacity, [8] * 4))
                for axis, variable in enumerate(consumer.variables):
                    self.assertTrue(encloses(consumer.inner_tile[axis], at_instance(reply["varsOpt"][axis], capacity, [8] * 4)))
                    if variable != solve["stream_dim"]:
                        self.assertTrue(encloses(consumer.inner_tile[axis], at_instance(solve["inner_tile"][axis], capacity, [8] * 4)))
                # Upstream streams j alone; the reduction is over (j, k) in that order here, and the cover's length for k attains the cap.
                self.assertEqual(solve["stream_dim"], "j")
                self.assertTrue(encloses(consumer.leading_term, at_instance(solve["Q"], capacity, [8] * 4)))
                self.assertEqual((consumer.count.value, consumer.count.budget), (2464, 24))  # The certificate at the recorded budget 3S.

        # The fused group: every access that is not the intermediate, in declared order.
        fused = solves["out1_1;out0_1"]
        reply = json.loads(fused["exchanges"][0]["response"])
        axes = tuple(program.axes["u"])
        accesses = tuple(access for name in ("x", "u") for access in program.statements[name].accesses if access.name != "x")
        incidence = tuple(tuple(int(axis in access.axes) for axis in axes) for access in accesses)
        cover = optimal_cover(incidence)
        cap = cover.cap(accesses)
        self.assertEqual((fused["exchanges"][0]["request"], fused["branch"]), ("i*j*k + i*l + j*l + k*l;i*j*k*l", "solver"))
        self.assertEqual((terms(fused["Dom_size"]), fused["H_size"]), (terms(" + ".join("*".join(access.axes) for access in accesses)), "*".join(axes)))
        self.assertEqual((cover.exponent, cover.lengths, cover.proposer), (Fraction(5, 3), (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3), Fraction(2, 3)), "vertex enumeration"))
        self.assertEqual(cover.weights[2], Fraction(2, 3))  # The direct operand t carries the weight of its two factors' product.
        low, high = cap.intensity(capacity)
        term = (Fraction(program.work_of("u")) / high, Fraction(program.work_of("u")) / low)
        self.assertTrue(encloses((low, high), at_instance(reply["rhoOpts"][0], capacity, [8] * 4)))
        budget = cap.continuous_budget(capacity)
        self.assertEqual(budget, at_instance(reply["Xopts"][0], capacity, [8] * 4))
        self.assertTrue(encloses(term, at_instance(fused["Q"], capacity, [8] * 4)))
        for axis in range(len(axes)):  # gamma_a * X**e_a, enclosed as the report's reference encloses it.
            factors = [rational_power(Fraction(prime), exponent) for prime, exponent in tile_constants(cover)[axis].items()]
            factors.append(rational_power(budget, cover.lengths[axis]))
            self.assertTrue(encloses((prod((lo for lo, _ in factors), start=Fraction(1)), prod((hi for _, hi in factors), start=Fraction(1))),
                                     at_instance(reply["varsOpt"][axis], capacity, [8] * 4, budget=budget / capacity)))
        self.assertEqual(MTTKRP["stages"]["analysis"]["selected"][0]["name"], "out1_1;out0_1")
        self.assertTrue(encloses(term, at_instance(MTTKRP["stages"]["analysis"]["selected"][0]["Q"], capacity, [8] * 4)))

        # The product alone: upstream's request leaves out the written x, so its term is below the compulsory floor here.
        solve = solves["contraction_inp2_inp1"]
        reply = json.loads(solve["exchanges"][0]["response"])
        self.assertEqual(solve["exchanges"][0]["request"], "j*l + k*l;j*k*l")
        self.assertEqual((terms(product.required_data), product.work), (terms(solve["Dom_size"] + " + j*k*l"), solve["H_size"]))
        self.assertEqual((product.branch, product.budget, product.intensity, product.leading_term),
                         ("constant_intensity", None, (Fraction(1), Fraction(1)), (Fraction(512), Fraction(512))))
        self.assertEqual((reply["rhoOpts"], reply["Xopts"], reply["varsOpt"]), (["S"], ["2*S"], ["X/2", "X/2", "1"]))
        alone = Program(dict(j=8, k=8, l=8), [Statement(Access("v", "jl"), Access("w", "kl"), Access("x", "jkl"), "")], ("x",))
        self.assertEqual(float(at_instance(solve["Q"], capacity, [8] * 4)), 64.0)
        self.assertLess(float(at_instance(solve["Q"], capacity, [8] * 4)), alone.compulsory)  # 512 words of x are stored once at least.


if __name__ == "__main__":
    unittest.main()
