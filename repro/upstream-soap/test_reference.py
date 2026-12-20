"""Compare the reference the package derives from a declaration with the replies recorded here, field for field.

The package's ``SoapReference`` is built to map onto upstream's ``IOAnalysisSubgraph`` one for one (the decisions of
[08/02](../../.scratch/tickets/08-analyze-io/02-projections-and-tile.md)). This reads a committed record and the
package's reference for the same declaration and capacity, and evaluates the recorded SymPy expressions at that
instance: each symbolic quantity must lie in the rational enclosure the package certifies. The package is not
installed in this environment; its source is imported by path, and nothing here is needed to install or run it.
"""

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))  # the package's source, read by path as the adapter's tests read it by PYTHONPATH

import sympy  # noqa: E402

from deinsum import analyze_io, fusion, gemm  # noqa: E402

GEMM = json.loads((HERE / "observed" / "gemm-open" / "gemm.json").read_text())
FUSION = json.loads((HERE / "observed" / "fusion-open" / "fusion.json").read_text())


def encloses(enclosure, value):
    """Tell whether a value lies in a rational enclosure the package certifies, to floating point."""
    return float(enclosure[0]) <= float(value) + 1e-12 and float(value) <= float(enclosure[1]) + 1e-12


def terms(expression):
    """List the products of an expression up to the order of its factors and terms, which upstream takes from sets."""
    return sorted("".join(sorted(term)) for term in expression.split(" + "))


def at_instance(text, capacity, extents):
    """Evaluate a recorded expression at one instance: ``Ss`` (``S`` in a reply) is the capacity, ``S0``.. the extents, ``X`` the budget."""
    symbols = {"Ss": capacity, "S": capacity, "X": 3 * capacity, **{f"S{n}": extent for n, extent in enumerate(extents)}}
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


if __name__ == "__main__":
    unittest.main()
