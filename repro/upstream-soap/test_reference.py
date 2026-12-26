"""Compare the reference the package derives from a declaration with the replies recorded here, field for field.

The package's ``SoapReference`` is built to map onto upstream's ``IOAnalysisSubgraph`` one for one (the decisions of
[08/02](../../.scratch/tickets/08-analyze-io/02-projections-and-tile.md)). This reads a committed record and the
package's reference for the same declaration and capacity, and evaluates the recorded SymPy expressions at that
instance: each symbolic quantity must lie in the rational enclosure the package certifies. The package is not
installed in this environment; its source is imported by path, and nothing here is needed to install or run it.
"""

from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))  # the package's source, read by path as the adapter's tests read it by PYTHONPATH

import sympy  # noqa: E402

from deinsum import Access, Program, Statement, analyze_io, fusion, gemm, mttkrp  # noqa: E402

GEMM = json.loads((HERE / "observed" / "gemm-open" / "gemm.json").read_text())
FUSION = json.loads((HERE / "observed" / "fusion-open" / "fusion.json").read_text())
MTTKRP = json.loads((HERE / "observed" / "mttkrp-open" / "mttkrp.json").read_text())


def encloses(enclosure, value):
    """Tell whether a value lies in a rational enclosure the package certifies, to floating point."""
    return float(enclosure[0]) <= float(value) + 1e-12 and float(value) <= float(enclosure[1]) + 1e-12


def terms(expression):
    """List the products of an expression up to the order of its factors and terms, which upstream takes from sets."""
    return sorted("".join(sorted(term)) for term in expression.split(" + "))


def own(solves):
    """Return the capture's own solves: the public generator's analysis of its own SDFG is no declaration of ours."""
    return [solve for solve in solves if solve["phase"] != "generator"]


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
        # exponent is one. Work, branch, intensity, leading term and simplified data are compared as recorded.
        capacity = 8
        references = dict(zip(("h", "y"), analyze_io(fusion(*([capacity] * 3)), capacity=capacity).soap_reference[:2], strict=True))
        names = {"contraction_inp0_inp1": "h", "out0_1": "h", "contraction_out0_inp2": "y", "out1_1": "y"}
        for solve in own(FUSION["solves"]):
            if ";" in solve["name"]:
                continue  # The two-statement group is the declaration of ticket 08/03, not one statement's reference.
            reference = references[names[solve["name"]]]
            with self.subTest(solve=solve["name"]):
                self.assertEqual((reference.branch, reference.work), (solve["branch"], solve["H_size"]))
                self.assertEqual((solve["rhoOpts"], solve["exchanges"], reference.budget, reference.responder), ("1", [], None, None))
                self.assertTrue(encloses(reference.intensity, solve["rhoOpts"]))
                self.assertEqual(terms(reference.recorded_data), terms(solve["Dom_size"]))
        selected = FUSION["stages"]["analysis"]["selected"]
        self.assertEqual(sorted(names[group["name"]] for group in selected), ["h", "y"])
        for group in selected:
            self.assertTrue(encloses(references[names[group["name"]]].leading_term, at_instance(group["Q"], capacity, [8] * 3)))
            self.assertEqual(group["rhoOpts"], "1")

    def test_the_simplification_reproduces_each_records_dominator_size(self):
        # The pinned code counts what a statement reads at its size and what it writes at its output size when the statement
        # reduces, a written array that never reduces being no input of its statement (calculate_dominator_size), and then
        # drops the terms of more than one lower degree, the top degree capped at three (simplify_dom_size): fusion's first
        # statement loses its k access and the group of both its one-axis terms, where a statement of top degree two keeps
        # them. The package counts every projection in required_data and derives what the record keeps in recorded_data, so
        # each recorded Dom_size follows from the declaration.
        capacity = 8
        programs = {"gemm": gemm(*([capacity] * 3)), "fusion": fusion(*([capacity] * 3)), "mttkrp": mttkrp(*([capacity] * 4))}
        records = {"gemm": GEMM, "fusion": FUSION, "mttkrp": MTTKRP}
        names = {"gemm": {"contraction_inp0_inp1": "C", "out0_1": "C"},
                 "fusion": {"contraction_inp0_inp1": "h", "out0_1": "h", "contraction_out0_inp2": "y", "out1_1": "y", "out1_1;out0_1": "h;y"},
                 "mttkrp": {"contraction_inp2_inp1": "x", "contraction_inp0_out0": "u", "out1_1": "u", "out1_1;out0_1": "x;u"}}
        for example, mapping in names.items():
            references = {reference.group: reference for reference in analyze_io(programs[example], capacity=capacity).soap_reference}
            for solve in own(records[example]["solves"]):
                with self.subTest(example=example, solve=solve["name"]):
                    self.assertEqual(terms(references[mapping[solve["name"]]].recorded_data), terms(solve["Dom_size"]))

    @unittest.skipUnless((HERE / "build" / "dace" / "dace" / "__init__.py").exists(), "the pinned DaCe checkout drives its own dominator size")
    def test_the_recorded_data_follows_the_pinned_dominator_size_where_no_record_covers_the_declaration(self):
        # No record covers a statement that writes its output without reducing, a merged statement that keeps a reducing
        # intermediate, or axis names SymPy does not order alphabetically. There the pinned procedure is driven on a hand-built
        # statement, its input edges carrying an accumulate edge for each written array the statement reduces and the axes a
        # read is carried under, and the package's recorded_data is derived from the equivalent declaration.
        sys.path.insert(0, str(HERE / "build" / "dace"))
        from dace.transformation.estimator.soap.soap import AccessParams, OutputArrayParams, SoapStatement

        def dominator(reads, writes, updated=()):
            """Return the pinned Dom_size: reads as {array: {access: carried axes}}, writes as {array: (access, reduces)} and the arrays updated elsewhere in the SDFG."""
            statement = SoapStatement()
            statement.phis = {array: {access: AccessParams(ssa_dim=[[axis, axis, 1] for axis in axes], offsets={(0,) * len(access.replace("*", ""))})
                                      for access, axes in accesses.items()} for array, accesses in reads.items()}
            statement.output_accesses = {array: OutputArrayParams(access, bool(reduces), (0,) * len(access.replace("*", "")))
                                         for array, (access, reduces) in writes.items()}
            statement.output_arrays = {**{array: (parameters.baseAccess, parameters.offsets) for array, parameters in statement.output_accesses.items()},
                                       **{array: ("", ()) for array in updated}}
            statement.calculate_dominator_size()
            return str(statement.Dom_size)

        def read(access, carried=()):
            """Return one array's accesses as the pass records them: each access with the axes it is carried under there."""
            return {access: list(carried)}

        cases = [
            ("y[k] = v[k] w[k]", Program({"k": 4}, [Statement(Access("v", "k"), Access("w", "k"), Access("y", "k"), "")], ("y",)),
             dict(v=read("k"), w=read("k")), dict(y=("k", False)), ()),
            ("x[i,j] = a[i,j] a[i,j]", Program({"i": 2, "j": 3}, [Statement(Access("a", "ij"), Access("a", "ij"), Access("x", "ij"), "")], ("x",)),
             dict(a=read("i*j")), dict(x=("i*j", False)), ()),
            ("h[i] = sum_k A[i,k] v[k], read by nobody", Program({"i": 2, "k": 3}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k")], ("h",)),
             dict(A=read("i*k"), v=read("k"), h=read("i", "k")), dict(h=("i", True)), ()),
            ("O[i,j,k] = h[i,j] v[k]", Program({"i": 2, "j": 2, "k": 2}, [Statement(Access("h", "ij"), Access("v", "k"), Access("O", "ijk"), "")], ("O",)),
             dict(h=read("i*j"), v=read("k")), dict(O=("i*j*k", False)), ()),
            ("O[a,b,c,d] = sum_e A[a,b,e] B[c,d,e]", Program({"a": 2, "b": 2, "c": 2, "d": 2, "e": 2},
                                                           [Statement(Access("A", "abe"), Access("B", "cde"), Access("O", "abcd"), "e")], ("O",)),
             dict(A=read("a*b*e"), B=read("c*d*e"), O=read("a*b*c*d", "e")), dict(O=("a*b*c*d", True)), ()),
            ("h with y, h read under j", Program({"i": 2, "k": 3, "j": 2}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
                                                                          Statement(Access("h", "i"), Access("w", "ij"), Access("y", "i"), "j")], ("y",)),
             dict(inp0=read("i*k"), inp1=read("k"), out0=read("i", "j"), inp2=read("i*j"), out1=read("i", "j")),
             dict(out1=("i", True), out0=("i", True)), ("out0",)),
            ("O[x,a,b,c] = v[x] q[a,b,c]", Program({"x": 2, "a": 2, "b": 2, "c": 2}, [Statement(Access("v", "x"), Access("q", "abc"), Access("O", "xabc"), "")], ("O",)),
             dict(v=read("x"), q=read("a*b*c")), dict(O=("x*a*b*c", False)), ()),
        ]
        for name, program, reads, writes, updated in cases:
            with self.subTest(statement=name):
                references = analyze_io(program, capacity=4).soap_reference
                reference = references[-1] if len(references) > 1 else references[0]  # A chain is stated for its group of both.
                self.assertEqual(terms(reference.recorded_data), terms(dominator(reads, writes, updated)))
        # SymPy lists x before a, b and c, so its leading term there has degree one and keeps every term; an alphabetical
        # order would lead with a*b*c and drop x.
        (reference,) = analyze_io(cases[-1][1], capacity=4).soap_reference
        self.assertEqual(reference.recorded_data, "x + a*b*c")

    @unittest.skipUnless((HERE / "build" / "dace" / "dace" / "__init__.py").exists(), "the pinned DaCe checkout builds its own statements")
    def test_the_pinned_pass_states_the_package_data_where_the_declaration_settles_it_and_more_where_it_does_not(self):
        # The pass itself, run on einsum strings with upstream's own generator and its solve stopped after the data, so that
        # no solver is asked: where the declaration settles every access, each statement's Dom_size is the package's recorded
        # data; where a consumer reads a transient under a loop the read does not index, the pass carries that loop and states
        # more, and the package names that in the reference's ``beyond`` instead of attributing its data to the pass.
        import contextlib
        import io
        import os
        import tempfile
        from unittest import mock
        sys.path.insert(0, str(HERE / "build" / "dace"))
        import numpy as np
        from dace.transformation.estimator.soap import soap
        from dace.transformation.estimator.soap.einsum_to_sdfg import sdfg_gen
        from dace.transformation.estimator.soap.sdg import SDG

        @contextlib.contextmanager
        def beside(directory):
            """Work in one directory for a block: the generator leaves files beside itself."""
            before = os.getcwd()
            os.chdir(directory)
            try:
                yield
            finally:
                os.chdir(before)

        def stated(einsum):
            """Return the Dom_size of each statement the pinned pass builds from an einsum string, solving nothing."""
            sizes = []

            def up_to_the_data(self, solver):
                """Run the pinned solve as far as the data, leaving the intensity a symbol for the grouping to read."""
                self.update_ranges()
                self.calculate_dominator_size()
                self.calculate_H_size()
                self.count_V()
                self.rhoOpts = sympy.Symbol("rho")
                sizes.append(str(self.Dom_size))

            with tempfile.TemporaryDirectory() as scratch, beside(scratch):
                with mock.patch.object(soap.SoapStatement, "solve", up_to_the_data), contextlib.redirect_stdout(io.StringIO()):
                    arrays = [np.ones([8] * len(term)) for term in einsum.split("->")[0].split(",")]
                    sdfg, _ = sdfg_gen(einsum, arrays)
                    SDG(sdfg, object())
            return sorted(terms(size) for size in sizes)

        def settled(program):
            """Return the recorded data of each statement alone whose declaration settles it, and what the pass may state beyond the others'."""
            singles = [reference for reference in analyze_io(program, capacity=8).soap_reference if len(reference.statements) == 1]
            return (sorted(terms(reference.recorded_data) for reference in singles if reference.beyond is None),
                    [reference.beyond for reference in singles if reference.beyond is not None])

        chains = {
            "ik,kj->ij": gemm(8, 8, 8),
            "ijk,jl,kl->il": mttkrp(8, 8, 8, 8),
            "ik,kj,ij->i": Program({"i": 8, "k": 8, "j": 8}, [Statement(Access("A", "ik"), Access("B", "kj"), Access("h", "ij"), "k"),
                                                               Statement(Access("h", "ij"), Access("w", "ij"), Access("y", "i"), "j")], ("y",)),
        }
        for einsum, program in chains.items():
            with self.subTest(einsum=einsum):
                settled_data, limits = settled(program)
                self.assertEqual((stated(einsum), limits), (settled_data, []))
        beyond = Program({"i": 8, "k": 8, "j": 8}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
                                                     Statement(Access("h", "i"), Access("w", "ij"), Access("y", "i"), "j")], ("y",))
        settled_data, limits = settled(beyond)
        self.assertEqual(stated("ik,k,ij->i"), sorted(settled_data + [terms("2*i*j + 2*i")]))
        self.assertEqual(limits, ["the pinned pass may carry a loop of y on its read of h, counting it beyond its size"])

    def test_mttkrps_references_map_onto_the_recorded_replies(self):
        # Upstream's path is our declaration: x[j,k,l] = v[j,l] w[k,l], then u[i,l] reduced over (j, k) by t[i,j,k] x[j,k,l].
        # The consumer's reference maps onto its reply field for field, and the group of both statements takes the fused
        # statement's, with the reply's intensity, budget, tile and term. The product's reply answers a different question: upstream's data leaves out
        # the written x, so its term is below the traffic of writing x once, and the package derives the constant intensity.
        capacity = 8
        program = mttkrp(*([capacity] * 4))
        product, consumer, merged = analyze_io(program, capacity=capacity).soap_reference
        solves = {solve["name"]: solve for solve in own(MTTKRP["solves"])}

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

        # The group of both statements: its reference is the fused statement's, which omits the intermediate x from its data and spells its
        # work as the product of all the axes; it has no finite certificate of its own.
        fused = solves["out1_1;out0_1"]
        reply = json.loads(fused["exchanges"][0]["response"])
        self.assertEqual((merged.group, merged.statements, merged.inputs), ("x;u", ("x", "u"), ("v", "w", "t")))
        self.assertEqual((terms(merged.required_data), merged.work), (terms(fused["Dom_size"]), fused["H_size"]))
        self.assertEqual((merged.variables, merged.branch, merged.responder, merged.count), (tuple(reply["variables"]), "solver", "vertex enumeration", None))
        self.assertEqual(merged.lengths, (sympy.Rational(1, 3), sympy.Rational(1, 3), sympy.Rational(1, 3), sympy.Rational(2, 3)))
        self.assertTrue(encloses(merged.intensity, at_instance(reply["rhoOpts"][0], capacity, [8] * 4)))
        self.assertEqual(merged.budget, at_instance(reply["Xopts"][0], capacity, [8] * 4))
        self.assertTrue(encloses(merged.leading_term, at_instance(fused["Q"], capacity, [8] * 4)))
        for axis, variable in enumerate(merged.variables):
            self.assertTrue(encloses(merged.inner_tile[axis], at_instance(reply["varsOpt"][axis], capacity, [8] * 4, budget=merged.budget / capacity)))
            if variable != fused["stream_dim"]:
                self.assertTrue(encloses(merged.inner_tile[axis], at_instance(fused["inner_tile"][axis], capacity, [8] * 4)))
        selected = MTTKRP["stages"]["analysis"]["selected"]
        self.assertEqual([group["name"] for group in selected], ["out1_1;out0_1"])
        self.assertTrue(encloses(merged.leading_term, at_instance(selected[0]["Q"], capacity, [8] * 4)))

        # The product alone: upstream's request leaves out the written x, which its statement writes without reducing and so
        # never reads back, so its term is below the compulsory floor here. The record's data is derived in the test above.
        solve = solves["contraction_inp2_inp1"]
        reply = json.loads(solve["exchanges"][0]["response"])
        self.assertEqual((solve["exchanges"][0]["request"], product.work), ("j*l + k*l;j*k*l", solve["H_size"]))
        self.assertEqual((product.branch, product.budget, product.intensity, product.leading_term),
                         ("constant_intensity", None, (Fraction(1), Fraction(1)), (Fraction(512), Fraction(512))))
        self.assertEqual((reply["rhoOpts"], reply["Xopts"], reply["varsOpt"]), (["S"], ["2*S"], ["X/2", "X/2", "1"]))
        alone = Program(dict(j=8, k=8, l=8), [Statement(Access("v", "jl"), Access("w", "kl"), Access("x", "jkl"), "")], ("x",))
        self.assertEqual(float(at_instance(solve["Q"], capacity, [8] * 4)), 64.0)
        self.assertLess(float(at_instance(solve["Q"], capacity, [8] * 4)), alone.compulsory)  # 512 words of x are stored once at least.


if __name__ == "__main__":
    unittest.main()
