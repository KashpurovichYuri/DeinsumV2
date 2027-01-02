"""Check the native proof selection contract independently of schedule generation."""

import unittest
from unittest.mock import patch

from deinsum import (
    Access, Program, RepeatedAssignments, Statement, analyze_certified, analyze_io,
    gemm, group_counts, jacobi1d, lu, mttkrp, three_mm, three_tap_filter,
)


class ProofSelectionTests(unittest.TestCase):
    def test_scope_selects_finite_counts_not_unrestricted_continuous_terms(self):
        p = three_mm(8,8,8,8,8)
        with patch("deinsum.analyze.candidate_orders", side_effect=AssertionError("schedule generation")), \
             patch("deinsum.proofs.candidate_groups", side_effect=AssertionError("enumerating groups")):
            repeated = analyze_certified(p,8)
            strict = analyze_certified(p,8,recomputation=False)
            partial = analyze_certified(p,8,recomputation={"X":True})
        self.assertEqual((repeated.lower_bound, repeated.selected.method),(722,"recursive supply"))
        self.assertEqual((strict.lower_bound, strict.selected.method),(994,"joint compute-once"))
        self.assertEqual(partial.lower_bound,repeated.lower_bound)
        self.assertEqual(repeated.permitted,frozenset({"X","Y"}))
        self.assertTrue(all(c.scope.covers(repeated.permitted) for c in repeated.applicable))
        self.assertIn("joint compute-once",{c.method for c in repeated.candidates})
        self.assertNotIn("joint compute-once",{c.method for c in repeated.applicable})
        self.assertEqual(repeated.selected.count.lineage_marks,("X","Y"))

    def test_legacy_group_counts_are_retained_and_conditional_is_not_selected(self):
        p = mttkrp(8,8,8,8)
        for repeat,expected in ((True,1551),(False,2498)):
            selected = analyze_certified(p,8,recomputation=repeat,all_groups=True)
            legacy = analyze_io(p,8,recomputation=repeat)
            self.assertEqual(selected.lower_bound,expected if repeat else 2876)
            self.assertEqual(legacy.lower_bound,expected)
            group = [c.count for c in selected.candidates if c.method=="group cover"]
            self.assertEqual(group,[count for proof in legacy.certificate.groups for count in proof.counts])
            conditional, = (c for c in selected.candidates if c.method=="phase-local supply")
            self.assertEqual(conditional.count.value,3212)
            self.assertNotIn(conditional,selected.applicable)
            self.assertNotIn(conditional, (selected.selected,))

    def test_connected_subgroup_proofs_preserve_external_import_scope(self):
        p = three_mm(8,8,8,8,8)
        p = Program(dict(p.extents,z=1), (
            Statement(Access("A","ikz"),Access("B","ik"),Access("X","ik"),"z"),
            p.statement("Y"),p.statement("C")),p.outputs)
        default = analyze_certified(p,8)
        repeated = analyze_certified(p,8,all_groups=True)
        protected = analyze_certified(p,8,all_groups=True,recomputation={"X":False,"Y":True})
        strict = analyze_certified(p,8,all_groups=True,recomputation=False)
        self.assertEqual(default.lower_bound,repeated.lower_bound)
        self.assertEqual((protected.lower_bound,protected.selected.statements,protected.selected.method),
                         (532,("Y","C"),"recursive supply (protected imports)"))
        self.assertEqual((strict.lower_bound,strict.selected.statements,strict.selected.method),
                         (620,("Y","C"),"joint compute-once"))
        self.assertEqual(protected.selected.count.compulsory,p.compulsory)
        self.assertEqual(protected.selected.work,p.work_of("Y")+p.work_of("C"))
        self.assertEqual(protected.selected.scope.made_once,("X",))
        self.assertNotIn(protected.selected,repeated.applicable)
        self.assertTrue(any(r.statements==("Y","C") and r.method=="recursive supply"
                            and "not a fresh" in r.reason for r in repeated.refusals))

    def test_external_mutable_storage_is_not_a_fresh_input(self):
        # A is overwritten rather than made as an immutable projection.
        p = Program(dict(i=8,j=8,k=8),(
            Statement(Access("a","i"),Access("b","j"),Access("A","ij"),""),
            Statement(Access("A","ij"),Access("B","jk"),Access("C","ik"),"j")),
            ("A","C"),in_place=("A",))
        self.assertEqual(group_counts(p,("C",),8),())
        report = analyze_certified(p,8,all_groups=True)
        self.assertFalse(any(c.statements==("C",) for c in report.candidates))
        self.assertTrue(any(r.statements==("C",) and "after an in-place" in r.reason for r in report.refusals))

    def test_specialized_witnesses_and_finite_corrections_survive_selection(self):
        extent = analyze_certified(gemm(100,100,4),324)
        thin, = (c for c in extent.candidates if c.method=="extent cover")
        self.assertEqual(thin.count,thin.witness.phase)
        self.assertEqual(thin.continuous,thin.proof.term(thin.witness.witness))
        self.assertEqual(extent.lower_bound,max(c.count.value for c in extent.applicable))
        version = analyze_certified(lu(16),8)
        self.assertEqual(version.selected.method,"version roles: ordinary roles")
        self.assertEqual(version.selected.count.artificial,225)
        self.assertGreater(version.lower_bound,version.compulsory)
        stencil = analyze_certified(jacobi1d(102,100),10)
        self.assertEqual(stencil.contract,"ordered physical sweeps")
        self.assertEqual(stencil.lower_bound,1330)
        self.assertEqual(stencil.selected.work,12000)
        self.assertEqual(stencil.selected.witness.bulk_width,60)
        self.assertEqual(stencil.selected.count.cap,90)
        self.assertEqual(str(stencil.selected.continuous),"(2*M*T)*S^(-1)")
        self.assertEqual(stencil.selected.count.compulsory,stencil.compulsory)

    def test_structural_refusal_is_distinct_from_capacity_infeasibility(self):
        unsupported = analyze_certified(three_tap_filter(9),10)
        self.assertIsNone(unsupported.infeasible)
        self.assertEqual(unsupported.lower_bound,unsupported.program.compulsory)
        self.assertEqual(unsupported.candidates,())
        self.assertTrue(any("translated" in r.reason for r in unsupported.refusals))
        impossible = analyze_certified(gemm(3,3,3),2)
        self.assertEqual(impossible.lower_bound,27)
        self.assertEqual(len(impossible.infeasible.words),3)
        self.assertIsNone(impossible.selected)
        self.assertEqual(impossible.applicable,())
        with self.assertRaisesRegex(ValueError,"recomputation permission"):
            analyze_certified(jacobi1d(10,5),4,recomputation=True)
        with self.assertRaises(ValueError):
            analyze_certified(gemm(2,3,4),3,dimensions={"i":"N","j":"N"})
        with patch("deinsum.proofs.analyze_joint_products",side_effect=ValueError("certificate failed")):
            with self.assertRaisesRegex(ValueError,"certificate failed"):
                analyze_certified(three_mm(2,2,2,2,2),3)

    def test_unsupported_sweep_geometry_does_not_invent_a_compulsory_count(self):
        period = tuple(Program(dict(i=2,j=2),(
            Statement(output=Access(dst,"ij"),operands=(Access(src,"ij"),),
                      reduction="",function=lambda a:a),), (dst,),in_place=(dst,))
                       for src,dst in (("A","B"),("B","A")))
        p = RepeatedAssignments(period,2,("A",))
        report = analyze_certified(p,4)
        self.assertIsNone(report.infeasible)
        self.assertEqual(report.lower_bound,0)
        self.assertEqual({r.method for r in report.refusals},{"sweep compulsory ledger","space-time"})


class OrderedSelectionTests(unittest.TestCase):
    def test_explicit_recomputation_contracts_not_mixed(self):
        from deinsum import OrderedProgram, ordered_lu, ordered_cholesky, compile_versions
        for p in (ordered_lu(100),ordered_cholesky(100)):
            with patch.object(OrderedProgram,"points",side_effect=AssertionError("version enumeration")):
                strict = analyze_certified(p,16)
                vertex = analyze_certified(p,16,contract="vertex",all_groups=True)
            self.assertEqual(strict.contract,"strict physical ordered versions")
            self.assertEqual(vertex.contract,"fixed CDAG vertices")
            self.assertFalse(strict.exact_compulsory)
            self.assertEqual(strict.lower_bound,vertex.lower_bound)
            self.assertTrue(vertex.selected.method.startswith("first-terminal roles"))
            self.assertTrue(vertex.selected.scope.covers(frozenset(p.shapes)))
            self.assertTrue(any(r.method=="ordered group cover" for r in vertex.refusals))
        p = ordered_lu(4)
        physical = analyze_certified(p,3,exact_compulsory=True)
        vertex = analyze_certified(p,3,contract="vertex",exact_compulsory=True)
        self.assertTrue(physical.exact_compulsory)
        self.assertEqual(physical.compulsory,compile_versions(p).compulsory)
        self.assertIsNone(physical.infeasible)
        self.assertEqual(len(vertex.infeasible.versions),4)
        self.assertEqual(len(set(vertex.infeasible.words)),3)
        self.assertEqual(vertex.applicable,())
        with self.assertRaises(ValueError):
            analyze_certified(p,8,recomputation=True)

    def test_new_general_coordinate_program_in_both_contracts(self):
        from deinsum import OrderedProgram, declare_einsum
        d = declare_einsum("abk,kcd->abcd",dict(a=20,b=30,k=40,c=10,d=20))
        for contract in ("physical","vertex"):
            report = d.analyze(32,contract=contract)
            self.assertIsInstance(report.program,OrderedProgram)
            self.assertGreater(report.lower_bound,report.compulsory)
            self.assertTrue(any(c.continuous is not None for c in report.candidates))
