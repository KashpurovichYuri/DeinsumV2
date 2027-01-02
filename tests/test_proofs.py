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
            self.assertEqual(selected.lower_bound,expected)
            self.assertEqual(legacy.lower_bound,expected)
            group = [c.count for c in selected.candidates if c.method=="group cover"]
            self.assertEqual(group,[count for proof in legacy.certificate.groups for count in proof.counts])
            conditional, = (c for c in selected.candidates if c.method=="phase-local supply")
            self.assertEqual(conditional.count.value,3212)
            self.assertNotIn(conditional,selected.applicable)
            self.assertNotIn(conditional, (selected.selected,))

    def test_connected_subgroup_proofs_preserve_external_import_scope(self):
        p = three_mm(8,8,8,8,8)
        p = Program(p.extents, (
            Statement(Access("A","ik"),Access("B","ik"),Access("X","ik"),""),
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
