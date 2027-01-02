"""Check contraction paths against independent integer expressions."""

import importlib.util
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from deinsum import analyze_certified, declare_einsum, deinsum_chain, replay, trace_in_statement_order


class EinsumTests(unittest.TestCase):
    def test_live_labels_and_path_reassociation(self):
        extents = dict(i=2,j=3,k=2,l=2)
        data = {"A":[[1,2,-3],[2,-1,1]], "B":[[1,2],[3,-1],[2,4]], "C":[[-3,2],[0,1],[1,2]]}
        expected = [[[sum(data["A"][i][j]*data["B"][j][k]*data["C"][j][l]
                          for j in range(3)) for l in range(2)]
                     for k in range(2)] for i in range(2)]
        for path in (None, ((1,2),(0,1)), ((0,2),(0,1))):
            d = declare_einsum("ij,jk,jl->ikl",extents,path=path,input_names=("A","B","C"))
            first = next(iter(d.program.statements.values()))
            self.assertIn("j",first.output.axes)
            p = d.program
            run = replay(p,data,50,trace_in_statement_order(p,release=True))
            self.assertEqual(run.outputs["result"],expected)
            self.assertLessEqual(d.analyze(50).lower_bound,run.reads+run.writes)

    def test_new_large_declaration_without_schedule(self):
        d = declare_einsum("abc,bd,ce->ade",dict(a=100,b=80,c=60,d=120,e=90),
                           path=((1,0),(0,1)))
        with patch("deinsum.analyze.candidate_orders",side_effect=AssertionError("schedule")):
            result = d.analyze(64,all_groups=True,recomputation=False)
        self.assertGreater(result.lower_bound,d.program.compulsory)
        self.assertEqual(result.program,d.program)
        self.assertEqual(d.path,((1,0),(0,1)))

    def test_deinsum_section_ii_path_matches_existing_control(self):
        sizes = dict(i=5,j=3,k=2,a=7,l=11)
        d = declare_einsum("ijk,ja,ka,al->il",sizes,path=((1,2),(0,2),(1,0)),
                           input_names=("T","J","K","L"),output_name="Z")
        control = deinsum_chain(**sizes)
        self.assertEqual(d.program.work,control.work)
        self.assertEqual(d.program.compulsory,control.compulsory)
        self.assertEqual(d.program.work,637)
        for repeats in (False,True):
            actual = d.analyze(8,all_groups=True,recomputation=repeats)
            expected = analyze_certified(control,8,all_groups=True,recomputation=repeats)
            self.assertEqual(actual.lower_bound,expected.lower_bound)
            self.assertEqual(actual.lower_bound,197 if repeats else 245)

    def test_refusals_and_optional_path(self):
        for expr, sizes in (("ii,j->ij",dict(i=2,j=2)),("...i,i->",dict(i=2)),
                            ("ij,jk",dict(i=2,j=2,k=2)),("i,j->z",dict(i=2,j=2))):
            with self.assertRaises(ValueError):
                declare_einsum(expr,sizes)
        with self.assertRaises(ValueError):
            declare_einsum("i,i,i->",dict(i=3),path=((0,1),(0,2)))
        if importlib.util.find_spec("opt_einsum") is not None:
            d = declare_einsum("ij,jk,kl->il",dict(i=2,j=3,k=4,l=5),path="optimal")
            self.assertEqual(d.path_source,"opt_einsum optimal")
            self.assertEqual(len(d.path),2)
        proposer = Mock(return_value=([(1,2),(0,1)],None))
        with patch.dict("sys.modules",{"opt_einsum":SimpleNamespace(contract_path=proposer)}):
            d = declare_einsum("ij,jk,kl->il",dict(i=2,j=3,k=4,l=5),path="optimal")
            self.assertEqual(d.path,((1,2),(0,1)))
            self.assertEqual(d.path_source,"opt_einsum optimal")
        proposer.assert_called_once_with("ij,jk,kl->il",(2,3),(3,4),(4,5),shapes=True,optimize="optimal")
        with patch.dict("sys.modules",{"opt_einsum":None}):
            with self.assertRaisesRegex(ImportError,"opt_einsum"):
                declare_einsum("i,i->",dict(i=3),path="optimal")
        d = declare_einsum("i,i->",dict(i=3))
        self.assertEqual(d.program.work,3)
