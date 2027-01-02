"""Validate memory-safe plans, exact streamed traffic and asymptotic bounds."""

from dataclasses import replace
from fractions import Fraction
from math import prod
import unittest
from unittest.mock import patch

from deinsum import (
    Access, Program, Statement, analyze_certified, certify_stream_tile,
    declare_einsum, gemm, plan_streamed_tiles, replay_streamed_tiles,
    trace_streamed_tiles, triangular_syrk,
)


class StreamPlanningTests(unittest.TestCase):
    def test_geometry_becomes_a_feasible_non_enumerating_plan(self):
        p=gemm(8,8,3)
        selection=analyze_certified(p,16)
        with patch.object(Program,"points",side_effect=AssertionError("enumeration")), \
             patch.object(Program,"producer",side_effect=AssertionError("trace lowering")):
            plan=plan_streamed_tiles(selection)
        tile,=plan.tiles
        self.assertLessEqual(tile.footprint,selection.capacity)
        self.assertIsNotNone(tile.seed)
        self.assertLessEqual(tile.sides[0][1]*tile.sides[1][1]+sum(b for _,b in tile.sides),16)
        a=[[i+j for j in range(3)] for i in range(8)]
        b=[[i-j for j in range(8)] for i in range(3)]
        run=replay_streamed_tiles(plan,{"A":a,"B":b})
        self.assertEqual(run.outputs["C"],[[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(8)] for i in range(8)])
        self.assertEqual((run.peak,run.traffic),(tile.footprint,plan.traffic_upper))
        with self.assertRaisesRegex(ValueError,"invalid footprint"):
            list(trace_streamed_tiles(replace(plan,tiles=(replace(tile,footprint=1),))))

    def test_arbitrary_rank_and_multistatement_policy_under_native_permissions(self):
        d=declare_einsum("abuv,uvcd,cdef->abef",dict(a=2,b=2,u=2,v=3,c=2,d=2,e=2,f=3))
        sel=d.analyze(12)
        plan=plan_streamed_tiles(sel)
        # Independent contraction of all four reduction coordinates via two stages.
        a=[[[[i+j+u-v+1 for v in range(3)] for u in range(2)] for j in range(2)] for i in range(2)]
        b=[[[[u-v+c-d+2 for d in range(2)] for c in range(2)] for v in range(3)] for u in range(2)]
        c=[[[[c+d-e+f for f in range(3)] for e in range(2)] for d in range(2)] for c in range(2)]
        expected=[[[[sum(a[i][j][u][v]*b[u][v][k][l]*c[k][l][e][f]
                          for u in range(2) for v in range(3) for k in range(2) for l in range(2))
                      for f in range(3)] for e in range(2)] for j in range(2)] for i in range(2)]
        run=replay_streamed_tiles(plan,{"input0":a,"input1":b,"input2":c})
        self.assertEqual(run.outputs["result"],expected)
        self.assertEqual(run.traffic,plan.traffic_upper)
        self.assertEqual(run.updates,d.program.work)
        self.assertEqual(tuple(t.statement for t in plan.tiles),tuple(d.program.statements))
        intermediate,=plan.intermediate_blocks
        self.assertEqual((intermediate.array,intermediate.full_shape,intermediate.full_words),
                         ("tmp0",(2,2,2,2),16))
        self.assertEqual(intermediate.resident_words,prod(dict(plan.tiles[0].sides).values()))
        self.assertLessEqual(run.peak,plan.capacity)

    def test_alias_upper_bound_and_refuse_unproved_policy_not_infeasibility(self):
        p=Program(dict(i=4,k=3),(Statement(Access("A","ik"),Access("A","ik"),Access("C","i"),"k"),),("C",))
        selection=analyze_certified(p,2)
        self.assertIsNone(selection.infeasible)
        with self.assertRaisesRegex(ValueError,"not an infeasibility proof"):
            plan_streamed_tiles(selection)
        plan=plan_streamed_tiles(analyze_certified(p,8))
        self.assertLess(replay_streamed_tiles(plan).traffic,plan.traffic_upper)
        with self.assertRaisesRegex(ValueError,"fresh rectangular"):
            plan_streamed_tiles(analyze_certified(triangular_syrk(4,4),8))

    def test_contiguous_reduction_blocks_preserve_actual_chain_and_clip(self):
        # Attribute spelling differs from declared loop order. A
        # nonassociative update detects any illegal reduction reordering.
        c=Access("C","il")
        p=Program(dict(i=3,j=3,k=5,l=2),(Statement(output=c,
            operands=(Access("A","ij"),Access("B","jk"),Access("D","kl"),c),
            reduction="kj",order="iljk",function=lambda a,b,d,old:2*old+a*b*d),),("C",))
        sel=analyze_certified(p,28)
        tile=certify_stream_tile(p,"C",{"i":2,"l":2},reduction_sides={"j":2,"k":5})
        self.assertEqual(tile.reduction_sides,(("j",2),("k",5)))
        self.assertEqual((tile.footprint,tile.reads_upper,tile.writes),(28,79,6))
        self.assertEqual([b.tile_shape for b in tile.blocks],[(2,2),(2,5),(5,2),(2,2)])
        with self.assertRaisesRegex(ValueError,"not contiguous"):
            certify_stream_tile(p,"C",{"i":2,"l":2},reduction_sides={"j":2,"k":2})
        a=[[i+j+1 for j in range(3)] for i in range(3)]
        b=[[j-k+1 for k in range(5)] for j in range(3)]
        d=[[k+l+1 for l in range(2)] for k in range(5)]
        expected=[]
        for i in range(3):
            row=[]
            for l in range(2):
                acc=0
                for j in range(3):
                    for k in range(5):
                        acc=2*acc+a[i][j]*b[j][k]*d[k][l]
                row.append(acc)
            expected.append(row)
        plan=replace(plan_streamed_tiles(sel),tiles=(tile,))
        run=replay_streamed_tiles(plan,{"A":a,"B":b,"D":d})
        self.assertEqual(run.outputs["C"],expected)
        self.assertEqual((run.peak,run.traffic),(28,85))
        # Test tails on the innermost reduction axis too.
        clipped=certify_stream_tile(p,"C",{"i":2,"l":2},reduction_sides={"j":1,"k":3})
        run=replay_streamed_tiles(replace(plan,tiles=(clipped,)),{"A":a,"B":b,"D":d})
        self.assertEqual(run.outputs["C"],expected)
        self.assertEqual(run.traffic,clipped.traffic_upper)

    def test_direct_chain_blocking_recovers_memory_exponent(self):
        # Not a binary contraction path: a direct three-factor
        # multiply-accumulate over ordered j,k. K=q fits inside the
        # block, so blocking j does not reorder any chain.
        from deinsum import analyze_symbolic
        for q in (2,4,8,32):
            n=q*q
            s=4*q*q
            p=Program(dict(i=n,j=n,k=q,l=n),(Statement(output=Access("C","il"),
                operands=(Access("A","ij"),Access("B","jk"),Access("D","kl")),
                reduction="jk",order="iljk"),),("C",))
            self.assertEqual(str(analyze_symbolic(p).term.leading),"(4*i*j*k*l)*S^(-1)")
            tile=certify_stream_tile(p,"C",{"i":q,"l":q},reduction_sides={"j":q,"k":q})
            self.assertEqual((tile.footprint,tile.traffic_upper),(s,3*q**5+q**4))
            sel=analyze_certified(p,s)
            with patch.object(Program,"points",side_effect=AssertionError("enumeration")), \
                 patch.object(Program,"producer",side_effect=AssertionError("lowering")):
                plan=plan_streamed_tiles(sel)
            self.assertLessEqual(plan.traffic_upper,tile.traffic_upper)
            # Exact ratio to continuous lower q^5 is 3+1/q.
            self.assertEqual(Fraction(tile.traffic_upper,q**5),3+Fraction(1,q))
            if q>=4:
                self.assertGreaterEqual(sel.lower_bound,q**5-4)
            if q==2:
                run=replay_streamed_tiles(plan)
                self.assertEqual((run.peak,run.traffic),(plan.peak_upper,plan.traffic_upper))

    def test_streamed_bound_has_correct_gemm_and_bundled_asymptote(self):
        # General independent pair bundles. Choosing a side q on one
        # coordinate of each free bundle and 1 elsewhere gives exact
        # 2*I*J*K/q + I*J when q divides the active extents.
        for q in (2,4,16,64):
            n=q*q
            s=q*q+2*q
            for p,sides,i,j,k in (
                (gemm(n,n,n),{"i":q,"j":q},n,n,n),
                (declare_einsum("abuv,uvcd->abcd",dict(a=n,b=2,u=n,v=2,c=n,d=2)).program,
                 {"a":q,"b":1,"c":q,"d":1},2*n,2*n,2*n)):
                name,=p.statements
                tile=certify_stream_tile(p,name,sides)
                self.assertEqual(tile.footprint,s)
                self.assertEqual(tile.traffic_upper,2*i*j*k//q+i*j)
                # Ratio squared to 2 I J K / sqrt(S), finite and exact.
                ratio_squared=Fraction(tile.traffic_upper**2*s,4*(i*j*k)**2)
                self.assertGreaterEqual(ratio_squared,1)
                self.assertLessEqual(ratio_squared,1+Fraction(6,q))
                if q<=4:
                    plan=plan_streamed_tiles(analyze_certified(p,s))
                    self.assertLessEqual(plan.traffic_upper,tile.traffic_upper)
                    self.assertEqual(replay_streamed_tiles(plan).traffic,plan.traffic_upper)
