"""Audit address-union caps on actual repeated-vertex trace phases."""

import unittest
from unittest.mock import patch

from deinsum import (
    OrderedProgram, Point, VertexMove, Word, analyze_vertex_projections,
    compile_versions, gemm, lift_physical_trace, ordered_cholesky,
    ordered_lu, replay_vertices, scaled_gemm, trace_ordered,
)
from deinsum.covers import MonomialWorkCap


class VertexProjectionTests(unittest.TestCase):
    def test_coefficients_and_symbolic_floor_without_version_enumeration(self):
        with patch.object(OrderedProgram,"points",side_effect=AssertionError("version enumeration")):
            lu = analyze_vertex_projections(ordered_lu(10000),"update")
            ch = analyze_vertex_projections(ordered_cholesky(10000),"update")
            gem = analyze_vertex_projections(OrderedProgram.from_program(gemm(10000,10000,10000)),"C")
            self.assertEqual(str(lu.candidates[1].term.leading),"(1/3*N^3)*(16/27)^(1/2)*S^(-1/2)")
            self.assertEqual(str(ch.candidates[1].term.leading),"(1/6*N^3)*(8/27)^(1/2)*S^(-1/2)")
            self.assertEqual(str(gem.candidates[0].term.leading),"(2*i*j*k)*S^(-1/2)")
            self.assertEqual(gem.lineage_marks,("C",))
            self.assertEqual(gem.program.compulsory_floor(),300000000)
            self.assertGreater(lu.finite_bound(100,budget=300).value,0)

    def test_repeated_traces_and_phase_caps(self):
        for p,name in ((ordered_lu(5),"update"),(ordered_cholesky(5),"update"),
                       (scaled_gemm(4,3,5),"product"),(OrderedProgram.from_program(gemm(4,3,5)),"C")):
            ledger = compile_versions(p)
            proof = analyze_vertex_projections(p,name)
            self.assertLessEqual(p.compulsory_floor(),ledger.compulsory)
            for s in (4,8,16):
                trace = []
                for op in lift_physical_trace(p,trace_ordered(p,s-1)):
                    trace.append(op)
                    if isinstance(op,Point):
                        # Recompute every vertex while its exact sources remain resident.
                        trace.extend((VertexMove("drop",ledger.records[op].output),op))
                run = replay_vertices(p,None,s,trace)
                self.assertEqual(run.updates,2*p.work)
                chosen, seen, roots = set(),set(),set()
                for o in run.occurrences:
                    if o.point.statement!=name:
                        continue
                    if proof.lineage_marks:
                        if o.position not in run.ancestry:
                            continue
                        if ledger.records[o.point].prior is None:
                            roots.add(o.position)
                    elif o.point in seen:
                        continue
                    chosen.add(o.position)
                    seen.add(o.point)
                self.assertEqual(len(chosen),p.work_of(name))
                self.assertLessEqual(len(roots),proof.artificial)
                for budget in (s+1,2*s,3*s):
                    marks,points=0,[]
                    def audit():
                        for candidate in proof.candidates:
                            selected = points
                            if candidate.kind=="strict symmetric half":
                                i,j = proof.roles[-1].axes
                                axes=p.axes[name]
                                selected=[q for q in points if q.indices[axes.index(i)]!=q.indices[axes.index(j)]]
                            words={word_at(p,q,a) for q in selected for a in proof.roles}
                            self.assertLessEqual(len(words),budget)
                            cap=MonomialWorkCap(candidate.cap.radicand,candidate.cap.root,candidate.cap.powers[0][1])
                            self.assertLessEqual(len(selected),cap.floor(budget))
                    for pos,op in enumerate(trace):
                        mark = (isinstance(op,VertexMove) and op.action in ("load","store")) or pos in roots
                        if mark and marks==budget-s:
                            audit()
                            marks,points=0,[]
                        marks+=mark
                        if pos in chosen:
                            points.append(op)
                    audit()
                    for b in proof.finite_bounds(s,budget=budget,exact_compulsory=True):
                        self.assertLessEqual(b.value,run.traffic)


def word_at(program,point,access):
    return Word(access.name,tuple(point.indices[program.axes[point.statement].index(a)] for a in access.axes))
