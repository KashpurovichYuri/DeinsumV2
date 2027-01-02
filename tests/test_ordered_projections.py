"""Audit symbolic cross-writer finality and phase caps independently."""

import unittest
from unittest.mock import patch

from deinsum import (
    Access, Move, OrderedProgram, Point, Statement, analyze_ordered_projections,
    compile_versions, ordered_cholesky, ordered_lu, replay_ordered, scaled_gemm,
    trace_ordered,
)
from deinsum.covers import MonomialWorkCap


class OrderedProjectionTests(unittest.TestCase):
    def test_symbolic_cross_writer_roles_and_coefficients_without_enumeration(self):
        with patch.object(OrderedProgram,"points",side_effect=AssertionError("version enumeration")):
            lu = analyze_ordered_projections(ordered_lu(10000),"update")
            self.assertEqual(lu.groups,((0,),(1,),(2,)))
            self.assertEqual(str(lu.candidates[0].term.leading),"(2/3*N^3)*S^(-1/2)")
            self.assertEqual(lu.artificial,10000**2)
            self.assertGreater(lu.finite_bound(100).value,0)
            ch = analyze_ordered_projections(ordered_cholesky(40),"update")
            self.assertEqual(ch.groups,((0,1),(2,)))
            self.assertEqual(str(ch.candidates[1].term.leading),"(1/6*N^3)*(2)^(1/2)*S^(-1/2)")
            gemm = analyze_ordered_projections(scaled_gemm(8,8,8),"product")
            self.assertEqual(str(gemm.candidates[0].term.leading),"(2*i*j*k)*S^(-1/2)")
            self.assertEqual(gemm.artificial,0)

    def test_refuse_nonfinal_factor_and_unpaid_creation(self):
        p = ordered_lu(4)
        reversed_stages = OrderedProgram(p.extents,dict(reversed(tuple(p.statements.items()))),
                                         inputs=p.inputs,outputs=p.outputs,outer="k")
        with self.assertRaisesRegex(ValueError,"finality"):
            analyze_ordered_projections(reversed_stages,"update")
        p = scaled_gemm(2,2,2)
        a = Access("C","ij")
        changed = OrderedProgram(p.extents,{
            "overwrite":Statement(output=a,operands=(Access("B","ij"),),
                                  reduction="",function=lambda b:b),
            "product":p.statement("product"),
        },inputs=p.inputs,outputs=p.outputs)
        with self.assertRaisesRegex(ValueError,"without reading"):
            analyze_ordered_projections(changed,"product")

    def test_marked_phases_cover_full_factorization_traces(self):
        for program in (ordered_lu(6),ordered_cholesky(6),scaled_gemm(4,5,3)):
            name = "product" if "product" in program.statements else "update"
            certificate = analyze_ordered_projections(program,name)
            ledger = compile_versions(program)
            # Independently record terminal writers, including divide/sqrt.
            last = {record.output.word:point for point,record in ledger.records.items()}
            roots = {point for word,point in last.items()
                     if certificate.artificial and word.array==certificate.roles[-1].name}
            self.assertLessEqual(len(roots),certificate.artificial)
            for s in (3,8,16):
                trace = tuple(trace_ordered(program,s))
                measured = replay_ordered(program,None,s,trace)
                for budget in (s+1,2*s,3*s,3*s+1):
                    marks,points=0,[]
                    def audit():
                        for candidate in certificate.candidates:
                            chosen = points
                            if candidate.kind=="strict symmetric half":
                                chosen = [p for p in points if p.indices[1]>p.indices[2]]
                            images = [{word_at(program,p,a) for p in chosen} for a in certificate.roles]
                            size = sum(len(set().union(*(images[i] for i in g))) for g in certificate.groups)
                            cap = MonomialWorkCap(candidate.cap.radicand,candidate.cap.root,candidate.cap.powers[0][1])
                            self.assertLessEqual(size,budget)
                            self.assertLessEqual(len(chosen),cap.floor(budget))
                    for op in trace:
                        mark = ((isinstance(op,Move) and op.action in ("load","store")) or op in roots)
                        if mark and marks==budget-s:
                            audit()
                            marks,points=0,[]
                        marks+=mark
                        if isinstance(op,Point) and op.statement==name:
                            points.append(op)
                    audit()
                    for b in certificate.finite_bounds(s,budget=budget,exact_compulsory=True):
                        self.assertLessEqual(b.value,measured.traffic)
                self.assertLessEqual(certificate.finite_bound(s,exact_compulsory=True).value,measured.traffic)


def word_at(program,point,access):
    """Independently project a point onto an accessed physical address."""
    from deinsum import Word
    return Word(access.name,tuple(point.indices[program.axes[point.statement].index(a)] for a in access.axes))
