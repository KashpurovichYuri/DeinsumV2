"""Audit address-union caps on actual repeated-vertex trace phases."""

import unittest
from unittest.mock import patch

from deinsum import (
    OrderedProgram, Point, VertexMove, Word, analyze_vertex_projections,
    compile_versions, gemm, lift_physical_trace, ordered_cholesky,
    analyze_vertex_terminal_roles, analyze_ordered_projections,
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


    def test_first_terminal_marks_survive_recreated_old_versions(self):
        # Recompute each direct predecessor from older checkpoints, even
        # after finalizing a different occurrence of the same address.
        for p in (ordered_lu(6),ordered_cholesky(6)):
            with patch.object(OrderedProgram,"points",side_effect=AssertionError("enumeration")):
                proof = analyze_vertex_terminal_roles(p,"update")
                strict = analyze_ordered_projections(p,"update")
                self.assertEqual(proof.candidates,strict.candidates)
                self.assertEqual(proof.finite_bound(8).value,strict.finite_bound(8).value)
                self.assertFalse(proof.finite_bound(8).scope.made_once)
                self.assertEqual(proof.finite_bound(8).terminal_marks,("A",))
            ledger = compile_versions(p)
            trace = tuple(recreate_predecessors(ledger))
            run = replay_vertices(p,None,12,trace)
            self.assertGreater(run.updates,p.work)
            self.assertLessEqual(run.peak,12)
            terminals = {}
            for record in ledger.records.values():
                terminals[record.output.word] = record.output.writer
            seen, counted, marks = set(),set(),set()
            for occurrence in run.occurrences:
                point = occurrence.point
                if point in seen:
                    continue
                seen.add(point)
                if point.statement=="update":
                    counted.add(occurrence.position)
                word = ledger.records[point].output.word
                if word.array==proof.geometry.roles[-1].name and terminals[word]==point:
                    marks.add(occurrence.position)
            self.assertEqual(len(counted),p.work_of("update"))
            self.assertLessEqual(len(marks),proof.artificial)
            for capacity in (run.peak,12):
                for budget in (capacity+1,2*capacity,3*capacity,run.traffic+p.work+capacity):
                    used,updates,terminals_here=0,[],set()
                    def audit():
                        roles=proof.geometry.roles
                        images=[{word_at(p,q,a) for q in updates} for a in roles]
                        groups=[set().union(*(images[i] for i in g)) for g in proof.geometry.groups]
                        # Check every doubly charged address has a first
                        # terminal execution inside this exact phase.
                        self.assertLessEqual(set().union(*images[:2]) & images[2],terminals_here)
                        self.assertLessEqual(sum(map(len,groups)),budget)
                        for candidate in proof.candidates:
                            selected=updates
                            if candidate.kind=="strict symmetric half":
                                i,j=roles[-1].axes
                                axes=p.axes["update"]
                                selected=[q for q in updates if q.indices[axes.index(i)]!=q.indices[axes.index(j)]]
                            cap=MonomialWorkCap(candidate.cap.radicand,candidate.cap.root,candidate.cap.powers[0][1])
                            self.assertLessEqual(len(selected),cap.floor(budget))
                    for pos,op in enumerate(trace):
                        mark=(isinstance(op,VertexMove) and op.action in ("load","store")) or pos in marks
                        if mark and used==budget-capacity:
                            audit()
                            used,updates,terminals_here=0,[],set()
                        used+=mark
                        if pos in counted:
                            updates.append(op)
                        if pos in marks:
                            terminals_here.add(ledger.records[op].output.word)
                    audit()
                    self.assertLessEqual(proof.finite_bound(capacity,budget=budget).value,run.traffic)

    def test_terminal_roles_refuse_nonfinal_or_nonprior_factor(self):
        # An ordered Cholesky update uses terminal factors. The full
        # scaling/GEMM product is admissible too, whereas a fresh GEMM
        # must use the separate selected-lineage rule.
        with self.assertRaisesRegex(ValueError,"initially available"):
            analyze_vertex_terminal_roles(OrderedProgram.from_program(gemm(2,2,2)),"C")
        self.assertEqual(analyze_vertex_terminal_roles(scaled_gemm(2,2,2),"product").artificial,0)
        p = ordered_lu(4)
        changed = OrderedProgram(p.extents,dict(reversed(tuple(p.statements.items()))),
                                 inputs=p.inputs,outputs=p.outputs,outer="k")
        with self.assertRaisesRegex(ValueError,"finality"):
            analyze_vertex_terminal_roles(changed,"update")


def recreate_predecessors(ledger):
    """Make each update once and recreate direct predecessors from saved checkpoints."""
    for point,record in ledger.records.items():
        resident=set()
        for source in dict.fromkeys(v for v in record.reads if v is not None):
            if source in resident:
                continue
            if source.writer is None:
                yield VertexMove("load",source)
            else:
                temporary=[]
                for parent in dict.fromkeys(v for v in ledger.records[source.writer].reads if v is not None):
                    if parent not in resident:
                        yield VertexMove("load",parent)
                        temporary.append(parent)
                yield source.writer
                for parent in temporary:
                    yield VertexMove("drop",parent)
            resident.add(source)
        yield point
        yield VertexMove("store",record.output)
        yield VertexMove("drop",record.output)
        for source in resident:
            yield VertexMove("drop",source)


def word_at(program,point,access):
    return Word(access.name,tuple(point.indices[program.axes[point.statement].index(a)] for a in access.axes))
