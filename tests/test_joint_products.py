"""Verify the shared-budget proof against independent phase sets and traces."""

from dataclasses import replace
from itertools import combinations
import unittest

from deinsum import (
    Move, Point, analyze_joint_products, analyze_joint_supply, emit_moves_for_grouped_updates, fusion,
    group_counts, polybench_three_mm, replay, three_mm, two_mm,
)


def recomputing_trace(p, *, reverse=False):
    """Recreate each required intermediate, including an alternate saved prefix.

    Produce a different root after saving the first step, then restore
    the saved prefix. Provenance cannot be inferred from the latest
    execution of a vertex alone.
    """
    consumer, = p.outputs
    for point in p.points(consumer):
        words = p.words(point)
        for w in (reversed(words[:-1]) if reverse else words[:-1]):
            if w.array not in p.intermediates:
                yield Move("load",w)
                continue
            for step in range(p.chain_length(w)):
                update = p.producer(w,step)
                inputs = p.words(update)[:-1]
                for word in inputs:
                    yield Move("load",word)
                yield update
                if step == 0 and p.chain_length(w)>1:
                    yield Move("store",w)
                    yield Move("drop",w)
                    yield update
                    yield Move("drop",w)
                    yield Move("load",w)
                for word in inputs:
                    yield Move("drop",word)
        yield point
        for w in words[:-1]:
            yield Move("drop",w)
        out = words[-1]
        if p.reduction_step(point)+1 == p.chain_length(out):
            yield Move("store",out)
            yield Move("drop",out)


def checked_lineages(p, trace):
    """Reconstruct actual checkpoint lineages, selected first completions and uses."""
    fast, slow, first, reads = {}, {}, {}, {}
    for position, op in enumerate(trace):
        if isinstance(op,Move):
            if op.word.array in p.intermediates:
                if op.action == "load":
                    fast[op.word] = slow[op.word]
                elif op.action == "store":
                    slow[op.word] = fast[op.word]
                else:
                    del fast[op.word]
            continue
        words = p.words(op)
        w = words[-1]
        if w.array in p.intermediates:
            step = p.reduction_step(op)
            fast[w] = (*(fast[w] if step else ()),position)
            if step+1 == p.chain_length(w):
                first.setdefault(w,fast[w])
        else:
            reads[position] = {x:fast[x] for x in words[:-1] if x in fast}
    return first, reads


def phase_evidence(p, trace, capacity, budget, certificate):
    """Audit one partition using actual occurrence identities and charged word unions."""
    first, reads = checked_lineages(p,trace)
    roots = {path[0] for path in first.values()}
    selected = {i for path in first.values() for i in path}
    marks = boundaries = count = 0
    start = 0
    classes = {k.local:k.specialize(certificate.values) for k in certificate.classes}
    seen = set()

    def check(end):
        buckets = {key:[] for key in classes}
        charges = {key:set() for key in classes}
        for i in range(start,end):
            op = trace[i]
            if i in selected:
                buckets[()].append(i)
                charges[()].update(p.words(op))
            elif i in reads:
                local = tuple(n for n in p.intermediates
                              if any(w.array==n and path[0]>=start for w,path in reads[i].items()))
                buckets[local].append(i)
                charges[local].update(w for w in p.words(op) if w.array not in local)
                for word,path in reads[i].items():
                    if word.array in local:
                        assert all(start<=j<=i for j in path)
                        for j in path:
                            charges[local].update(p.words(trace[j])[:-1])
        for key, points in buckets.items():
            assert len(charges[key])<=budget, (key,len(charges[key]),budget)
            assert len(points)<=classes[key].floor(budget), (key,len(points),classes[key].floor(budget))
            if points:
                seen.add(key)
        return sum(map(len,buckets.values()))

    for i,op in enumerate(trace):
        mark = (isinstance(op,Move) and op.action=="load") or i in roots or (
            isinstance(op,Point) and op.statement in p.outputs and p.reduction_step(op)==0)
        if mark and marks==budget-capacity:
            count += check(i)
            boundaries += 1
            start,marks = i,0
        marks += mark
    count += check(len(trace))
    return count,boundaries,seen,len(roots)


class JointProductsTests(unittest.TestCase):
    def test_symbolic_terms_and_scope(self):
        for p, n, a in ((two_mm(8,8,8,8), 4, 64),
                        (polybench_three_mm(8,8,8,8,8), 6, 128),
                        (three_mm(8,8,8,8,8), 6, 128)):
            q = analyze_joint_products(p, dimensions=dict.fromkeys(p.extents, "N"))
            self.assertEqual(str(q.term), f"({n}*N^3)*S^(-1/2)")
            self.assertEqual(q.finite_bound(8).artificial, a)
            self.assertTrue(q.scope.covers(frozenset()))
            self.assertFalse(q.scope.covers(frozenset({"X"})))
            self.assertGreater(q.finite_bound(8).value, group_counts(p, tuple(p.statements), 8)[0].value)

    def test_arbitrary_subsets(self):
        for p in (two_mm(2,2,2,2),polybench_three_mm(2,2,2,2,2),three_mm(2,2,2,2,2)):
            # Include points from each statement, including phase sets not themselves schedules.
            points = tuple(pt for name in p.statements for pt in tuple(p.points(name))[:4])
            for size in range(1,len(points)+1):
                for chosen in combinations(points,size):
                    union = {w for pt in chosen for w in p.words(pt)}
                    self.assertLessEqual(27*size**2, len(union)**3)

    def test_finite_bound_and_phase_marks_against_legal_trace(self):
        for p in (two_mm(4,5,3,6), polybench_three_mm(4,5,3,6,7),three_mm(4,5,3,6,7)):
            proof = analyze_joint_products(p)
            trace = tuple(emit_moves_for_grouped_updates(p, [(pt,) for name in p.statements for pt in p.points(name)]))
            measured = replay(p,None,p.total_words,trace,recomputation=False)
            s = measured.peak
            for budget in (s+1, 2*s, 3*s):
                marks, points, created = 0, [], set()
                for op in trace:
                    first = isinstance(op,Point) and p.words(op)[-1] not in created
                    mark = isinstance(op,Move) and op.action == "load" or first
                    if mark and marks == budget-s:
                        self.assertLessEqual(len({w for pt in points for w in p.words(pt)}),budget)
                        self.assertLessEqual(27*len(points)**2,budget**3)
                        marks, points = 0, []
                    marks += mark
                    if isinstance(op,Point):
                        points.append(op)
                        created.add(p.words(op)[-1])
                self.assertLessEqual(27*len(points)**2,budget**3)
                self.assertLessEqual(proof.finite_bound(s,budget=budget).value,measured.traffic)
            self.assertLessEqual(proof.finite_bound(s).value,measured.traffic)

    def test_selected_lineages_cover_restarts_checkpoints_and_mixed_supply(self):
        for p in (two_mm(2,3,2,3),polybench_three_mm(2,3,2,3,3)):
            with self.subTest(statements=tuple(p.statements)):
                c = analyze_joint_supply(p)
                repeated = tuple(recomputing_trace(p))
                ordinary = tuple(emit_moves_for_grouped_updates(p, [(pt,) for name in p.statements for pt in p.points(name)]))
                data = {name:[[i-j+1 for j in range(p.tensors[name].shape[1])]
                              for i in range(p.tensors[name].shape[0])] for name in p.inputs}
                expected = replay(p,data,p.total_words,ordinary,recomputation=False)
                actual = replay(p,data,p.total_words,repeated,recomputation=True)
                self.assertEqual(actual.outputs,expected.outputs)
                self.assertGreater(actual.updates,p.work)
                reversed_trace = tuple(recomputing_trace(p, reverse=True))
                reversed_run = replay(p,data,p.total_words,reversed_trace,recomputation=True)
                self.assertEqual(reversed_run.outputs,expected.outputs)
                seen = set()
                for trace, run in ((repeated,actual),(reversed_trace,reversed_run),(ordinary,expected)):
                    for budget in (run.peak+1, 2*run.peak, 3*run.peak, run.reads+run.writes+p.work+run.peak):
                        work, phases, classes, marks = phase_evidence(p,trace,run.peak,budget,c)
                        seen.update(classes)
                        self.assertEqual(work,p.work)
                        self.assertEqual(marks,sum(p.tensors[n].size for n in p.intermediates))
                        bound = c.finite_bound(run.peak,budget=budget)
                        self.assertTrue(bound.scope.covers(frozenset(p.intermediates)))
                        self.assertEqual(bound.lineage_marks,tuple(p.intermediates))
                        self.assertLessEqual(bound.full_phases,phases)
                        self.assertLessEqual(bound.value,run.traffic)
                    self.assertLessEqual(c.finite_bound(run.peak).value,run.traffic)
                self.assertEqual(seen,{k.local for k in c.classes})

    def test_mixed_supply_caps_preserve_depth_and_refuse_deeper_graph(self):
        p = polybench_three_mm(3,4,5,6,7)
        c = analyze_joint_supply(p)
        caps = {k.local:k.specialize(c.values) for k in c.classes}
        from fractions import Fraction
        self.assertEqual(caps[("X",)].floor(16),256//(16*4))
        self.assertEqual(caps[("Y",)].floor(24),576//(16*6))
        self.assertEqual(caps[("X","Y")].radicand,Fraction(1,5**5*(4*6)**2))
        with self.assertRaisesRegex(ValueError,"immutable-input producers"):
            analyze_joint_supply(three_mm(2,3,4,5,6))
        with self.assertRaisesRegex(ValueError,"disagrees"):
            replace(c, classes=c.classes[:1]).finite_bound(8)

    def test_refuse_other_graphs_and_forged_certificate(self):
        with self.assertRaisesRegex(ValueError,"not a fresh"):
            analyze_joint_products(fusion(2,2,2))
        q = analyze_joint_products(two_mm(3,4,5,6))
        with self.assertRaisesRegex(ValueError,"disagrees"):
            replace(q,shared=()).finite_bound(8)
