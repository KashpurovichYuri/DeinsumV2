"""Verify the shared-budget proof against independent phase sets and traces."""

from dataclasses import replace
from itertools import combinations
from fractions import Fraction
from math import prod
import unittest

from deinsum import (
    Access, Move, Point, Program, Statement, analyze_joint_products, analyze_joint_supply, analyze_recursive_supply,
    emit_moves_for_grouped_updates, fusion,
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
        reads[position] = {x:fast[x] for x in words[:-1] if x in fast}
        if w.array in p.intermediates:
            step = p.reduction_step(op)
            fast[w] = (*(fast[w] if step else ()),position)
            if step+1 == p.chain_length(w):
                first.setdefault(w,fast[w])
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
            elif i in reads and op.statement in p.outputs:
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


def recursive_trace(p, *, reverse=False, protected=()):
    """Recompute nested producers with restored old prefixes, holding live operands."""
    resident, completed = set(), set()

    def load(word):
        if word not in resident:
            yield Move("load", word)
            resident.add(word)

    def drop(word):
        yield Move("drop", word)
        resident.remove(word)

    def supply(word):
        if word in resident:
            return
        if word.array not in p.intermediates or word in completed:
            yield from load(word)
            return
        for step in range(p.chain_length(word)):
            point = p.producer(word,step)
            operands = p.words(point)[:-1]
            before = resident.copy()
            for operand in (reversed(operands) if reverse else operands):
                yield from supply(operand)
            yield point
            resident.add(word)
            if step == 0 and p.chain_length(word)>1 and word.array not in protected:
                yield Move("store",word)
                yield from drop(word)
                yield point
                resident.add(word)
                yield from drop(word)
                yield from load(word)
            for operand in operands:
                if operand not in before:
                    yield from drop(operand)
        if word.array in protected:
            yield Move("store",word)
            completed.add(word)

    for output in p.outputs:
        for point in p.points(output):
            words = p.words(point)
            before = resident.copy()
            for operand in (reversed(words[:-1]) if reverse else words[:-1]):
                yield from supply(operand)
            yield point
            resident.add(words[-1])
            for operand in words[:-1]:
                if operand not in before:
                    yield from drop(operand)
            if p.reduction_step(point)+1 == p.chain_length(words[-1]):
                yield Move("store",words[-1])
                yield from drop(words[-1])


def recursive_phase_evidence(p, trace, capacity, budget, certificate):
    """Audit all executed supply uses and counted update classes independently."""
    first, reads = checked_lineages(p,trace)
    group = certificate.base.group
    made = group.produced_intermediates
    marked = (*made, *certificate.scope.made_once)
    roots = {path[0] for w,path in first.items() if w.array in marked}
    selected = {i for w,path in first.items() if w.array in made for i in path}
    selected |= {i for i,op in enumerate(trace) if isinstance(op,Point) and op.statement in group.final_outputs}
    local_names = {a.array for a in certificate.availability}
    caps = {(c.statement,c.local): c.cap for c in certificate.classes}
    resident, charged = set(), set()
    start = marks = phases = total = 0
    seen = set()

    def check(end):
        local_addresses = {n:set() for n in local_names}
        buckets = {key:[] for key in caps}
        base = []
        for i, op in enumerate(trace[start:end],start):
            if not isinstance(op,Point) or op.statement not in certificate.support.statements:
                continue
            words = p.words(op)
            local = tuple(w.array for w in words[:-1] if w.array in local_names and w in reads[i] and reads[i][w][0]>=start)
            for w in words[:-1]:
                if w.array in local:
                    path = reads[i][w]
                    assert len(path)==p.chain_length(w) and all(start<=j<i for j in path)
                    local_addresses[w.array].add(w)
                else:
                    assert w in charged, (w,start,end)
            if i in selected:
                assert words[-1] in charged
                if local:
                    buckets[(op.statement,local)].append(i)
                else:
                    base.append(i)
        assert len(charged)<=budget
        assert 27*len(base)**2<=budget**3
        # Check complete stripes against the available charged/local
        # unions; this uses actual executed reductions, not the caps.
        for name, addresses in local_addresses.items():
            st = p.statement(name)
            a,b = (len({w for w in charged if w.array==f.name} |
                       local_addresses.get(f.name,set())) for f in st.operands)
            assert len(addresses)*prod(p.extents[a] for a in st.reduction)**2<=a*b
        for key, points in buckets.items():
            assert len(points)<=caps[key].floor(budget), (key,len(points),caps[key].floor(budget))
            if points:
                seen.add(key)
        return len(base)+sum(map(len,buckets.values()))

    for i,op in enumerate(trace):
        mark = (isinstance(op,Move) and op.action=="load") or i in roots or (
            isinstance(op,Point) and op.statement in p.outputs and p.reduction_step(op)==0)
        if mark and marks==budget-capacity:
            total += check(i)
            phases += 1
            start,marks,charged = i,0,resident.copy()
        if mark:
            marks += 1
            charged.add(op.word if isinstance(op,Move) else p.words(op)[-1])
        if isinstance(op,Point):
            resident.add(p.words(op)[-1])
        elif op.action=="load":
            resident.add(op.word)
        elif op.action=="drop":
            resident.remove(op.word)
    total += check(len(trace))
    return total,phases,seen,len(roots)


def forest_controls():
    """Declare longer chain, fan-out and nested fork trees."""
    p = three_mm(2,3,2,3,2)
    yield Program(dict(p.extents,n=2), (*p.statements.values(),
                  Statement(Access("C","im"),Access("F","mn"),Access("Z","in"),"m")), ("Z",))
    p = two_mm(2,3,2,3)
    yield Program(dict(p.extents,n=2), (*p.statements.values(),
                  Statement(Access("X","ik"),Access("F","kn"),Access("Z","in"),"k")), ("C","Z"))
    p = polybench_three_mm(2,3,2,3,2)
    yield Program(dict(p.extents,n=2), (
        Statement(Access("A0","in"),Access("A1","nj"),Access("A","ij"),"n"),
        *p.statements.values()), p.outputs)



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

    def test_recursive_caps_reduce_to_shallow_and_preserve_depths(self):
        for p in (two_mm(3,4,5,6),polybench_three_mm(3,4,5,6,7)):
            shallow = analyze_joint_supply(p)
            recursive = analyze_recursive_supply(p)
            caps = {c.local:c.cap for c in recursive.classes}
            for c in shallow.classes[1:]:
                for x in (5,16,31,100):
                    self.assertEqual(c.specialize(shallow.values).floor(x),caps[c.local].floor(x))
        p = three_mm(3,4,5,6,7)
        proof = analyze_recursive_supply(p)
        self.assertEqual([c.cap.terms for c in proof.classes], [
            ((4,Fraction(1,4)),),
            ((4,Fraction(1,5)),(5,Fraction(1,20)))])
        with self.assertRaisesRegex(ValueError,"disagrees"):
            replace(proof, classes=()).finite_bound(8)
        for p,n in zip(forest_controls(),(4,3,4)):
            # Alias dimensions only after changing the declaration to equal sizes.
            equal = Program(dict.fromkeys(p.extents,8), p.statements.values(),p.outputs)
            self.assertEqual(str(analyze_recursive_supply(equal,dimensions=dict.fromkeys(p.extents,"N")).bulk_term),
                             f"({2*n}*N^3)*S^(-1/2)")

    def test_recursive_supply_audits_nested_checkpoints_and_fanout(self):
        for p in (three_mm(2,3,2,3,2), *forest_controls(), polybench_three_mm(2,3,2,3,2)):
            proof = analyze_recursive_supply(p)
            ordinary = tuple(emit_moves_for_grouped_updates(p, [(pt,) for n in p.statements for pt in p.points(n)]))
            data = {n:[[2+i-j for j in range(p.tensors[n].shape[1])]
                       for i in range(p.tensors[n].shape[0])] for n in p.inputs}
            expected = replay(p,data,p.total_words,ordinary,recomputation=False)
            seen = set()
            for ops in (tuple(recursive_trace(p)),tuple(recursive_trace(p,reverse=True)),ordinary):
                measured = replay(p,data,p.total_words,ops,recomputation=ops is not ordinary)
                self.assertEqual(measured.outputs,expected.outputs)
                if ops is not ordinary:
                    self.assertGreater(measured.updates,p.work)
                for x in (measured.peak+1,2*measured.peak,3*measured.peak,3*measured.peak+1,measured.traffic+p.work+measured.peak):
                    work,phases,classes,marks = recursive_phase_evidence(p,ops,measured.peak,x,proof)
                    seen.update(classes)
                    self.assertEqual(work,p.work)
                    self.assertEqual(marks,sum(p.tensors[n].size for n in p.intermediates))
                    bound = proof.finite_bound(measured.peak,budget=x)
                    self.assertLessEqual(bound.full_phases,phases)
                    self.assertLessEqual(bound.value,measured.traffic)
                self.assertLessEqual(proof.finite_bound(measured.peak).value,measured.traffic)
            self.assertEqual(seen,{(c.statement,c.local) for c in proof.classes})
            self.assertTrue(proof.scope.covers(frozenset(p.intermediates)))

    def test_subgroup_counts_with_imports_and_exports(self):
        chain = three_mm(2,3,2,3,2)
        _, fanout, _ = forest_controls()
        for p, members in ((chain, ("Y","C")), (fanout, ("X","C")), (chain, ("C",))):
            strict = analyze_joint_products(p, statements=members)
            for expand in (True,False):
                proof = analyze_recursive_supply(p, statements=members, expand_imports=expand)
                group = proof.base.group
                protected = proof.scope.made_once
                self.assertEqual(proof.support, group.supply_support() if expand else group)
                self.assertEqual(strict.scope.made_once, group.intermediates)
                trace = tuple(recursive_trace(p, protected=protected))
                run = replay(p,None,p.total_words,trace,
                             recomputation={n:n not in protected for n in p.intermediates})
                for budget in (run.peak+1,2*run.peak,3*run.peak,run.traffic+p.work+run.peak):
                    work,phases,_,marks = recursive_phase_evidence(p,trace,run.peak,budget,proof)
                    self.assertEqual(work,group.work)
                    self.assertEqual(marks,sum(p.tensors[n].size for n in (*group.produced_intermediates,*protected)))
                    bound = proof.finite_bound(run.peak,budget=budget)
                    self.assertEqual(bound.compulsory,p.compulsory)
                    self.assertEqual(bound.lineage_marks,group.produced_intermediates)
                    self.assertLessEqual(bound.full_phases,phases)
                    self.assertLessEqual(bound.value,run.traffic)
                self.assertLessEqual(proof.finite_bound(run.peak).value,run.traffic)
            ordinary = tuple(emit_moves_for_grouped_updates(p, [(pt,) for n in p.statements for pt in p.points(n)]))
            run = replay(p,None,p.total_words,ordinary,recomputation=False)
            self.assertLessEqual(strict.finite_bound(run.peak).value,run.traffic)

    def test_import_support_refuses_nonproducts_and_cycles(self):
        p = three_mm(2,2,2,2,2)
        _, y, c = p.statements.values()
        nonproduct = Program(dict(p.extents,z=1), (
            Statement(Access("A","ikz"),Access("B","ik"),Access("X","ik"),"z"),
            y,c),p.outputs)
        cyclic = Program(p.extents, (p.statement("X"),
            Statement(Access("X","ik"),Access("A","kl"),Access("Y","il"),"k"), c),p.outputs)
        for declaration,reason in ((nonproduct,"not a fresh"),(cyclic,"forest")):
            with self.assertRaisesRegex(ValueError,reason):
                analyze_recursive_supply(declaration,statements=("Y","C"))
            conditional = analyze_recursive_supply(declaration,statements=("Y","C"),expand_imports=False)
            self.assertEqual(conditional.scope.made_once,("X",))
            self.assertFalse(conditional.scope.covers(frozenset({"X"})))
            trace = tuple(recursive_trace(declaration,protected=("X",)))
            run = replay(declaration,None,declaration.total_words,trace,recomputation={"X":False,"Y":True})
            self.assertLessEqual(conditional.finite_bound(run.peak).value,run.traffic)

    def test_forest_base_shared_input_and_refuse_incidence_cycles(self):
        p = Program(dict(i=2,j=2,k=2,l=2,m=2), (
            Statement(Access("A","ij"),Access("B","jk"),Access("X","ik"),"j"),
            Statement(Access("A","ij"),Access("D","jl"),Access("Y","il"),"j"),
            Statement(Access("A","ij"),Access("E","jm"),Access("Z","im"),"j")), ("X","Y","Z"))
        q = analyze_recursive_supply(p)
        self.assertEqual(q.base.shared,("A",))
        self.assertEqual(q.classes,())
        # The common cap must cover arbitrary projections, including
        # phase sets containing points from all three users of A.
        points = tuple(pt for n in p.statements for pt in tuple(p.points(n))[:4])
        for size in range(1,len(points)+1):
            for chosen in combinations(points,size):
                union = {w for pt in chosen for w in p.words(pt)}
                self.assertLessEqual(27*size**2,len(union)**3)
        # Reusing A and B simultaneously connects the same component twice.
        cyclic = Program(p.extents,(*p.statements.values(),
            Statement(Access("A","ij"),Access("B","jk"),Access("C","ik"),"j")),("X","Y","Z","C"))
        with self.assertRaisesRegex(ValueError,"forest"):
            analyze_recursive_supply(cyclic)

    def test_mixed_rank_and_batched_outer_product_phase_audit(self):
        from deinsum import declare_einsum
        declarations = (
            declare_einsum("abuv,uvcd,cdef->abef",dict(a=2,b=2,u=2,v=3,c=2,d=2,e=2,f=2)).program,
            declare_einsum("ijk,ja,ka,al->il",dict(i=2,j=2,k=2,a=2,l=2),
                           path=((1,2),(0,2),(1,0))).program,
        )
        for p in declarations:
            proof = analyze_recursive_supply(p)
            shallow = analyze_joint_supply(p) if len(p.statements)==2 else None
            if shallow is not None:
                self.assertEqual(proof.availability[0].depth_symbols,("u","v"))
                self.assertEqual(proof.availability[0].expansion.terms[0][1],Fraction(1,6))
                self.assertEqual(shallow.classes[1].specialize(shallow.values).floor(24),6)
                self.assertIsNotNone(proof.bulk_term)
            else:
                self.assertEqual(proof.base.bundles[0],("j","k","","a"))
                self.assertIsNone(proof.bulk_term)
            for ops,repeats in ((tuple(recursive_trace(p)),True),
                                (tuple(emit_moves_for_grouped_updates(p,[(pt,) for n in p.statements for pt in p.points(n)])),False)):
                run = replay(p,None,p.total_words,ops,recomputation=repeats)
                for x in (run.peak+1,2*run.peak,3*run.peak):
                    work,phases,_,marks = recursive_phase_evidence(p,ops,run.peak,x,proof)
                    self.assertEqual(work,p.work)
                    bound=proof.finite_bound(run.peak,budget=x)
                    self.assertLessEqual(bound.full_phases,phases)
                    self.assertLessEqual(bound.value,run.traffic)
                self.assertLessEqual(proof.finite_bound(run.peak).value,run.traffic)

    def test_refuse_other_graphs_and_forged_certificate(self):
        # Reduction axis j appears in only one access, so half weights do not cover it.
        p = Program(dict(i=2,j=2),(Statement(Access("A","ij"),Access("B","i"),Access("C","i"),"j"),),("C",))
        with self.assertRaisesRegex(ValueError,"not a fresh"):
            analyze_joint_products(p)
        q = analyze_joint_products(two_mm(3,4,5,6))
        with self.assertRaisesRegex(ValueError,"disagrees"):
            replace(q,shared=()).finite_bound(8)
