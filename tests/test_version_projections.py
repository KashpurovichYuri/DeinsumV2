"""Check final-version premises, disjoint roles and marked phase caps."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations
import unittest

from deinsum import (
    Access, Move, Point, PowerProduct, Program, Statement, SymbolicTerm, Polynomial, Word,
    analyze_projections, cholesky, emit_moves_for_grouped_updates, lu, replay,
    right_looking_cholesky, trace_in_statement_order, triangular_syrk,
)


def target(symbols, coefficient, root=1):
    """Construct an independent leading-term comparison with rational radical."""
    return SymbolicTerm(Polynomial.monomial(symbols),
                        PowerProduct(coefficient, root, (("S", F(-1,2)),)))


def charged_words(report, phase):
    """Count actual projected role-address unions in a small phase."""
    p = report.program
    name, = p.statements
    axes = p.axes[name]
    return sum(len({Word(report.roles[i].name, report.roles[i].coordinates(pt.indices, axes))
                    for i in group for pt in phase}) for group in report.groups)


class VersionProjectionTests(unittest.TestCase):
    def test_lu_disjoint_completed_factors_and_leading_coefficient(self):
        p = lu(8)
        r = analyze_projections(p)
        self.assertEqual(r.groups, ((0,), (1,), (2,)))
        self.assertEqual(r.artificial, 49)
        self.assertEqual(r.final_reads, r.roles[:2])
        c, = r.candidates
        self.assertTrue(c.term.leading.equivalent(target(("N",)*3,F(2,3))))
        self.assertEqual(c.budget_factor, 3)
        self.assertTrue(c.intensity.equivalent(PowerProduct(F(1,2),1,(("S",F(1,2)),))))
        # Rename storage and all loop axes, without referring to a kernel name.
        s = p.statement("A")
        rename = str.maketrans("ijkIJK", "xyzXYZ")
        q = Statement(output=Access("H","xy"),
                      operands=(Access("H","xy"),Access("H","xz"),Access("H","zy")),
                      reduction="z", function=s.function, order="zxy",
                      bounds={a.translate(rename): tuple(v.translate(rename) if isinstance(v,str) else v for v in bounds)
                              for a,bounds in s.bounds})
        renamed = Program(dict(x=8,y=8,z=8),(q,),("H",),in_place=("H",),
                          dimension_aliases=dict(x="N",y="N",z="N"))
        self.assertTrue(analyze_projections(renamed).candidates[0].term.equivalent(c.term))

    def test_cholesky_and_triangular_syrk_keep_shared_factors(self):
        for p, symbols, value in ((cholesky(8),("N",)*3,F(1,18)),
                                  (triangular_syrk(12,8),("M","N","N"),F(1,2))):
            r = analyze_projections(p)
            self.assertEqual(r.groups, ((0,1),(2,)))
            base,sym = r.candidates
            self.assertTrue(sym.term.leading.equivalent(target(symbols,value,2)))
            self.assertLess(sym.cap.radicand,base.cap.radicand)
            if r.roles[-1].name == "C":
                self.assertEqual(sym.work.evaluate(r.values), 12*8*7//2)
                self.assertEqual(r.artificial,0)
        self.assertTrue(analyze_projections(right_looking_cholesky(8)).candidates[0].term.leading.equivalent(target(("N",)*3,F(1,3))))

    def test_completed_premise_checked_on_sources_and_intermediate_version_refused(self):
        for p in (lu(5), cholesky(5), right_looking_cholesky(5)):
            r = analyze_projections(p)
            name, = p.statements
            for point in p.points(name):
                for access,src in zip(p.statement(name).operands,p.sources(point)):
                    if access in r.final_reads:
                        w = Word(access.name,access.coordinates(point.indices,p.axes[name]))
                        if isinstance(src,Point):
                            self.assertEqual(p.reduction_step(src)+1,p.chain_length(w))
                        else:
                            self.assertEqual(p.chain_length(w),0)
        s = Statement(output=Access("A","ij"),
                      operands=(Access("A","ij"),Access("A","ik"),Access("B","kj")),
                      function=lambda a,b,c:a-b*c, reduction="k",
                      bounds={"k":(0,"j+1")})
        p = Program(dict(i=4,j=4,k=4),(s,),("A",),in_place=("A",))
        with self.assertRaisesRegex(ValueError,"completed version"):
            analyze_projections(p)

    def test_cap_on_arbitrary_phase_subsets_including_strict_half(self):
        for p in (lu(4),cholesky(5),triangular_syrk(2,3)):
            r = analyze_projections(p)
            name, = p.statements
            points = tuple(p.points(name))[:10]
            for size in range(1,len(points)+1):
                for phase in combinations(points,size):
                    budget = charged_words(r,phase)
                    # Square the cap and compare integers, not rounded floats.
                    base = r.candidates[0].cap
                    self.assertLessEqual(size**base.root,base.raised({"X":budget})[0])
                    if len(r.candidates)>1:
                        strict = tuple(pt for pt in phase if pt.indices[p.axes[name].index("i")] > pt.indices[p.axes[name].index("j")])
                        sym = r.candidates[1].cap
                        self.assertLessEqual(len(strict)**sym.root,sym.raised({"X":budget})[0])

    def test_marked_budget_and_finite_bound_against_replay(self):
        for p in (lu(9),cholesky(10),triangular_syrk(5,8)):
            r = analyze_projections(p)
            name, = p.statements
            trace = tuple(emit_moves_for_grouped_updates(p,[(pt,) for pt in p.points(name)]))
            exact = replay(p,None,p.total_words,trace,recomputation=False)
            for capacity in (exact.peak,p.total_words):
                bound = r.finite_bound(capacity)
                self.assertLessEqual(bound.value,replay(p,None,capacity,trace,recomputation=False).traffic)
                budget = 3*capacity
                marks,phase,finals = 0,[],0
                for op in trace:
                    if isinstance(op,Move) and op.action in ("load","store"):
                        marks += 1
                    elif isinstance(op,Point):
                        phase.append(op)
                        w = p.words(op)[-1]
                        if r.artificial and p.reduction_step(op)+1==p.chain_length(w):
                            marks += 1
                            finals += 1
                    if marks == budget-capacity:
                        self.assertLessEqual(charged_words(r,phase),budget)
                        marks,phase=0,[]
                self.assertLessEqual(charged_words(r,phase),budget)
                self.assertEqual(finals,r.artificial)

    def test_disjoint_three_role_cap_is_false_for_a_shared_triangular_panel(self):
        p = cholesky(20)
        r = analyze_projections(p)
        # Eight rows, eight preceding reduction levels, strict output half.
        points = tuple(p.point("A",i=i,j=j,k=k) for i in range(9,17)
                       for j in range(9,i) for k in range(8))
        budget = charged_words(r,points)
        self.assertEqual((len(points),budget),(224,92))
        self.assertGreater(len(points)**2,F(budget**3,27))
        self.assertLessEqual(len(points)**2,F(2*budget**3,27))

    def test_shared_panel_is_a_legal_segment_with_no_transfers_or_finalizations(self):
        p = cholesky(20)
        r = analyze_projections(p)
        all_points = tuple(p.points("A"))
        prefix = tuple(q for q in all_points if q.indices[1] < 9)
        panel = tuple(q for q in all_points if 9 <= q.indices[1] < q.indices[0] < 17 and q.indices[2] < 8)
        excluded = set(prefix+panel)
        remainder = tuple(q for q in all_points if q not in excluded)
        words = tuple(sorted({w for q in panel for w in p.words(q)},key=lambda w:w.indices))
        dests = tuple(sorted({p.words(q)[-1] for q in panel},key=lambda w:w.indices))
        def one(q):
            touched = tuple(dict.fromkeys(p.words(q)))
            return [*(Move("load",w) for w in touched),q,Move("store",touched[0]),
                    *(Move("drop",w) for w in touched)]
        # The listed accumulator is the first operand as well as the destination.
        moves = [op for q in prefix for op in one(q)]
        moves += [*(Move("load",w) for w in words),*panel,*(Move("store",w) for w in dests),
                  *(Move("drop",w) for w in words)]
        moves += [op for q in remainder for op in one(q)]
        run = replay(p,None,92,moves,recomputation=False)
        self.assertEqual((len(panel),len(words),run.peak,run.updates),(224,92,92,p.work))
        self.assertTrue(all(p.reduction_step(q)+1 < p.chain_length(p.words(q)[-1]) for q in panel))
        # With X=S+1 a phase runs after the last load until the first store.
        self.assertGreater(len(panel)**2,F(93**3,27))
        self.assertLessEqual(r.finite_bound(92,budget=93).value,run.traffic)

    def test_tampered_certificate_refuses_finite_count(self):
        r = analyze_projections(lu(4))
        with self.assertRaisesRegex(ValueError,"disagrees"):
            replace(r,artificial=0).finite_bound(4)
