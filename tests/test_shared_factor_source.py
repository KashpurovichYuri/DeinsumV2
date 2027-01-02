"""Check full source operators against independent finite numerical evidence."""

import unittest

from deinsum import (
    Point, analyze_ordered_projections, ordered_cholesky, replay_ordered,
    analyze_vertex_terminal_roles, lift_physical_trace, replay_vertices,
    scaled_syrk, trace_ordered,
)
from papers.notes.syrk_affine_plane import scaled_counts, scaled_trace
from papers.notes.cholesky_panel_pairs import panel_pair_counts, panel_pair_trace


class SharedFactorSourceTests(unittest.TestCase):
    def test_scaled_syrk_affine_lines_and_exact_traffic(self):
        for q in (2,3,5):
            n,m=q*q,q*q
            p=scaled_syrk(m,n)
            a=[[((i*3+k)%7)-2 for k in range(m)] for i in range(n)]
            c=[[i-j for j in range(n)] for i in range(n)]
            expected=[[(-3*c[i][j]+2*sum(a[i][k]*a[j][k] for k in range(m)))
                       if j<=i else c[i][j] for j in range(n)] for i in range(n)]
            s,reads,writes=scaled_counts(q,m)
            run=replay_ordered(p,{"A":a,"C":c,"alpha":2,"beta":-3},s,scaled_trace(q,m))
            self.assertEqual(run.outputs["C"],expected)
            self.assertEqual((run.peak,run.reads,run.writes),(s,reads,writes))
            proof=analyze_ordered_projections(p,"product")
            self.assertEqual(str(proof.candidates[1].term.leading),"(1/2*M*N^2)*(2)^(1/2)*S^(-1/2)")
            self.assertLessEqual(proof.finite_bound(s,exact_compulsory=True).value,run.traffic)

    def test_cholesky_source_order_replays_same_fixed_versions(self):
        n=5
        p=ordered_cholesky(n)
        l=[[i+j+2 if j<=i else 0 for j in range(n)] for i in range(n)]
        a=[[sum(l[i][k]*l[j][k] for k in range(n)) for j in range(n)] for i in range(n)]
        def point(name,**coords):
            return Point(name,tuple(coords[x] for x in p.axes[name]))
        def left_looking():
            for i in range(n):
                for j in range(i):
                    for k in range(j):
                        yield point("update",i=i,j=j,k=k)
                    yield point("divide",i=i,k=j)
                for k in range(i):
                    yield point("update",i=i,j=i,k=k)
                yield point("sqrt",k=i)
        # The source's row-wise ordering is a legal interleaving of this graph.
        result=replay_ordered(p,{"A":a},4,trace_ordered(p,4,order=left_looking()))
        expected=[[l[i][j] if j<=i else a[i][j] for j in range(n)] for i in range(n)]
        self.assertEqual(result.outputs["A"],expected)
        self.assertEqual(result.updates,p.work)

    def test_cholesky_panel_pairs_complete_arithmetic_and_count(self):
        for n,q,b in ((9,2,2),(12,3,2),(18,4,2)):
            p=ordered_cholesky(n)
            l=[[i+j+2 if j<=i else 0 for j in range(n)] for i in range(n)]
            a=[[sum(l[i][k]*l[j][k] for k in range(n)) for j in range(n)] for i in range(n)]
            expected=[[l[i][j] if j<=i else a[i][j] for j in range(n)] for i in range(n)]
            s,reads,writes=panel_pair_counts(n,q,b)
            trace=tuple(panel_pair_trace(n,q,b))
            run=replay_ordered(p,{"A":a},s,trace)
            self.assertEqual(run.outputs["A"],expected)
            self.assertEqual(run.updates,p.work)
            self.assertLessEqual(run.peak,s)
            self.assertLessEqual(run.reads,reads)
            self.assertEqual(run.writes,writes)
            self.assertLessEqual(analyze_ordered_projections(p,"update").finite_bound(s).value,run.traffic)
            if q==2:
                run_v=replay_vertices(p,{"A":a},s+1,lift_physical_trace(p,trace))
                self.assertEqual(run_v.outputs["A"],expected)
                self.assertEqual(run_v.traffic,run.traffic)
                self.assertLessEqual(analyze_vertex_terminal_roles(p,"update").finite_bound(s+1).value,
                                     run_v.traffic)

    def test_cholesky_panel_pair_analytic_traffic_below_paper_leading_term(self):
        # Exact large-size upper bound, not a huge replay or a numerical
        # extrapolation. Square the positive inequality Q< N^3/(3 sqrt(S)).
        for q in (16,32):
            n=q**4
            s,reads,writes=panel_pair_counts(n,q,q*q)
            self.assertLess(9*(reads+writes)**2*s,n**6)
