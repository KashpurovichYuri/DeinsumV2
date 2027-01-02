"""Check full source operators against independent finite numerical evidence."""

import unittest

from deinsum import (
    Point, analyze_ordered_projections, ordered_cholesky, replay_ordered,
    scaled_syrk, trace_ordered,
)
from papers.notes.syrk_affine_plane import scaled_counts, scaled_trace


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
