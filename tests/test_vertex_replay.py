"""Verify the separate version-memory contract and causal occurrences."""

import unittest

from deinsum import (
    Point, Version, VertexMove, Word, lift_physical_trace, ordered_lu,
    replay_ordered, replay_vertices, scaled_gemm, trace_ordered,
)


class VertexReplayTests(unittest.TestCase):
    def test_saved_occurrence_not_last_execution_and_separate_slots(self):
        p = scaled_gemm(1,1,1,alpha=2,beta=3)
        c = Version(Word("C",(0,0)))
        a,b = (Version(Word(x,(0,0))) for x in ("A","B"))
        scale,update = Point("scale",(0,0)),Point("product",(0,0,0))
        prefix,final = Version(c.word,scale),Version(c.word,update)
        trace = (VertexMove("load",c),scale,VertexMove("store",prefix),
                 VertexMove("drop",prefix),scale,VertexMove("drop",prefix),
                 VertexMove("drop",c),VertexMove("load",prefix),
                 VertexMove("load",a),VertexMove("load",b),update,VertexMove("store",final))
        data = {"A":[[2]],"B":[[5]],"C":[[7]]}
        result = replay_vertices(p,data,4,trace)
        self.assertEqual((result.outputs,result.updates,result.peak),({"C":[[41]]},3,4))
        self.assertEqual(result.ancestry,frozenset({1,10}))
        with self.assertRaisesRegex(ValueError,"capacity"):
            replay_vertices(p,data,3,trace)
        with self.assertRaisesRegex(ValueError,"missing exact predecessor"):
            replay_vertices(p,data,4,(VertexMove("load",c),VertexMove("load",a),VertexMove("load",b),update))
        with self.assertRaisesRegex(ValueError,"unstored final"):
            replay_vertices(p,data,4,trace[:-1])

    def test_repeated_panel_vertex_and_lift_of_legal_physical_trace(self):
        p = ordered_lu(2)
        a,b,c,d = (Version(Word("A",ij)) for ij in ((0,0),(1,0),(0,1),(1,1)))
        divide,update = Point("divide",(0,1)),Point("update",(0,1,1))
        panel,final = Version(b.word,divide),Version(d.word,update)
        trace = (VertexMove("load",a),VertexMove("load",b),divide,VertexMove("store",panel),
                 VertexMove("drop",panel),divide,VertexMove("drop",a),VertexMove("drop",b),
                 VertexMove("load",c),VertexMove("load",d),update,VertexMove("store",final))
        data = {"A":[[2,5],[6,19]]}
        run = replay_vertices(p,data,4,trace)
        self.assertEqual((run.outputs,run.updates),({"A":[[2,5],[3,4]]},3))
        # Distinct final stores retain distinct actual panel occurrences.
        self.assertEqual(run.ancestry,frozenset({2,5,10}))
        physical = tuple(trace_ordered(p,3))
        strict = replay_ordered(p,data,3,physical)
        lifted = replay_vertices(p,data,4,lift_physical_trace(p,physical))
        self.assertEqual((lifted.outputs,lifted.traffic,lifted.updates),(strict.outputs,strict.traffic,strict.updates))
        self.assertLessEqual(lifted.peak,strict.peak+1)
