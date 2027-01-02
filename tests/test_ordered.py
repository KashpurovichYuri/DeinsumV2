"""Check independently named writers against source loops and existing declarations."""

import unittest

from deinsum import (
    Access, OrderedProgram, Point, Statement, Version, Word, compile_versions,
    gemm, lu, right_looking_cholesky, three_tap_filter, two_mm, scaled_gemm,
)


class OrderedVersionsTests(unittest.TestCase):
    def test_scaling_plus_product_preserves_physical_storage_and_edges(self):
        p = scaled_gemm(2,3,2,alpha=2,beta=3)
        ledger = compile_versions(p)
        self.assertEqual((p.work_of("scale"),p.work_of("product"),ledger.compulsory),(6,12,22))
        # Construct the expected versions from explicit loop coordinates, not the ledger.
        expected = {}
        for i in range(2):
            for j in range(3):
                c = Word("C",(i,j))
                first = Point("scale",(i,j))
                expected[first] = (Version(c),)
                for k in range(2):
                    point = Point("product",(i,j,k))
                    expected[point] = (Version(Word("A",(i,k))),Version(Word("B",(k,j))),
                                       Version(c,first if k==0 else Point("product",(i,j,k-1))))
        self.assertEqual({p:r.reads for p,r in ledger.records.items()},expected)
        group = ledger.group(("product",))
        self.assertEqual(group.work,12)
        self.assertEqual(group.imports,frozenset(Version(Word("C",(i,j)),Point("scale",(i,j)))
                                                   for i in range(2) for j in range(3)))
        scale = ledger.group(("scale",))
        self.assertEqual(scale.exports,group.imports)
        self.assertEqual(scale.final_outputs,frozenset())
        self.assertEqual(len(group.final_outputs),6)
        self.assertEqual(len(scale.initial_reads),6)
        self.assertEqual(set(p.shapes),{"A","B","C"})

    def test_existing_unique_writer_sources_are_unchanged(self):
        for p in (gemm(2,3,4),two_mm(2,3,4,5),lu(4),right_looking_cholesky(4),three_tap_filter(8)):
            with self.subTest(statements=tuple(p.statements)):
                ledger = compile_versions(OrderedProgram.from_program(p))
                self.assertEqual(ledger.compulsory,p.compulsory)
                self.assertEqual(tuple(ledger.records),tuple(q for name in p.statements for q in p.points(name)))
                for q,record in ledger.records.items():
                    # Legacy sources name a free zero by its destination word.
                    old_spelling = tuple((v.writer or v.word) if v is not None else record.output.word
                                         for v in record.reads)
                    self.assertEqual(old_spelling,p.sources(q))

    def test_uninitialized_read_not_treated_as_free_zero(self):
        c = Access("C","i")
        p = OrderedProgram({"i":2},{
            "read":Statement(output=Access("D","i"),operands=(c,),reduction="",function=lambda c:c),
            "make":Statement(output=c,operands=(Access("A","i"),),reduction="",function=lambda a:a),
        },inputs=("A",),outputs=("D",))
        with self.assertRaisesRegex(ValueError,"read before initialization"):
            compile_versions(p)
        # Fresh zero is allowed only at a true accumulator read.
        q = compile_versions(OrderedProgram.from_program(gemm(1,1,2)))
        self.assertIsNone(q.records[Point("C",(0,0,0))].reads[-1])
        self.assertEqual(q.records[Point("C",(0,0,1))].reads[-1],
                         Version(Word("C",(0,0)),Point("C",(0,0,0))))


class OrderedReplayTests(unittest.TestCase):
    def test_scaled_gemm_replays_without_boundary_spill_and_matches_numeric_loop(self):
        from deinsum import replay_ordered, trace_ordered
        p = scaled_gemm(2,3,2,alpha=2,beta=3)
        inputs = {"A":[[1,2],[3,4]],"B":[[1,3,5],[2,4,6]],"C":[[1,2,3],[4,5,6]]}
        expected = [[3*inputs["C"][i][j]+2*sum(inputs["A"][i][k]*inputs["B"][k][j] for k in range(2))
                     for j in range(3)] for i in range(2)]
        full = replay_ordered(p,inputs,16,trace_ordered(p,16))
        self.assertEqual(full.outputs,{"C":expected})
        self.assertEqual(full.traffic,compile_versions(p).compulsory)
        # Interleave scale with accumulation over each address, with no separate C buffer.
        order = [point for i in range(2) for j in range(3) for point in
                 (Point("scale",(i,j)),Point("product",(i,j,0)),Point("product",(i,j,1)))]
        trace = tuple(trace_ordered(p,3,order=order))
        actual = replay_ordered(p,inputs,3,trace)
        self.assertEqual(actual.outputs,full.outputs)
        self.assertEqual(actual.writes,6)
        self.assertEqual(actual.peak,3)

    def test_reject_war_waw_and_wrong_source(self):
        from deinsum import Move, replay_ordered
        c,a,d = Access("C","i"),Access("A","i"),Access("D","i")
        p = OrderedProgram({"i":1},{
            "observe":Statement(output=d,operands=(c,),reduction="",function=lambda x:x),
            "replace":Statement(output=c,operands=(a,),reduction="",function=lambda x:x),
        },inputs=("A","C"),outputs=("C","D"))
        with self.assertRaisesRegex(ValueError,"overwrite before earlier readers"):
            replay_ordered(p,None,3,(Move("load",Word("A",(0,))),Point("replace",(0,))))
        p = OrderedProgram({"i":1},{
            "first":Statement(output=c,operands=(a,),reduction="",function=lambda x:x),
            "second":Statement(output=c,operands=(a,),reduction="",function=lambda x:2*x),
            "observe":Statement(output=d,operands=(c,),reduction="",function=lambda x:x),
        },inputs=("A","C"),outputs=("C","D"))
        with self.assertRaisesRegex(ValueError,"out-of-order physical writer"):
            replay_ordered(p,None,3,(Move("load",Word("A",(0,))),Point("second",(0,))))
        with self.assertRaisesRegex(ValueError,"incorrect source version"):
            replay_ordered(p,None,3,(Move("load",Word("C",(0,))),Point("observe",(0,))))

    def test_fresh_zero_and_old_trace_replay_agree(self):
        from deinsum import replay, replay_ordered, trace_in_statement_order
        p = two_mm(2,2,2,2)
        q = OrderedProgram.from_program(p)
        data = {name:[[1,2],[3,4]] for name in p.inputs}
        trace = tuple(trace_in_statement_order(p))
        self.assertEqual(replay_ordered(q,data,p.total_words,trace),
                         replay(p,data,p.total_words,trace,recomputation=False))


class InterleavedFactorizationTests(unittest.TestCase):
    def test_lu_full_source_versions_work_and_exact_factors(self):
        from fractions import Fraction
        from deinsum import ordered_lu, replay_ordered, trace_ordered
        p = ordered_lu(4)
        ledger = compile_versions(p)
        self.assertEqual((p.work_of("divide"),p.work_of("update"),ledger.compulsory),(6,14,28))
        self.assertEqual(tuple(str(v) for v in p.symbolic_work().values()),("1/2*N^2 - 1/2*N","1/3*N^3 - 1/2*N^2 + 1/6*N"))
        # Explicit last-writer map from the paper's nested loops (no model queries).
        last = {(i,j):Version(Word("A",(i,j))) for i in range(4) for j in range(4)}
        expected = {}
        for k in range(4):
            for i in range(k+1,4):
                point = Point("divide",(k,i))
                expected[point] = (last[i,k],last[k,k])
                last[i,k] = Version(Word("A",(i,k)),point)
            for i in range(k+1,4):
                for j in range(k+1,4):
                    point = Point("update",(k,i,j))
                    expected[point] = (last[i,j],last[i,k],last[k,j])
                    last[i,j] = Version(Word("A",(i,j)),point)
        self.assertEqual(tuple(ledger.records),tuple(expected))
        self.assertEqual({q:r.reads for q,r in ledger.records.items()},expected)
        # Build nonsingular A from independent factors, then demand reconstruction.
        L = [[1,0,0,0],[2,1,0,0],[-1,3,1,0],[4,0,2,1]]
        U = [[2,3,1,-1],[0,3,5,2],[0,0,4,1],[0,0,0,5]]
        a = [[sum(L[i][k]*U[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        packed = [[Fraction(L[i][j] if i>j else U[i][j]) for j in range(4)] for i in range(4)]
        for s in (3,16):
            run = replay_ordered(p,{"A":a},s,trace_ordered(p,s))
            self.assertEqual(run.outputs,{"A":packed})
            self.assertLessEqual(ledger.compulsory,run.traffic)
        self.assertEqual(run.traffic,ledger.compulsory)

    def test_cholesky_lower_only_diagonal_and_final_factor_versions(self):
        from deinsum import ordered_cholesky, replay_ordered, trace_ordered
        p = ordered_cholesky(4)
        ledger = compile_versions(p)
        self.assertEqual(tuple(p.work_of(n) for n in p.statements),(4,6,10))
        self.assertEqual(tuple(str(v) for v in p.symbolic_work().values()),("N","1/2*N^2 - 1/2*N","1/6*N^3 - 1/6*N"))
        self.assertEqual(ledger.compulsory,20)
        L = [[2,0,0,0],[1,3,0,0],[-1,2,4,0],[2,1,3,5]]
        a = [[sum(L[i][k]*L[j][k] for k in range(4)) for j in range(4)] for i in range(4)]
        expected = [[L[i][j] if i>=j else a[i][j] for j in range(4)] for i in range(4)]
        for point,r in ledger.records.items():
            if point.statement=="divide":
                k,i = point.indices
                self.assertEqual(r.reads[1],Version(Word("A",(k,k)),Point("sqrt",(k,))))
            elif point.statement=="update":
                k,i,j = point.indices
                self.assertEqual(r.reads[1:],(Version(Word("A",(i,k)),Point("divide",(k,i))),
                                              Version(Word("A",(j,k)),Point("divide",(k,j)))))
        for s in (3,16):
            run = replay_ordered(p,{"A":a},s,trace_ordered(p,s))
            self.assertEqual(run.outputs,{"A":expected})
            self.assertLessEqual(ledger.compulsory,run.traffic)
        self.assertEqual(run.traffic,ledger.compulsory)
