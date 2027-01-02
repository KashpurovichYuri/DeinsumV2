"""Check independently named writers against source loops and existing declarations."""

import unittest

from deinsum import (
    Access, OrderedProgram, Point, Statement, Version, Word, compile_versions,
    gemm, lu, right_looking_cholesky, three_tap_filter, two_mm,
)


def scaled_gemm(i=2,j=3,k=2,alpha=2,beta=3):
    """Declare scaling and multiply-accumulate as separate writers of C."""
    c = Access("C","ij")
    return OrderedProgram(dict(i=i,j=j,k=k),{
        "scale":Statement(output=c,operands=(c,),reduction="",function=lambda x:beta*x),
        "product":Statement(output=c,operands=(Access("A","ik"),Access("B","kj"),c),
                            reduction="k",function=lambda a,b,x:x+alpha*a*b),
    },inputs=("A","B","C"),outputs=("C",))


class OrderedVersionsTests(unittest.TestCase):
    def test_scaling_plus_product_preserves_physical_storage_and_edges(self):
        p = scaled_gemm()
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
