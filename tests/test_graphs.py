"""Check graph incidence and value flow, independently of figure layout."""

import unittest

from deinsum import (
    Access, AccessEdge, Dependency, Point, Program, Statement, Word, candidate_groups, dependency_excerpt,
    each_intermediate_feeds_one_consumer, fusion, gemm, mttkrp, statement_group, symbolic_graph, three_mm,
)


def output(i, j, k):
    """Identify a GEMM update in the declared output's domain."""
    return Point("C", (i, j, k))


class SymbolicGraphTests(unittest.TestCase):
    def test_edges_carry_their_accesses_and_accumulators_self_edges(self):
        graph = symbolic_graph(fusion(2, 3, 5))
        self.assertEqual(graph.edges, (
            AccessEdge("T", Access("T", "ijk"), "h"), AccessEdge("v", Access("v", "k"), "h"), AccessEdge("h", Access("h", "ij"), "h"),
            AccessEdge("h", Access("h", "ij"), "y"), AccessEdge("w", Access("w", "j"), "y"), AccessEdge("y", Access("y", "i"), "y"),
        ))
        self.assertEqual([graph.consumers(t) for t in ("T", "v", "h", "w", "y")], [("h",), ("h",), ("y",), ("y",), ()])
        square = Statement(Access("a", ""), Access("a", ""), Access("x", ""), "")
        self.assertEqual(symbolic_graph(Program({}, [square], ("x",))).consumers("a"), ("x",))  # Two operand slots, one consumer.

    def test_a_statement_of_any_number_of_operands_has_an_edge_per_reading_component(self):
        # y[i] = Σⱼ t[i,j]·x[j]·x[j]: one edge per operand, two of them to the same tensor, and the accumulator's
        # self-edge. The assignment x[j] = a[j]·b[j] with a function reads no accumulator and gets no self-edge.
        maker = Statement(output=Access("x", "j"), operands=(Access("a", "j"), Access("b", "j")), reduction="", function=lambda p, q: p * q)
        consumer = Statement(output=Access("y", "i"), operands=(Access("t", "ij"), Access("x", "j"), Access("x", "j")), reduction="j")
        graph = symbolic_graph(Program({"i": 2, "j": 2}, [maker, consumer], ("y",)))
        self.assertEqual([(edge.source, edge.target) for edge in graph.edges], [("a", "x"), ("b", "x"), ("t", "y"), ("x", "y"), ("x", "y"), ("y", "y")])
        self.assertEqual(graph.consumers("x"), ("y",))


class CandidateGroupTests(unittest.TestCase):
    def test_candidate_groups_are_each_statement_and_each_connected_set_of_them(self):
        # Each statement alone in declaration order, then each larger connected set by size: two statements are joined when
        # the later one reads a tensor the earlier one writes.
        self.assertEqual(candidate_groups(gemm(2, 2, 2)), (("C",),))
        self.assertEqual(candidate_groups(fusion(2, 2, 2)), (("h",), ("y",), ("h", "y")))
        self.assertEqual(candidate_groups(mttkrp(2, 2, 2, 2)), (("x",), ("u",), ("x", "u")))
        chain = Program({"i": 2, "j": 2, "k": 2}, [
            Statement(Access("A", "ij"), Access("B", "jk"), Access("C", "ik"), "j"),
            Statement(Access("C", "ik"), Access("D", "ik"), Access("E", "ik"), ""),
            Statement(Access("E", "ik"), Access("F", "k"), Access("G", "i"), "k"),
        ], ("G",))
        self.assertEqual(candidate_groups(chain), (("C",), ("E",), ("G",), ("C", "E"), ("E", "G"), ("C", "E", "G")))
        # Two producers of one consumer join only through it; two statements that share nothing form no group together.
        fan_in = Program({"i": 2, "j": 2, "k": 2}, [
            Statement(Access("A", "ij"), Access("B", "jk"), Access("C", "ik"), "j"),
            Statement(Access("P", "ik"), Access("Q", "ik"), Access("R", "ik"), ""),
            Statement(Access("C", "ik"), Access("R", "ik"), Access("S", "i"), "k"),
        ], ("S",))
        self.assertEqual(candidate_groups(fan_in), (("C",), ("R",), ("S",), ("C", "S"), ("R", "S"), ("C", "R", "S")))
        apart = Program({"i": 2}, [
            Statement(Access("a", "i"), Access("b", "i"), Access("x", "i"), ""),
            Statement(Access("c", "i"), Access("d", "i"), Access("y", "i"), ""),
        ], ("x", "y"))
        self.assertEqual(candidate_groups(apart), (("x",), ("y",)))


    def test_statement_group_preserves_global_storage_roles_and_support(self):
        p = three_mm(2,3,4,5,6)
        group = statement_group(p, ("C","Y"))
        self.assertIs(group.program,p)
        self.assertEqual(group.statements,("Y","C"))
        self.assertEqual(group.imports,("X",))
        self.assertEqual(group.final_outputs,("C",))
        self.assertEqual(group.intermediates,("X","Y"))
        self.assertEqual(group.produced_intermediates,("Y",))
        self.assertEqual(group.immutable_inputs,("D","E"))
        self.assertEqual(group.work,2*4*5+2*5*6)
        self.assertEqual(group.supply_support().statements,("X","Y","C"))
        # An exported value is still an intermediate, even when one
        # reader is counted and another is outside the group.
        fanout = Program(dict(p.extents,n=2), (*p.statements.values(),
                         Statement(Access("Y","il"),Access("F","ln"),Access("Z","in"),"l")), ("C","Z"))
        group = statement_group(fanout,("Y","C"))
        self.assertEqual(group.exports,("Y",))
        self.assertEqual(group.outgoing,(AccessEdge("Y",Access("Y","il"),"Z"),))
        self.assertEqual(group.final_outputs,("C",))
        self.assertIn("Y",group.produced_intermediates)
        for invalid in ((),("Y","Y"),("not_declared",)):
            with self.assertRaisesRegex(ValueError,"distinct declared statements"):
                statement_group(p,invalid)


class IndexedGraphTests(unittest.TestCase):
    def test_complete_cube_and_longer_hyperedge(self):
        program = gemm(2, 2, 2)
        groups = program.address_groups(program.points("C"))
        self.assertEqual(len(groups), 12)
        self.assertTrue(all(len(vertices) == 2 for vertices in groups.values()))
        all_members = {p for members in groups.values() for p in members}
        self.assertEqual(all_members, set(program.points("C")))
        self.assertEqual(len({frozenset(group) for group in groups.values()}), 12)
        self.assertEqual(groups[Word("B", (1, 0))], {output(0, 0, 1), output(1, 0, 1)})
        wide = gemm(2, 8, 2)
        longer = wide.address_groups(wide.points("C"))
        self.assertEqual(longer[Word("A", (1, 1))], {output(1, j, 1) for j in range(8)})

    def test_relabeling_preserves_incidence(self):
        normal = gemm(2, 3, 5)
        plain = normal.address_groups(normal.points("C"))
        self.assertEqual([sum(w.array == name for w in plain) for name in ("A", "B", "C")], [10, 15, 6])
        target = output(1, 2, 4)
        self.assertEqual(normal.words(target), (Word("A", (1, 4)), Word("B", (4, 2)), Word("C", (1, 2))))
        program = gemm(2, 3, 5, right=Access("T", "jk"))
        expected = {}
        for word, vertices in plain.items():
            label = Word("T", word.indices[::-1]) if word.array == "B" else word
            expected[label] = vertices
        self.assertEqual(program.address_groups(program.points("C")), expected)
        operand = Word("T", (2, 4))
        self.assertIn(Dependency(operand, target, operand), dependency_excerpt(program, [target]).edges)

    def test_a_word_read_by_several_updates_fails_the_premise_of_the_threshold_theorem(self):
        unread = Program(
            {"j": 2},
            [Statement(Access("v", "j"), Access("w", "j"), Access("x", "j"), ""),
             Statement(Access("a", "j"), Access("b", "j"), Access("q", "j"), "")],
            outputs=("q",),
        )
        for program, expected in [
            (gemm(2, 2, 2), True),  # No intermediate.
            (fusion(2, 3, 5), True),  # Each h[i,j] is read by one update of y.
            (unread, True),  # An intermediate that nothing reads.
            (mttkrp(2, 3, 4, 5), False),  # Each x[j,k,l] is read by one update per row i.
        ]:
            with self.subTest(outputs=program.outputs):
                self.assertEqual(each_intermediate_feeds_one_consumer(program), expected)

    def test_a_consumer_of_three_operands_reads_an_intermediate_once_per_word_or_once_per_row(self):
        # Two operand slots reading the same intermediate at one point still name one consumer update when every
        # varying axis of the consumer is fixed by the read; a read that leaves the consumer's row free names several.
        fixed = Program({"i": 2, "j": 2}, [
            Statement(Access("a", "i"), Access("b", "j"), Access("x", "ij"), ""),
            Statement(output=Access("y", "ij"), operands=(Access("t", "ij"), Access("x", "ij"), Access("x", "ij")), reduction=""),
        ], ("y",))
        free = Program({"i": 2, "j": 2}, [
            Statement(Access("a", "j"), Access("b", "j"), Access("x", "j"), ""),
            Statement(output=Access("y", "i"), operands=(Access("t", "ij"), Access("x", "j"), Access("x", "j")), reduction="j"),
        ], ("y",))
        self.assertEqual([each_intermediate_feeds_one_consumer(p) for p in (fixed, free)], [True, False])

    def test_excerpt_distinguishes_fanout_from_value_flow(self):
        first, independent, next_k = output(0, 0, 0), output(0, 1, 0), output(0, 0, 1)
        view = dependency_excerpt(gemm(2, 2, 2), [first, independent, next_k])
        self.assertEqual(view.updates, {first, independent, next_k})
        a, c = Word("A", (0, 0)), Word("C", (0, 0))
        self.assertEqual({e.consumer for e in view.edges if e.source == a}, {first, independent})
        self.assertIn(Dependency(c, first, c), view.edges)  # Initial zero.
        self.assertEqual(
            {e for e in view.edges if isinstance(e.source, Point)},
            {Dependency(first, next_k, c),
             Dependency(independent, output(0, 1, 1), Word("C", (0, 1)))},
        )

    def test_two_accesses_share_a_reader_only_if_they_select_the_same_update(self):
        maker = Statement(Access("a", "i"), Access("b", "j"), Access("x", "ij"), "")
        # A transposed read sends an off-diagonal word to a second point. Unit axes cannot distinguish points.
        for size, axes, expected in [(2, "ij", True), (2, "ji", False), (1, "ji", True)]:
            consumer = Statement(Access("x", "ij"), Access("x", axes), Access("y", ""), "ij")
            p = Program(dict(i=size, j=size), (maker, consumer), ("y",))
            with self.subTest(size=size, axes=axes):
                self.assertEqual(each_intermediate_feeds_one_consumer(p), expected)

    def test_a_shifted_read_finds_the_updates_that_select_the_address_through_either_offset(self):
        # I[i] = 2·a[i], then O[i] = I[i] + I[i+1] over i < 2 with I of shape (3,): the address I[1] is made at I's
        # point 1 and read at O's point 1 through I[i] and at O's point 0 through I[i+1], whose coordinate is the
        # address's less the offset. I[0] is read at O's point 0 alone. I[2] is read at O's point 1 and written by
        # no update, so I is declared updated in place and I[2] keeps its input value.
        maker = Statement(output=Access("I", "i"), operands=(Access("a", "i"),), reduction="", function=lambda x: 2 * x)
        tap = Statement(output=Access("O", "i"), operands=(Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="", function=lambda x, y: x + y)
        p = Program({"i": 2}, [maker, tap], ("O",), in_place=("I",), shapes={"I": (3,)})
        made = p.point("I", i=1)
        self.assertEqual({edge.consumer for edge in dependency_excerpt(p, [made]).edges if edge.source == made}, {Point("O", (1,)), Point("O", (0,))})
        self.assertEqual({edge.consumer for edge in dependency_excerpt(p, [p.point("I", i=0)]).edges if edge.source == p.point("I", i=0)}, {Point("O", (0,))})

    def test_a_ruled_reader_consumes_an_address_only_at_the_points_inside_its_domain(self):
        # x[j] = a[j], then s[i] = Σ_{j<=i} x[j]·b[j]: x[2] is read at s's points (i, 2) for i >= 2 alone, where the
        # bounding box of the ruled reader holds (0, 2) and (1, 2) too. A reader's next version in its own chain is
        # found through the chain's length, which the ruled domain fixes per address.
        maker = Statement(Access("a", "j"), Access("c", "j"), Access("x", "j"), "")
        reader = Statement(Access("x", "j"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i+1")})
        p = Program({"i": 4, "j": 4}, [maker, reader], ("s",))
        made = p.point("x", j=2)
        self.assertEqual({edge.consumer for edge in dependency_excerpt(p, [made]).edges if edge.source == made},
                         {Point("s", (i, 2)) for i in range(2, 4)})
        self.assertEqual({edge.consumer for edge in dependency_excerpt(p, [p.point("s", i=2, j=1)]).edges
                          if edge.source == p.point("s", i=2, j=1)}, {Point("s", (2, 2))})  # The next step of s[2]'s chain of three.

    def test_query_one_vertex_of_large_domain(self):
        program = gemm(10**6, 10**6, 10**6)
        point = output(7, 2, 1)
        view = dependency_excerpt(program, [point])
        self.assertEqual(len(view.edges), 4)
        c = Word("C", (7, 2))
        self.assertIn(Dependency(output(7, 2, 0), point, c), view.edges)
        self.assertIn(Dependency(point, output(7, 2, 2), c), view.edges)
        with self.assertRaisesRegex(ValueError, "out-of-domain"):
            dependency_excerpt(program, [output(-1, 2, 1)])

    def test_completed_product_feeds_every_row_without_a_row_to_row_dependency(self):
        program = mttkrp(3, 2, 4, 2)
        point = program.point("x", j=1, k=3, l=0)
        edges = dependency_excerpt(program, [point]).edges
        self.assertEqual({edge.consumer for edge in edges if edge.source == point},
                         {program.point("u", i=i, j=1, k=3, l=0) for i in range(3)})
