"""Check the chain controls and RI-TK against plain loops, hand counts, their records and certified bounds."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest

from deinsum import (
    Access, BoxOrder, BoxSequence, Candidate, ImageSize, Infeasible, Miss, Move, Point, Program, Replay, Word, analyze_io, cholesky, deinsum_chain,
    example_one, fixed_tap_filter, gemm, lu, polybench_three_mm, replay, ri_tk, right_looking_cholesky, short_inner, st1, symbolic_graph, symmetrized_product, symm, syrk,
    three_mm, three_tap_filter, trace_in_statement_order, triangular_sum, triangular_syrk, trmm, two_mm, uneven_split,
)
from tests.declarations import entries, triangular_product

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
OBSERVED = ROOT / "repro" / "upstream-soap" / "observed"  # The pinned reproduction's records, one directory per control.


def path(program):
    """Spell each statement as the einsum of its two operands' index sets and its result's, as declared."""
    return tuple(f"{s.left.axes},{s.right.axes}->{s.output.axes}" for s in program.statements.values())


def contraction(einsum):
    """Reduce an einsum string to its contraction: its operands' index sets, unordered, and its result's."""
    operands, result = einsum.split("->")
    return frozenset(map(frozenset, operands.split(","))), frozenset(result)


def recorded_path(control):
    """Read the path the pinned reproduction's record chose for a control, as its einsum strings."""
    lines = (OBSERVED / f"{control}-open" / "summary.md").read_text().splitlines()
    chosen = next(line for line in lines if line.startswith("- path upstream chose: "))
    return tuple(chosen.split("`")[1].split(" -> "))


def matmul(left, right):
    """Multiply two matrices by plain nested loops over rows, columns and the summed index, each sum starting at zero."""
    out = [[0] * len(right[0]) for _ in left]
    for a, b, c in product(range(len(left)), range(len(right[0])), range(len(right))):
        out[a][b] += left[a][c] * right[c][b]
    return out


def two_mm_reference(i, j, k, l):
    """Compute the three inputs and both products of 2MM by plain nested loops."""
    A, B, D = entries((i, j), 1), entries((j, k), 2), entries((k, l), 3)
    return {"A": A, "B": B, "D": D}, {"C": matmul(matmul(A, B), D)}


class TwoMMTests(unittest.TestCase):
    def test_two_mm_declares_x_as_the_only_intermediate_and_c_as_the_only_output(self):
        p = two_mm(2, 3, 5, 7)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("A", "B", "D"), ("X",), ("C",)))
        self.assertEqual((p.tensors["X"].shape, p.tensors["C"].shape), ((2, 5), (2, 7)))
        self.assertEqual((p.work_of("X"), p.work_of("C")), (2 * 5 * 3, 2 * 7 * 5))
        # The floor is inputs plus outputs: A 6, B 15 and D 35 read once, C 14 stored once.
        self.assertEqual(p.compulsory, 6 + 15 + 35 + 14)

    def test_statement_order_replays_two_mm_and_moves_what_the_emitter_holds(self):
        p = two_mm(2, 3, 5, 7)
        inputs, outputs = two_mm_reference(2, 3, 5, 7)
        # Default call, one group: each word stays resident from its first to its last touch, so X (last read
        # at (i, l=6, k)) is never stored and the traffic at total_words is the compulsory floor: A 6, B 15 and
        # D 35 read once, C 14 stored once. updates is the prescribed work, X's 2·5·3 and C's 2·7·5. X's statement
        # holds at most 22 words (at (1, 0, 0): A[1,0] 1, every B 15, X[0,*] with X[1,0] 6). The peak is first
        # reached at C's (0, 6, 0), the last l of the first row at its first k: every X 10, D[k<5,l<6] 30 with
        # D[0,6] 1, and C[0,6] 1.
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=56, writes=14, peak=42, updates=100))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements, one group per statement: X is stored at its last j and loaded back at its
        # first l, so the traffic is the floor plus X's store and reload, twice its ten words; no input is read
        # again. X's group holds at most 17 (at (0, 4, 0): A[0,*] 3, B[j<3,k<4] 12 with B[0,4] 1, X[0,4] 1). The
        # peak is first reached at C's (0, 6, 0): X[0,*] 5, D[k<5,l<6] 30 with D[0,6] 1, and C[0,6] 1; C's
        # (1, 0, k) holds as many, X[1,0..k] against every D but D[k'<k,0].
        released = replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True))
        self.assertEqual(released, Replay(outputs, reads=66, writes=24, peak=37, updates=100))
        self.assertEqual(released.traffic, p.compulsory + 2 * p.tensors["X"].size)
        # Without values the same moves are counted.
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 56, 14, 42, 100))


def three_mm_reference(i, j, k, l, m):
    """Compute the four inputs and the three products of 3MM by plain nested loops."""
    A, B, D, E = entries((i, j), 1), entries((j, k), 2), entries((k, l), 3), entries((l, m), 4)
    return {"A": A, "B": B, "D": D, "E": E}, {"C": matmul(matmul(matmul(A, B), D), E)}


class ThreeMMTests(unittest.TestCase):
    def test_three_mm_declares_a_chain_of_three_products_with_c_the_only_output(self):
        p = three_mm(2, 3, 4, 5, 7)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("A", "B", "D", "E"), ("X", "Y"), ("C",)))
        self.assertEqual([p.tensors[name].shape for name in ("X", "Y", "C")], [(2, 4), (2, 5), (2, 7)])
        self.assertEqual([p.work_of(name) for name in "XYC"], [2 * 4 * 3, 2 * 5 * 4, 2 * 7 * 5])
        # The floor is inputs plus outputs: A 6, B 12, D 20 and E 35 read once, C 14 stored once.
        self.assertEqual(p.compulsory, 6 + 12 + 20 + 35 + 14)

    def test_polybench_three_mm_has_two_independent_producers_and_replays(self):
        p = polybench_three_mm(2, 3, 2, 4, 3)
        A, B, D, E = entries((2, 3), 1), entries((3, 2), 2), entries((2, 4), 3), entries((4, 3), 4)
        self.assertEqual([p.work_of(name) for name in "XYC"], [12, 24, 12])
        self.assertEqual(three_mm(2, 3, 2, 4, 3).work, 52)
        self.assertEqual(p.sources(p.point("C", i=1, m=2, k=1))[:2],
                         (p.point("X", i=1, k=1, j=2), p.point("Y", k=1, m=2, l=3)))
        expected = {"C": matmul(matmul(A, B), matmul(D, E))}
        run = replay(p, dict(A=A, B=B, D=D, E=E), p.total_words, trace_in_statement_order(p))
        self.assertEqual(run, Replay(expected, reads=32, writes=6, peak=21, updates=48))

    def test_statement_order_replays_three_mm_and_moves_what_the_emitter_holds(self):
        p = three_mm(2, 3, 4, 5, 7)
        inputs, outputs = three_mm_reference(2, 3, 4, 5, 7)
        # Default call, one group: X and Y are never stored, so the traffic at total_words is the compulsory
        # floor: A 6, B 12, D 20 and E 35 read once, C 14 stored once. updates is the prescribed work, 24 + 40
        # + 70. X's statement holds at most 18 words (at (1, 0, 0): A 1, B 12, X 5) and Y's 30 (first at its
        # (0, 4, 0): X 8, D[k<4,l<4] 16 with D[0,4] 1, Y[0,*] 5; at its (1, 0, 0): X[1,*] 4, D 20, Y 6). The peak
        # is first reached at C's (0, 6, 0), the last m of the first row at its first l: every Y 10, E[l<5,m<6]
        # 30 with E[0,6] 1, and C[0,6] 1; C's (0, 6, l) holds as many, Y[0,l..4] with Y[1,*] 10 - l against
        # E[l<6,m<6] 30 with E[0..l,6] l + 1.
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=73, writes=14, peak=42, updates=134))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements: X is stored at its last j and Y at its last k, each loaded back at its
        # first l or m, so the traffic is the floor plus twice X's 8 and Y's 10 words. X's group holds at most
        # 14 (at (0, 3, 0): A[0,*] 3, B 10, X[0,3] 1) and Y's 22 (at (0, 4, 0): D 17, X[0,*] 4, Y[0,4] 1). The
        # peak is first reached at C's (0, 6, 0): Y[0,*] 5, E[l<5,m<6] 30 with E[0,6] 1, and C[0,6] 1; C's
        # (1, 0, l) holds as many, Y[1,0..l] against every E but E[l'<l,0].
        released = replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True))
        self.assertEqual(released, Replay(outputs, reads=91, writes=32, peak=37, updates=134))
        self.assertEqual(released.traffic, p.compulsory + 2 * (p.tensors["X"].size + p.tensors["Y"].size))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 73, 14, 42, 134))


def deinsum_chain_reference(i, j, k, a, l):
    """Compute the §II chain's four inputs and its three results by plain nested loops."""
    J, K, T, L = entries((j, a), 1), entries((k, a), 2), entries((i, j, k), 3), entries((a, l), 4)
    X = [[[J[b][d] * K[c][d] for d in range(a)] for c in range(k)] for b in range(j)]
    Y = [[0] * a for _ in range(i)]
    for p, q, r, d in product(range(i), range(j), range(k), range(a)):
        Y[p][d] += T[p][q][r] * X[q][r][d]
    return {"J": J, "K": K, "T": T, "L": L}, {"Z": matmul(Y, L)}


class ChainTests(unittest.TestCase):
    def test_the_deinsum_chain_declares_the_outer_product_the_tensor_contraction_and_the_last_product(self):
        p = deinsum_chain(5, 3, 2, 7, 11)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("J", "K", "T", "L"), ("X", "Y"), ("Z",)))
        self.assertEqual([p.tensors[name].shape for name in ("X", "Y", "Z")], [(3, 2, 7), (5, 7), (5, 11)])
        self.assertEqual([p.work_of(name) for name in "XYZ"], [3 * 2 * 7, 5 * 3 * 2 * 7, 5 * 11 * 7])
        self.assertEqual([p.statements[name].reduction for name in "XYZ"], ["", "jk", "a"])
        # The floor is inputs plus outputs: J 21, K 14, T 30 and L 77 read once, Z 55 stored once.
        self.assertEqual(p.compulsory, 21 + 14 + 30 + 77 + 55)

    def test_statement_order_replays_the_deinsum_chain_and_moves_what_the_emitter_holds(self):
        p = deinsum_chain(5, 3, 2, 7, 11)
        inputs, outputs = deinsum_chain_reference(5, 3, 2, 7, 11)
        # Default call, one group: X and Y are never stored, so the traffic at total_words is the compulsory
        # floor: J 21, K 14, T 30 and L 77 read once, Z 55 stored once. updates is the prescribed work, 42 + 210
        # + 385. X's statement holds at most 44 words (J 1, K 2, X 41) and Y's 76 (T 6, X 42, Y 28). The peak is
        # first reached at Z's (0, 10, 0), the last l of the first row at its first a: every Y 35, L[a<7,l<10] 70
        # with L[0,10] 1, and Z[0,10] 1; Z's (0, 10, a) holds as many, Y[0,a..6] with Y[1..4,*] 35 - a against
        # L[0..a,10] a + 1.
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=142, writes=55, peak=107, updates=637))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements: X is stored as it is made and Y at its last (j,k), each loaded back once,
        # so the traffic is the floor plus twice X's 42 and Y's 35 words. X's group holds at most 4 (J 1, K 2,
        # one X) and Y's 49 (every X 42 with T 6 and one Y). The peak is first reached at the load of Y[1,6],
        # before Z's (1, 0, 6): Y[1,*] 7, every L 77 (each is read until row 4), and Z[1,0] 1; Z's (1, l, a) for
        # l < 10 holds as many.
        released = replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True))
        self.assertEqual(released, Replay(outputs, reads=219, writes=132, peak=85, updates=637))
        self.assertEqual(released.traffic, p.compulsory + 2 * (p.tensors["X"].size + p.tensors["Y"].size))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 142, 55, 107, 637))


def ri_tk_reference(i, m, s, p):
    """Compute RI-TK's two inputs and both results by plain nested loops, the second statement reading B through both operands."""
    C, X = entries((i, s), 1), entries((m, s, p), 2)
    B = [[[sum(C[a][d] * X[b][d][c] for d in range(s)) for c in range(p)] for b in range(m)] for a in range(i)]
    K = [[sum(B[a][b][c] * B[a][d][c] for a, c in product(range(i), range(p))) for d in range(m)]
         for b in range(m)]
    return {"C": C, "X": X}, {"K": K}


class RiTKTests(unittest.TestCase):
    def test_ri_tk_declares_b_as_the_intermediate_k_as_the_output_and_reads_b_through_both_operands(self):
        # The benchmark contract's K2 reads the same tensor through both operands, so the declaration's shape
        # agreement forces one extent on the two AO axes: m is the extent of both m and n, and B is 2 by 3 by 7.
        p = ri_tk(2, 3, 5, 7)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("C", "X"), ("B",), ("K",)))
        self.assertEqual([p.tensors[name].shape for name in "BK"], [(2, 3, 7), (3, 3)])
        self.assertEqual([p.work_of(name) for name in "BK"], [2 * 3 * 7 * 5, 3 * 3 * 2 * 7])
        # K reduces over p, the auxiliary index, before i, as the benchmark contract's K2 does.
        self.assertEqual([p.statements[name].reduction for name in "BK"], ["s", "pi"])
        self.assertEqual((p.loop_order("B"), p.loop_order("K")), ("mips", "mnpi"))
        # The floor is inputs plus outputs: C 10 and X 105 read once, K 9 stored once; B is made and read inside.
        self.assertEqual(p.compulsory, 10 + 105 + 9)
        # Each B[a,b,c] is read by K at (b, n, c, a) for every n and at (m, b, c, a) for every m: six operand slots
        # over five points, the diagonal point (b, b, c, a) reading it twice. B's own statement reads none of B.
        self.assertEqual((p.uses_of(Word("B", (1, 2, 6))), dict(p.readers_of(Word("B", (1, 2, 6))))), (6, {"K": 6}))
        self.assertEqual((p.words(p.point("K", m=1, n=1, p=6, i=0)), p.words(p.point("K", m=1, n=2, p=6, i=0))),
                         ((Word("B", (0, 1, 6)), Word("B", (0, 1, 6)), Word("K", (1, 1))), (Word("B", (0, 1, 6)), Word("B", (0, 2, 6)), Word("K", (1, 2)))))

    def test_statement_order_replays_ri_tk_and_moves_what_the_emitter_holds(self):
        # Default call, one group: B is never stored, so the traffic at total_words is the compulsory floor: C 10
        # and X 105 read once, K 9 stored once. updates is the prescribed work, B's 2·3·7·5 and K's 3·3·2·7.
        # B's statement in (m, i, p, s) order: each B[i,m,p] is created at s = 0 and, read later by K in the group,
        # stays, 14m + 7i + p + 1 of them at (m, i, p, s); each C[i,s] is loaded at (0, i, 0, s) and released at
        # (2, i, 6, s), all ten for m = 1; each X[m,s,p] is loaded at (m, 0, p, s) and released at (m, 1, p, s),
        # so at i = 0 the X words are those of a smaller p, all five, and of this p up to s, 5p + s + 1, and at
        # i = 1 those of a larger p and of this p from s on, 35 − 5p − s. The most is at (2, 0, 6, 0): B[·,·<2,·] 28
        # with B[0,2,·] 7, every C 10 and X[2,·,0..5] with X[2,0,6] 31, 76; it stays 76 to (2, 0, 6, 4), each step
        # loading one X and releasing one C, and (2, 1, 0, 0) ties with 36 B, C[1,·] 5 and X[2,·,·] 35. K's
        # statement reads B, all resident, and holds one K word from (m, n, 0, 0) to its store at (m, n, 6, 1): 43
        # throughout.
        p = ri_tk(2, 3, 5, 7)
        inputs, outputs = ri_tk_reference(2, 3, 5, 7)
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=115, writes=9, peak=76, updates=336))
        self.assertEqual(retained.traffic, p.compulsory)
        self.assertEqual((retained.resident_at_peak, retained.peak_at),
                          (tuple(Word("B", (a, b, c)) for a in range(2) for b in range(3) for c in range(7) if b < 2 or a == 0)
                           + tuple(Word("C", (a, s)) for a in range(2) for s in range(5))
                           + tuple(Word("X", (2, s, c)) for s in range(5) for c in range(7) if c < 6 or s == 0),
                           Point("B", (2, 0, 6, 0))))
        # Released between statements: B's group stores each B word at its last s and releases it, holding the one
        # being made, so its count is the C and X counts above plus one: 46, first reached at the load of X[1,4,6]
        # before (1, 0, 6, 4), with X[1,·,·] 35, every C 10 and B[0,1,6]; (1, 1, 0, 0) ties. K's group loads each
        # B[a,b,p] at its first touch (0, b, p, a) and holds it to its last (2, b, p, a): 14n + 2p + i + 1 B words
        # at (m, n, p, i) for m < 2, every 42 from (0, 2, 6, 1) until the drops at m = 2. Its peak is 43, first
        # reached at the load of B[1,2,6] before K's (0, 2, 6, 1), with K[0,2]. Reads: C 10 and X 105 in B's
        # group, then B 42 in K's, 157. Writes: B 42 and K 9. The traffic is the floor plus twice B's 42 words.
        released = replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True))
        self.assertEqual(released, Replay(outputs, reads=157, writes=51, peak=46, updates=336))
        self.assertEqual(released.traffic, p.compulsory + 2 * p.tensors["B"].size)
        self.assertEqual((released.resident_at_peak, released.peak_at),
                          ((Word("B", (0, 1, 6)),) + tuple(Word("C", (a, s)) for a in range(2) for s in range(5))
                           + tuple(Word("X", (1, s, c)) for s in range(5) for c in range(7)), Move("load", Word("X", (1, 4, 6)))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 115, 9, 76, 336))


def syrk_reference(m, n):
    """Compute SYRK's input and its symmetric product by plain nested loops."""
    A = entries((n, m), 1)
    C = [[sum(A[a][c] * A[b][c] for c in range(m)) for b in range(n)] for a in range(n)]
    return {"A": A}, {"C": C}


class SyrkTests(unittest.TestCase):
    def test_syrk_declares_c_ij_reduced_over_k_by_a_of_shape_n_by_m(self):
        p = syrk(5, 3)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("A",), (), ("C",)))
        self.assertEqual((p.tensors["A"].shape, p.tensors["C"].shape, p.work), ((3, 5), (3, 3), 3 * 3 * 5))
        # The floor is the one input plus the output: A 15 read once, C 9 stored once; there is no
        # intermediate, so the floor is also the capacity that admits every trace.
        self.assertEqual((p.compulsory, p.total_words), (15 + 9, 15 + 9))

    def test_statement_order_replays_syrk_and_moves_what_the_emitter_holds(self):
        p = syrk(5, 3)
        inputs, outputs = syrk_reference(5, 3)
        # One statement, so one group either way: A is read once and C stored once, the compulsory floor, with
        # no intermediate to store or reload; updates is the prescribed work, 3·3·5. In i,j,k order every A[j,k]
        # is loaded while i = 0, at its j, and stays until i = 2, and each C[i,j] is the only accumulator of its
        # (i,j). The peak is first reached at the load of A[2,4], before C's (0, 2, 4), the last k of the first
        # row: every A 15 and C[0,2] 1, C[0,0] and C[0,1] having been stored at k = 4 of their j.
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=15, writes=9, peak=16, updates=45))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements there is still one group: the same trace.
        released = replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True))
        self.assertEqual(released, retained)
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 15, 9, 16, 45))


def symm_reference(m, n):
    """Compute SYMM's symmetric input, its other input and their product by plain nested loops."""
    triangle = entries((m, m), 1)
    A = [[triangle[max(i, k)][min(i, k)] for k in range(m)] for i in range(m)]  # A[i,k] = A[k,i]: symmetric.
    B = entries((m, n), 2)
    return {"A": A, "B": B}, {"C": matmul(A, B)}


class SymmTests(unittest.TestCase):
    def test_symm_declares_the_dense_symmetric_product_as_one_gemm_shaped_statement_on_a_square_a(self):
        # C[i,j] = Σₖ A[i,k]·B[k,j], the positional two-operand product, with no function and no offsets: A is the square
        # symmetric operand, m by m, and B and C are m by n, so the statement makes the kernel's M²N multiply–accumulates,
        # M the extent of i and k and N that of j, 3·3·2 here. SOAP's Table 2 gives its leading term as 2M²N/√S. The
        # declaration reads every word of A: PolyBench's kernel reads only the lower triangle and scales C by β, which
        # are omitted here. The floor reads A 9 and B 6 and stores C 6; there is no intermediate, so the floor is also
        # the capacity that admits every trace. One edge per reading access and the accumulator's self-edge.
        p = symm(3, 2)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("A", "B"), (), ("C",)))
        self.assertEqual([p.tensors[name].shape for name in "ABC"], [(3, 3), (3, 2), (3, 2)])
        self.assertEqual((p.work, p.compulsory, p.total_words), (3 * 3 * 2, 9 + 6 + 6, 9 + 6 + 6))
        s, = p.statements.values()
        self.assertEqual(((s.left.axes, s.right.axes, s.output.axes, s.reduction), s.function, p.loop_order("C")), (("ik", "kj", "ij", "k"), None, "ijk"))
        self.assertEqual((p.sources(Point("C", (1, 1, 0))), p.sources(Point("C", (1, 1, 2)))[-1]),
                         ((Word("A", (1, 0)), Word("B", (0, 1)), Word("C", (1, 1))), Point("C", (1, 1, 1))))
        self.assertEqual([(edge.source, edge.target) for edge in symbolic_graph(p).edges], [("A", "C"), ("B", "C"), ("C", "C")])

    def test_statement_order_replays_symm_and_moves_what_the_emitter_holds(self):
        # One statement, so one group either way: A and B are read once and C stored once, the compulsory floor, with no
        # intermediate to store or reload; updates is the prescribed work, 3·2·3. In (i, j, k) order each A[i,k] is loaded
        # at (i, 0, k) and last read at (i, 1, k), each B[k,j] at (0, j, k) and last read at (2, j, k), and each C[i,j] is
        # the only accumulator of its (i,j), created at (i, j, 0) and stored at (i, j, 2). The first row loads B column by
        # column and holds at most 8, first at (0, 1, 0): B[0..2,0], B[0,1], A[0,0..2] and C[0,1]. From (0, 1, 2) on every
        # B stays resident to the end, so a later row i holds most after the load of A[i,2], before (i, 0, 2), with C[i,0]
        # still resident: 6 + 3 + 1, 10, first reached at the load of A[1,2]; (i, 1, 0) ties, with A[i,0..2] and C[i,1]
        # for A[i,0] leaves right after it. The last row holds at most 8, as the first: at (2, 0, 0) every B, A[2,0] and
        # C[2,0]; through (2, 0, 2) each B[k,0] leaves right after its last read as A[2,k] arrives, and (2, 1, 0) holds
        # 7 with the three A of the row, the three B of column 1 and C[2,1]. So the rows hold 8, 10 and 8.
        # Reads: A 9 and B 6, each once, 15. Writes: C 6. Updates 18.
        p = symm(3, 2)
        inputs, outputs = symm_reference(3, 2)
        self.assertEqual(inputs["A"], [list(column) for column in zip(*inputs["A"])])  # The reference's A is symmetric.
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=15, writes=6, peak=10, updates=18))
        self.assertEqual(retained.traffic, p.compulsory)
        self.assertEqual((retained.resident_at_peak, retained.peak_at),
                         (tuple(Word("A", (1, k)) for k in range(3)) + tuple(Word("B", (k, j)) for k in range(3) for j in range(2)) + (Word("C", (1, 0)),),
                          Move("load", Word("A", (1, 2)))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 15, 6, 10, 18))
        # Released between statements there is still one group: the same trace.
        self.assertEqual(replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True)), retained)


class ControlTests(unittest.TestCase):
    def test_the_recorded_controls_declare_the_paths_their_records_chose(self):
        # 2MM, the §II chain and RI-TK are the controls the pinned reproduction recorded. Its records spell the
        # operands in another order, and the chain's results in another order: `ka,ja->kaj` for `ja,ka->jka` and
        # `msp,is->mpi` for `is,msp->imp`. A contraction is the operands' and the result's index sets, so the
        # declaration and its record state the same path.
        for control, declared in (("2mm", two_mm(2, 3, 5, 7)), ("chain", deinsum_chain(5, 3, 2, 7, 11)),
                                  ("ritk", ri_tk(2, 3, 5, 7))):
            with self.subTest(control=control):
                self.assertEqual([contraction(einsum) for einsum in recorded_path(control)],
                                 [contraction(einsum) for einsum in path(declared)])

    def test_three_mm_syrk_and_symm_have_no_record_and_declare_the_standard_nests(self):
        # The reproduction kept a record of six examples, none of them 3MM, SYRK or SYMM. Each is declared on its
        # standard path, 3MM the left-associated chain control, SYRK the square of one matrix and SYMM the dense
        # symmetric product, and each reducing statement nests its free axes outermost and its reduction innermost, the
        # nest PolyBench writes.
        for control in ("3mm", "syrk", "symm"):
            self.assertFalse((OBSERVED / f"{control}-open").exists(), control)
        for declared, standard in (
            (three_mm(2, 3, 4, 5, 7), ("ij,jk->ik", "ik,kl->il", "il,lm->im")), (syrk(5, 3), ("ik,jk->ij",)),
            (symm(3, 2), ("ik,kj->ij",)),
        ):
            with self.subTest(path=standard):
                self.assertEqual(path(declared), standard)
                for name, statement in declared.statements.items():
                    self.assertEqual(declared.loop_order(name), declared.free_axes(name) + statement.reduction)

    def test_analyze_io_bounds_each_control_between_the_floor_and_the_fallback_and_names_its_proof(self):
        # A report groups each statement alone and each connected set of statements, the sets a phase count can
        # count together. The capacities are the fallback's peak, the least at which it fits, and total_words,
        # where every word is resident; a bound is compared with replay at the same capacity.
        for name, p, groups in [
            ("two_mm", two_mm(2, 3, 5, 7), [("X",), ("C",), ("X", "C")]),
            ("three_mm", three_mm(2, 3, 4, 5, 7), [("X",), ("Y",), ("C",), ("X", "Y"), ("Y", "C"), ("X", "Y", "C")]),
            ("deinsum_chain", deinsum_chain(5, 3, 2, 7, 11), [("X",), ("Y",), ("Z",), ("X", "Y"), ("Y", "Z"), ("X", "Y", "Z")]),
            ("ri_tk", ri_tk(2, 3, 5, 7), [("B",), ("K",), ("B", "K")]),
            ("syrk", syrk(5, 3), [("C",)]),
            ("symm", symm(3, 2), [("C",)]),
        ]:
            fallback = replay(p, None, p.total_words, trace_in_statement_order(p, release=True))
            for capacity in (fallback.peak, p.total_words):
                with self.subTest(control=name, capacity=capacity):
                    report = analyze_io(p, capacity)
                    self.assertEqual([group.statements for group in report.groups], groups)
                    self.assertEqual(report.certificate.capacity, capacity)
                    self.assertLessEqual(p.compulsory, report.lower_bound)
                    self.assertLessEqual(report.lower_bound, fallback.traffic)
                    self.assertTrue(names_its_proof(report))
            # With every word resident no phase count passes the floor, so the floor is the bound.
            with self.subTest(control=name, capacity=p.total_words):
                self.assertEqual(analyze_io(p, p.total_words).lower_bound, p.compulsory)

    def test_a_count_above_the_floor_is_claimed_and_still_below_a_replayed_trace(self):
        # Under the default rule a chain's count needs its intermediate made once, so none covers every trace and
        # the floor stays the bound at every capacity up to total_words; the report says so. SYRK has no
        # intermediate, so its count covers every trace under every rule: at X=8 a phase holds at most 8 of C's
        # 45 updates (A's two half weights sum to one, so the cap is 16/3 · sqrt(8/3), floored), 5 full phases
        # of 5 marks, 25 against the floor 24.
        chains = [two_mm(2, 3, 5, 7), three_mm(2, 3, 4, 5, 7), deinsum_chain(5, 3, 2, 7, 11), ri_tk(2, 3, 5, 7)]
        for p in chains:
            with self.subTest(control=tuple(p.statements), capacity=3):
                report = analyze_io(p, 3)
                self.assertEqual((report.certificate.claimed, report.lower_bound), ("compulsory floor", p.compulsory))
                self.assertIn("No evaluated phase count covers every trace under this rule.", report.certificate.explanation)
        report = analyze_io(syrk(5, 3), 3)
        self.assertEqual((report.certificate.claimed, report.lower_bound), ("phase count of C", 25))
        self.assertTrue(names_its_proof(report))
        # Under the strict rule every count covers every trace. At three words a phase of a statement under the
        # three half weights holds at most two updates at X=6, since (6/3)^(3/2) floors to 2, and each full
        # phase has X - S = 3 marks: C's 70 updates fill 34 phases, 102 marks less the 10 artificial charges
        # for creating X or Y, 92 for two_mm and three_mm; RI-TK's B's 210 fill 104, 312 less 42 for creating B,
        # 270, where K's 126 under its two half weights on B, which sum to one, fill 25 phases of five, 75 less
        # 42, under the floor. No generated order of the chain fits three words: a box of Y or Z runs X's
        # statement whole or in lines, and its shortest line holds four (J 1, K 2 and one X), so the chain is
        # taken at four. At X=6 two updates of Z's 385 fill 192 full phases of 2 marks, 384 less 35 for
        # creating Y, 349, which no other budget exceeds. SYMM's C is a final output, so its 18 updates fill 8
        # full phases of two at X=6 with no artificial charge: 24 marks. The fallback fits none of these capacities, so
        # the replayed trace is the family's selection at each, written here from its label and replayed directly rather
        # than selected by scanning the family, which ``papers/notes/capacities_above_the_floor.py`` does once: every
        # member boxed update by update, since a box holds one update's words where a whole statement reads across.
        # The §II chain keeps X whole, its statement fitting four (J 1, K 2 and one X), and boxes Y by i 1, a 2 (one T,
        # one X and the two Y of the slab) and Z by i 1, l 2.
        for name, p, capacity, statement, bound, witness in [
            ("two_mm", two_mm(2, 3, 5, 7), 3, "C", 92, BoxSequence((BoxOrder("X", {"i": 1, "k": 1}), BoxOrder("C", {"i": 1, "l": 1})))),
            ("three_mm", three_mm(2, 3, 4, 5, 7), 3, "C", 92,
             BoxSequence((BoxOrder("X", {"i": 1, "k": 1}), BoxOrder("Y", {"i": 1, "l": 1}), BoxOrder("C", {"i": 1, "m": 1})))),
            ("deinsum_chain", deinsum_chain(5, 3, 2, 7, 11), 4, "Z", 349, BoxSequence((BoxOrder("Y", {"i": 1, "a": 2}), BoxOrder("Z", {"i": 1, "l": 2})))),
            ("ri_tk", ri_tk(2, 3, 5, 7), 3, "B", 270, BoxSequence((BoxOrder("B", {"m": 1, "i": 1, "p": 1}), BoxOrder("K", {"m": 1, "n": 1})))),
            ("syrk", syrk(5, 3), 3, "C", 25, BoxOrder("C", {"i": 1, "j": 1})),
            ("symm", symm(3, 2), 3, "C", 24, BoxOrder("C", {"i": 1, "j": 1})),
        ]:
            with self.subTest(control=name, capacity=capacity):
                report = analyze_io(p, capacity, recomputation=False)
                self.assertEqual((report.lower_bound, report.certificate.claimed), (bound, f"phase count of {statement}"))
                self.assertGreater(report.lower_bound, p.compulsory)
                self.assertTrue(names_its_proof(report))
                self.assertIsInstance(report.fallback, Miss)
                replayed = replay(p, None, capacity, witness.trace(p), recomputation=False)
                self.assertLessEqual(report.lower_bound, replayed.traffic)

    def test_readme_names_every_published_declaration_in_its_section(self):
        section = README.read_text().split("## Use your own declaration", 1)[1].split("\n## ", 1)[0]
        for name in ("gemm", "fusion", "mttkrp", "two_mm", "three_mm", "deinsum_chain", "ri_tk", "syrk", "symm", "symmetrized_product", "st1",
                     "fixed_tap_filter", "trmm", "triangular_sum", "uneven_split", "short_inner", "three_tap_filter"):
            with self.subTest(declaration=name):
                self.assertIn(f"`{name}`", section)

    def test_the_readme_says_a_kernel_read_as_a_tensor_cannot_be_declared_and_names_the_projections_rule(self):
        # A kernel read as a tensor, Example 6's I[…+a,…] with a a loop variable, is a linear access, not a coordinate
        # selection plus a constant: there is no declaration to refuse. The README says so and names the paper's §5.3
        # rule, the projections' bound on a non-injective access's overlap, as the way in.
        section = README.read_text().split("## Use your own declaration", 1)[1].split("\n## ", 1)[0]
        for said in ("A kernel read as a tensor", "cannot be declared", "§5.3 rule", "projection that bounds the overlap",
                     "one loop coordinate per dimension plus a constant"):
            with self.subTest(said=said):
                self.assertIn(said, section)

    def test_analyze_io_returns_the_floor_and_names_the_feature_each_control_lacks(self):
        # No capacity term is derived for a statement of several operands, with an access with offsets, over a ruled domain or
        # updating its array in place: the report claims the compulsory floor, names the features in the spec's order in the
        # certificate and in the group's explanation, takes no count and derives no tile, and raises nothing. The symmetrized
        # product lacks only the operands' count; St1 and the two-tap filter lack both, their offsets first; each ruled control
        # lacks its rule, the short inner domain its update in place too and the three-tap filter its offsets and operands
        # before that. The family still offers orders, the fallback answers, and the selected order's fresh trace replays to
        # the plain-loop result, at the fallback's peak and at total_words. Below the words an update of each control needs,
        # the outcome is the proved-infeasible update, not a count.
        filter_inputs = {"k0": 2, "k1": -1, "I": [3, 5, 7, 11]}
        for name, p, inputs, outputs, statement, features in [
            ("symmetrized_product", symmetrized_product(2), *symmetrized_product_reference(2), "C", "several operands (C)"),
            ("st1", st1(2, 3), *st1_reference(2, 3), "C", "an access with offsets (A), an access with offsets (B) and several operands (C)"),
            ("filter", fixed_tap_filter(4), filter_inputs, {"O": filter_reference(**filter_inputs)}, "O", "an access with offsets (I) and several operands (O)"),
            ("trmm", trmm(2, 3), *trmm_reference(2, 3), "C", "a ruled domain (C)"),
            ("triangular_sum", triangular_sum(4), *triangular_sum_reference(4), "s", "a ruled domain (s)"),
            ("uneven_split", uneven_split(4, 2), *uneven_split_reference(4, 2), "s", "a ruled domain (s)"),
            ("short_inner", short_inner(5), *short_inner_reference(5), "s", "a ruled domain (s) and an update in place (s)"),
            ("three_tap_filter", three_tap_filter(5), *three_tap_reference(5), "O",
             "an access with offsets (I), an access with offsets (O), several operands (O) and a ruled domain (O)"),
        ]:
            fallback = replay(p, None, p.total_words, trace_in_statement_order(p, release=True))
            for capacity in (fallback.peak, p.total_words):
                with self.subTest(control=name, capacity=capacity):
                    report = analyze_io(p, capacity)
                    self.assertEqual((report.lower_bound, report.certificate.claimed, report.certificate.compulsory), (p.compulsory, "compulsory floor", p.compulsory))
                    self.assertIn(f"No evaluated phase count covers every trace under this rule. No capacity term is derived for {features}, "
                                  f"so no phase count is taken of {statement}.", report.certificate.explanation)
                    (proof,) = report.certificate.groups
                    self.assertEqual((proof.counts, proof.mixed, proof.phase_local), ((), None, None))
                    (group,) = report.groups
                    self.assertEqual((group.bound, group.tile), (None, None))
                    self.assertIn(f"Compulsory traffic only for {statement}: {features}, whose capacity term is not derived, so no phase "
                                  "count is taken.", group.explanation)
                    chosen = report.candidate()
                    self.assertIsInstance(chosen, Candidate)
                    self.assertLessEqual(report.lower_bound, chosen.counted.traffic)
                    run = replay(p, inputs, capacity, report.candidate_trace(), report.recomputation)
                    self.assertEqual(run.outputs, outputs)
                    self.assertIsInstance(report.fallback, (Candidate, Miss))
                    replayed = replay(p, inputs, capacity, trace_in_statement_order(p, release=True))
                    self.assertEqual((replayed.outputs, replayed.traffic), (outputs, report.fallback.counted.traffic))
            point, words = p.update_with_most_words(statement)
            self.assertEqual(analyze_io(p, len(words) - 1).candidate(), Infeasible(point, words))


def names_its_proof(report):
    """Tell whether a report claims the floor, or a count of one of its groups that reaches its bound."""
    certificate = report.certificate
    if certificate.claimed == "compulsory floor":
        return report.lower_bound == certificate.compulsory == report.program.compulsory
    permitted = frozenset(name for name, allowed in report.recomputation.items() if allowed)
    claims = (group.claim(permitted) for group in certificate.groups)
    return any(claim is not None and claim[1] == certificate.claimed and claim[0].value == report.lower_bound for claim in claims)


def trmm_reference(m, n):
    """Compute TRMM's two inputs and its triangular product by plain nested loops."""
    A, B = entries((m, m), 1), entries((m, n), 2)
    return {"A": A, "B": B}, {"C": triangular_product(A, B)}


def triangular_sum_reference(n):
    """Compute the triangular sum's two inputs and its result by plain nested loops."""
    a, b = entries((n, n), 1), entries((n,), 2)
    return {"a": a, "b": b}, {"s": [sum(a[i][j] * b[j] for j in range(i + 1)) for i in range(n)]}


def uneven_split_reference(n, w):
    """Compute the uneven split's two inputs and its result by plain nested loops, the split cut at the extent."""
    a, b = entries((n, n), 1), entries((n,), 2)
    return {"a": a, "b": b}, {"s": [sum(a[i][j] * b[j] for j in range(min(i + w, n))) for i in range(n)]}


def short_inner_reference(n):
    """Compute the short inner domain's two inputs and its in-place result by plain nested loops, the first three addresses untouched."""
    a, b, s = entries((n, n), 1), entries((n,), 2), entries((n,), 3)
    return {"a": a, "b": b, "s": s}, {"s": [s[i] + sum(a[i][j] * b[j] for j in range(max(i - 2, 0))) for i in range(n)]}


def three_tap_reference(n):
    """Compute the three-tap filter's taps, its signal and its interior outputs by a plain loop over the window."""
    I = entries((n,), 1)
    return {"km": 2, "k0": -1, "kp": 3, "I": I}, {"O": [2 * I[i - 1] - I[i] + 3 * I[i + 1] for i in range(1, n - 1)]}


class RuledControlTests(unittest.TestCase):
    def test_each_ruled_control_declares_its_rule_its_work_its_chains_and_its_floor(self):
        # A rule is declared once per control and read against the default loop order, the free axes outermost and the
        # reduction innermost. Work is the count of the ruled domain, the chains have the lengths the rule gives per
        # address, and the floor sums the images: the inputs' addresses read and the outputs' addresses written.
        p = trmm(4, 3)
        self.assertEqual((p.inputs, p.outputs, [p.tensors[name].shape for name in "ABC"]), (("A", "B"), ("C",), [(4, 4), (4, 3), (4, 3)]))
        self.assertEqual((p.loop_order("C"), p.statements["C"].bounds, p.work, p.compulsory), ("ijk", (("k", (0, "i+1")),), 30, 10 + 24))
        self.assertEqual([p.chain_length(Word("C", (i, 0))) for i in range(4)], [1, 2, 3, 4])
        q = triangular_sum(5)
        self.assertEqual((q.inputs, q.outputs, q.statements["s"].bounds, q.work, q.compulsory), (("a", "b"), ("s",), (("j", (0, "i+1")),), 15, 15 + 10))
        r = uneven_split(5, 2)
        self.assertEqual((r.inputs, r.outputs, r.statements["s"].bounds, r.extents["w"], r.work, r.compulsory), (("a", "b"), ("s",), (("j", (0, "i+W")),), 2, 2 + 3 + 4 + 5 + 5, 19 + 10))
        short = short_inner(6)
        self.assertEqual((short.inputs, short.outputs, short.updates_in_place("s"), short.work, short.compulsory),
                         (("a", "b", "s"), ("s",), True, 6, 6 + 3 + 3 + 3))
        window = three_tap_filter(6)
        self.assertEqual((window.inputs, window.outputs, window.statements["O"].bounds, window.tensors["O"].shape, window.work, window.compulsory),
                         (("km", "I", "k0", "kp"), ("O",), (("i", (1, "I-1")),), (4,), 4, 3 + 6 + 4))
        self.assertEqual(window.image_size("O", Access("I", "i", offsets=(-1,))).addresses, 4)  # Each shifted read covers four addresses; together I.

    def test_the_explanations_name_how_the_pins_count_differs_where_it_does(self):
        # The pin's count_V sums the declared triples and evaluates each sum's polynomial at its limits: over j < i+W past N
        # it counts every j up to i+W, where the package's count stops at N, and over j < i-2 at i < 3 the empty range's
        # polynomial goes negative, where the package's count reads it as empty. Where the two differ the record carries
        # both numbers and each explanation repeats them with the reason; where neither tells them apart, as on TRMM's
        # k <= i, neither says anything.
        for control, counts in ((uneven_split(4, 2), (13, 14)), (short_inner(6), (6, 3))):
            report = analyze_io(control, capacity=5)
            self.assertEqual(report.soap_reference[0].work_counts, counts)
            # Each count attributed to its way of counting, and the reason: the package cuts and counts empty, the pin does neither.
            for explanation in (report.groups[0].explanation, report.certificate.explanation):
                for phrase in (f"Work of s: {counts[0]}", f"{counts[1]} under the pinned count_V", "cut at the extent", "counted empty", "does neither"):
                    self.assertIn(phrase, explanation)
        report = analyze_io(trmm(4, 3), capacity=5)
        self.assertIsNone(report.soap_reference[0].work_counts)
        for explanation in (report.groups[0].explanation, report.certificate.explanation):
            self.assertNotIn("count_V", explanation)

    def test_the_three_tap_filters_accesses_over_the_full_extent_are_refused_since_i_minus_one_leaves_the_signal(self):
        # Over i < N the read I[i-1] reaches I[-1] at i = 0: refused from the bounds alone, naming the access. The window
        # 0 < i < N-1 is the rule that keeps every shifted read inside I.
        full = replace(three_tap_filter(6).statement("O"), bounds=None)
        with self.assertRaisesRegex(ValueError, r"access I\[i-1\] leaves I: its i coordinate reaches -1 at i = 0, outside the shape \(6,\)"):
            Program({"i": 6}, [full], ("O",), shapes={"I": (6,), "O": (5,)})
        with self.assertRaisesRegex(ValueError, "positive integral extents"):
            three_tap_filter(2)  # No interior output: O would have no words.


def cholesky_reference(A):
    """Subtract the dot products of PolyBench's cholesky from A by plain loops, its division, diagonal and square root left out: A[i][j] -= Σ_{k<j} A[i][k]·A[j][k] for j < i."""
    A = [row[:] for row in A]
    for i in range(len(A)):
        for j in range(i):
            for k in range(j):
                A[i][j] -= A[i][k] * A[j][k]
    return A


class CholeskyTests(unittest.TestCase):
    def test_cholesky_declares_polybenchs_dot_product_nest_and_replays_it_against_plain_loops(self):
        # PolyBench/C 4.2.1's cholesky without its division, its diagonal and its square root: A[i][j] -= Σ_{k<j} A[i,k]·A[j,k]
        # for j < i, nested i, j, k, in place. Ten points at N = 5, the columns j >= 1 of rows 2 to 4 taking 1, 3 and 6; the
        # chains end at column i - 1, so column 0 and the diagonal are never written and keep their input value. Each read
        # names the last step of its address's chain, (i, k, k-1) for A[i,k] and (j, k, k-1) for A[j,k] at k >= 1, and the
        # input at k = 0: nothing is divided. The floor reads column 0, four addresses, and each written address at its first
        # step, six, and stores those six: sixteen, which statement order attains, in a peak of 8 first reached at the load of
        # A[4,0] before (4, 1, 0): column 0's A[1,0] and A[2,0], read at every row's first point, A[2,1], A[3,1] and A[3,2],
        # created in their rows and read by later ones, A[4,1] loaded at its first step and A[4,0].
        p = cholesky(5)
        self.assertEqual((p.inputs, p.outputs, p.loop_order("A"), p.statements["A"].bounds, p.work, p.compulsory),
                         (("A",), ("A",), "ijk", (("j", (0, "i")), ("k", (0, "j"))), 10, 16))
        self.assertEqual([q.indices for q in p.points("A")],
                         [(2, 1, 0), (3, 1, 0), (3, 2, 0), (3, 2, 1), (4, 1, 0), (4, 2, 0), (4, 2, 1), (4, 3, 0), (4, 3, 1), (4, 3, 2)])
        self.assertEqual([[p.chain_length(Word("A", (i, j))) for j in range(5)] for i in range(5)],
                         [[0] * 5, [0] * 5, [0, 1, 0, 0, 0], [0, 1, 2, 0, 0], [0, 1, 2, 3, 0]])
        self.assertEqual(p.sources(Point("A", (3, 2, 1))), (Point("A", (3, 2, 0)), Point("A", (3, 1, 0)), Point("A", (2, 1, 0))))
        self.assertEqual(p.sources(Point("A", (4, 3, 1))),
                         (Point("A", (4, 3, 0)), Point("A", (4, 1, 0)), Point("A", (3, 1, 0))))
        self.assertEqual(p.sources(Point("A", (2, 1, 0))), (Word("A", (2, 1)), Word("A", (2, 0)), Word("A", (1, 0))))
        A = entries((5, 5), 1)
        run = replay(p, {"A": A}, p.total_words, trace_in_statement_order(p))
        self.assertEqual(run, Replay({"A": cholesky_reference(A)}, reads=10, writes=6, peak=8, updates=10))
        self.assertEqual(run.traffic, p.compulsory)
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         (tuple(Word("A", (i, j)) for i, j in ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1))),
                          Move("load", Word("A", (4, 0)))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 10, 6, run.peak, 10))
        report = analyze_io(p, capacity=run.peak)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (16, "compulsory floor"))
        self.assertIn("No capacity term is derived for several operands (A), a ruled domain (A), an update in place (A) and a same-statement read (A)",
                      report.certificate.explanation)


def triangular_syrk_reference(m, n):
    """Compute PolyBench's triangular SYRK without its scaling by plain loops, in place: C[i][j] += Σₖ A[i][k]·A[j][k] over j <= i."""
    A, C = entries((n, m), 1), entries((n, n), 2)
    C = [row[:] for row in C]
    for i in range(n):
        for j in range(i + 1):
            for k in range(m):
                C[i][j] += A[i][k] * A[j][k]
    return {"A": A, "C": entries((n, n), 2)}, {"C": C}


class TriangularSyrkTests(unittest.TestCase):
    def test_triangular_syrk_declares_polybenchs_lower_triangle_in_place_and_replays_it_against_plain_loops(self):
        # PolyBench's SYRK computes the lower triangle of a square C in place, C[i][j] += alpha*A[i][k]*A[j][k] over j <= i; the scaling by beta is
        # omitted, so each written address is read at its first step, as an update in place reads it. At N = 4, M = 3: thirty points, the chains of three steps
        # filling the triangle and none in the upper one, which keeps its input value and is not stored. The floor reads A, twelve, and the triangle at its first
        # steps, ten, and stores it: thirty-two, which statement order attains, 22 reads and 10 writes in a peak of 11 first reached at the load of C[3,0] before
        # (3, 0, 0): rows 0 to 2 of A, nine words each read again in row 3 through A[j,k], A[3,0] and C[3,0]. The report claims the floor and names the ruled
        # domain and the update in place.
        p = triangular_syrk(3, 4)
        self.assertEqual((p.inputs, p.outputs, p.loop_order("C"), p.statements["C"].bounds, p.work, p.compulsory),
                         (("A", "C"), ("C",), "ijk", (("j", (0, "i+1")),), 30, 32))
        self.assertEqual([q.indices for q in p.points("C")][:5], [(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 0), (1, 0, 1)])
        self.assertEqual([p.chain_length(Word("C", (i, j))) for i in range(4) for j in range(4)], [3, 0, 0, 0, 3, 3, 0, 0, 3, 3, 3, 0, 3, 3, 3, 3])
        self.assertEqual(p.sources(Point("C", (3, 3, 1))), (Word("A", (3, 1)), Word("A", (3, 1)), Point("C", (3, 3, 0))))
        self.assertEqual(p.image_size("C", p.statements["C"].output), ImageSize(addresses=10, formula=True))
        inputs, outputs = triangular_syrk_reference(3, 4)
        run = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(run, Replay(outputs, reads=22, writes=10, peak=11, updates=30))
        self.assertEqual(run.traffic, p.compulsory)
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         (tuple(Word("A", (i, k)) for i in range(4) for k in range(3) if i < 3 or k == 0) + (Word("C", (3, 0)),), Move("load", Word("C", (3, 0)))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 22, 10, 11, 30))
        report = analyze_io(p, capacity=11)
        self.assertEqual((report.lower_bound, report.certificate.claimed), (32, "compulsory floor"))
        self.assertIn("No capacity term is derived for a ruled domain (C) and an update in place (C), so no phase count is taken of C.", report.certificate.explanation)


def symmetrized_product_reference(n):
    """Compute the symmetrized product's two inputs and its result by plain nested loops, each sum starting at zero."""
    A, B = entries((n, n), 1), entries((n, n), 2)
    C = [[sum(A[i][k] * B[k][j] + B[i][k] * A[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return {"A": A, "B": B}, {"C": C}


class SymmetrizedProductTests(unittest.TestCase):
    def test_symmetrized_product_declares_five_operands_with_the_output_among_them_and_a_function(self):
        # C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]: the output's access is the last operand, so the function accumulates
        # through it and no implicit accumulator read follows. A is read as A[i,k] and A[k,j] and B as B[k,j] and B[i,k],
        # which forces one extent on i, j and k. It is a control of several operands, compared with no row of SOAP's
        # Table 2: the row symm is the dense symmetric product, `symm`. The floor reads A 4 and B 4 and stores C 4, 12. One
        # dependence edge per reading component: the four operands, then the listed C, whose self-edge is the accumulator's.
        p = symmetrized_product(2)
        self.assertEqual((p.inputs, p.outputs, p.work, p.compulsory), (("A", "B"), ("C",), 8, 12))
        self.assertEqual((p.loop_order("C"), p.statements["C"].reduction, p.statements["C"].lists_output), ("ijk", "k", True))
        self.assertEqual(p.sources(Point("C", (0, 1, 1))),
                         (Word("A", (0, 1)), Word("B", (1, 1)), Word("B", (0, 1)), Word("A", (1, 1)), Point("C", (0, 1, 0))))
        self.assertEqual([(edge.source, edge.target) for edge in symbolic_graph(p).edges], [("A", "C"), ("B", "C"), ("B", "C"), ("A", "C"), ("C", "C")])

    def test_statement_order_replays_the_symmetrized_product_and_moves_what_the_emitter_holds(self):
        # One statement, one group: each word stays from its first to its last touch. In (i, j, k) order the first
        # point reads A[0,0] and B[0,0] twice each and creates C[0,0]; the second, (0, 0, 1), loads A[0,1], B[1,0],
        # B[0,1] and A[1,0] and stores C[0,0] at its last k; the third, (0, 1, 0), reads four resident words and
        # creates C[0,1]; the fourth, (0, 1, 1), loads the last two words in operand order, B[1,1] then A[1,1], and
        # the second load reaches the peak: all of A and B, 8, with C[0,1], 9. Each A[v,w] is read at (v, w, j) for every j and at
        # (i, w, v) for every i, four points, and likewise each B: A[0,0] and B[0,0] are last read at (1, 0, 0) and
        # dropped there, and (1, 0, 0) holds 9 again with C[1,0]. Reads: A 4 and B 4, each once, 8. Writes: C 4,
        # each at its last k. Updates are the prescribed 8.
        p = symmetrized_product(2)
        inputs, outputs = symmetrized_product_reference(2)
        retained = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=8, writes=4, peak=9, updates=8))
        self.assertEqual(retained.traffic, p.compulsory)
        self.assertEqual((retained.resident_at_peak, retained.peak_at),
                         (tuple(Word(name, (i, j)) for name in "AB" for i in range(2) for j in range(2)) + (Word("C", (0, 1)),),
                          Move("load", Word("A", (1, 1)))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 8, 4, 9, 8))
        # Released between statements there is still one group: the same trace.
        self.assertEqual(replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True)), retained)
        three, outputs_three = symmetrized_product_reference(3)
        self.assertEqual(replay(symmetrized_product(3), three, 27, trace_in_statement_order(symmetrized_product(3))).outputs, outputs_three)


def st1_reference(n, m):
    """Compute Figure 2's St1 inputs and result by plain nested loops."""
    A, B = entries((n + 1,), 1), entries((m + 1,), 2)
    return {"A": A, "B": B}, {"C": [[(A[i] + A[i + 1]) * (B[j] + B[j + 1]) for j in range(m)] for i in range(n)]}


class St1Tests(unittest.TestCase):
    def test_st1_declares_an_assignment_with_offsets_and_no_reduction(self):
        # C[i,j] = (A[i] + A[i+1])·(B[j] + B[j+1]): four operands, two of them shifted, and a function; no reduction, so
        # nothing accumulates and the statement gets no self-edge. A and B are read one past the extents of i and j,
        # so their shapes are stated one longer. The floor reads A 3 and B 4 and stores C 6, 13.
        p = st1(2, 3)
        self.assertEqual((p.inputs, p.outputs, p.work, p.compulsory), (("A", "B"), ("C",), 6, 13))
        self.assertEqual((p.tensors["A"].shape, p.tensors["B"].shape), ((3,), (4,)))
        self.assertEqual(p.sources(Point("C", (1, 2))), (Word("A", (1,)), Word("A", (2,)), Word("B", (2,)), Word("B", (3,))))
        self.assertEqual(p.update_with_most_words("C"), (Point("C", (0, 0)), (Word("A", (0,)), Word("A", (1,)), Word("B", (0,)), Word("B", (1,)), Word("C", (0, 0)))))
        self.assertEqual([(edge.source, edge.access) for edge in symbolic_graph(p).edges],
                         [("A", Access("A", "i")), ("A", Access("A", "i", offsets=(1,))), ("B", Access("B", "j")), ("B", Access("B", "j", offsets=(1,)))])

    def test_statement_order_replays_st1_and_moves_what_the_emitter_holds(self):
        # One group in (i, j) order. A[v] is read at i = v as A[i] and at i = v − 1 as A[i+1], at every j; B[w] at
        # j = w and j = w − 1, at every i; each C[i,j] at its own point only. The first row: (0, 0) loads A[0], A[1],
        # B[0], B[1] and assigns C[0,0]; each further j loads one B and stores and releases the C of the point before,
        # so (0, 2) holds A[0], A[1], B[0..3] and C[0,2]: the peak of 7, first reached there. A[0] is read in the first
        # row only and is released right after that update. The second row: (1, 0) loads A[2] and holds 7 again with
        # C[1,0]; B[0], read last at j = 0 of this row, leaves right after it, so (1, 1) holds 6 with C[1,1], and
        # B[1] leaves there too, so (1, 2) holds 5. Reads: A 3 and B 4, 7, each once. Writes: C 6. Updates 6.
        p = st1(2, 3)
        inputs, outputs = st1_reference(2, 3)
        run = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(run, Replay(outputs, reads=7, writes=6, peak=7, updates=6))
        self.assertEqual(run.traffic, p.compulsory)
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         (tuple(Word("A", (i,)) for i in range(2)) + tuple(Word("B", (j,)) for j in range(4)) + (Word("C", (0, 2)),),
                          Point("C", (0, 2))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 7, 6, 7, 6))
        self.assertEqual(replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True)), run)


def filter_reference(k0, k1, I):
    """Filter a signal with two fixed taps by a plain loop over the valid outputs."""
    return [k0 * I[i] + k1 * I[i + 1] for i in range(len(I) - 1)]


class FixedTapFilterTests(unittest.TestCase):
    def test_fixed_tap_filter_declares_scalar_taps_and_the_shape_of_its_input_over_the_valid_outputs(self):
        # O[i] = k0·I[i] + k1·I[i+1] over i < N − 1 for I of N words: four components, the taps scalars, and a
        # function; the shape of I is stated since I[i+1] shifts. The floor reads k0, k1 and I once and stores O once:
        # 1 + 1 + 4 + 3, 9 for N = 4. Each update holds five words whatever the point, its four operands and O[i].
        p = fixed_tap_filter(4)
        self.assertEqual((p.inputs, p.outputs, p.work, p.compulsory), (("k0", "I", "k1"), ("O",), 3, 9))
        self.assertEqual((p.tensors["I"].shape, p.tensors["k0"].shape, p.tensors["O"].shape), ((4,), (), (3,)))
        self.assertEqual(p.sources(Point("O", (1,))), (Word("k0", ()), Word("I", (1,)), Word("k1", ()), Word("I", (2,))))
        self.assertEqual(p.update_with_most_words("O"), (Point("O", (0,)), (Word("k0", ()), Word("I", (0,)), Word("k1", ()), Word("I", (1,)), Word("O", (0,)))))
        self.assertEqual(p.incidence("O"), ((0,), (1,), (0,), (1,), (1,)))
        self.assertEqual([(edge.source, edge.access) for edge in symbolic_graph(p).edges],
                         [("k0", Access("k0", "")), ("I", Access("I", "i")), ("k1", Access("k1", "")), ("I", Access("I", "i", offsets=(1,)))])

    def test_statement_order_replays_the_filter_and_moves_what_the_emitter_holds(self):
        # One group. The first point loads both taps and I[0] and I[1] and assigns O[0]: five words, the peak, first
        # reached there. Each point's I[i] is last touched at that point and released clean, each O[i] is stored and
        # released at its point, and the next point loads I[i+1]: the taps stay resident and two I words are held at
        # every update. Reads: k0 1, k1 1 and I 4, 6. Writes: O 3. Updates 3.
        p = fixed_tap_filter(4)
        inputs = {"k0": 2, "k1": -1, "I": [3, 5, 7, 11]}
        outputs = {"O": filter_reference(**inputs)}
        run = replay(p, inputs, p.total_words, trace_in_statement_order(p))
        self.assertEqual(run, Replay(outputs, reads=6, writes=3, peak=5, updates=3))
        self.assertEqual((outputs["O"], run.traffic, p.compulsory), ([1, 3, 3], 9, 9))
        self.assertEqual((run.resident_at_peak, run.peak_at),
                         ((Word("I", (0,)), Word("I", (1,)), Word("O", (0,)), Word("k0", ()), Word("k1", ())), Point("O", (0,))))
        self.assertEqual(replay(p, None, p.total_words, trace_in_statement_order(p)), Replay(None, 6, 3, 5, 3))
        self.assertEqual(replay(p, inputs, p.total_words, trace_in_statement_order(p, release=True)), run)

    def test_the_same_accesses_over_the_full_extent_are_refused_since_i_plus_one_leaves_the_input(self):
        # Over i < N the read I[i+1] reaches I[N] at i = N − 1: refused from the bounds alone, naming the access.
        statement = fixed_tap_filter(4).statement("O")
        with self.assertRaisesRegex(ValueError, r"access I\[i\+1\] leaves I: its i coordinate reaches 4 at i = 3, outside the shape \(4,\)"):
            Program({"i": 4}, [statement], ("O",), shapes={"I": (4,)})
        with self.assertRaisesRegex(ValueError, "positive integral extents"):
            fixed_tap_filter(1)  # No valid output: the extent of i would be zero.


FACTORIZATION = "several operands (A), a ruled domain (A), an update in place (A) and a same-statement read (A)"

# Every row of the spec's table with the features whose capacity term the report does not derive, in the spec's order; a row with none is GEMM-shaped
# and is counted, and the last column gives the stage that derives its term.
ROWS = (
    ("gemm", gemm(8, 8, 8), (), "the solver, A4"),
    ("two_mm", two_mm(2, 3, 5, 7), (), "the chains' multi-statement analysis, A8"),
    ("three_mm", polybench_three_mm(2, 3, 2, 4, 3), (), "the fork's multi-statement analysis, A8"),
    ("three_mm_left_chain", three_mm(2, 3, 4, 5, 7), (), "control of multi-statement analysis"),
    ("syrk", syrk(5, 3), (), "the solver, A4"),
    ("symm", symm(3, 2), (), "the solver, A4"),
    ("triangular_syrk", triangular_syrk(3, 4), "a ruled domain (C) and an update in place (C)", "the solver, A4"),
    ("trmm", trmm(2, 3), "a ruled domain (C)", "the solver, A4"),
    ("lu", lu(5), FACTORIZATION, "the solver, A4, and the projections, A5"),
    ("cholesky", cholesky(5), FACTORIZATION, "the solver, A4, and the projections, A5"),
    ("right_looking_cholesky", right_looking_cholesky(5), FACTORIZATION, "no row: a shape control"),
    ("example_one", example_one(5, 3),
     "an access with offsets (A), several operands (A), a ruled domain (A), an update in place (A) and a same-statement read (A)", "no row: a control of the statement model"),
    ("fixed_tap_filter", fixed_tap_filter(4), "an access with offsets (I) and several operands (O)", "no row: a control of the statement model"),
)


class Table2RowTests(unittest.TestCase):
    def test_every_row_of_the_table_answers_with_a_certified_term_or_the_floor_and_its_reason(self):
        # Every row of the spec's table under the default rule. A row with a feature whose capacity term is not derived claims its compulsory floor and
        # names the feature, takes no count and derives no tile; a GEMM-shaped row is counted, and at total_words no count passes its floor, so the floor is
        # the bound for every row and the statement order retaining its intermediates attains it. At the fewest words at which the statement order with
        # release fits, the bound lies between the floor and that order's traffic. Nothing raises and every number names its proof.
        for name, p, features, _ in ROWS:
            with self.subTest(row=name):
                retained = replay(p, None, p.total_words, trace_in_statement_order(p))
                self.assertEqual(retained.traffic, p.compulsory)
                report = analyze_io(p, p.total_words)
                self.assertEqual((report.lower_bound, report.certificate.claimed), (p.compulsory, "compulsory floor"))
                released = replay(p, None, p.total_words, trace_in_statement_order(p, release=True))
                report = analyze_io(p, released.peak)
                self.assertEqual(report.capacity, released.peak)
                self.assertLessEqual(p.compulsory, report.lower_bound)
                self.assertLessEqual(report.lower_bound, released.traffic)
                self.assertTrue(names_its_proof(report))
                if features:
                    statement, = p.outputs
                    self.assertEqual((report.lower_bound, report.certificate.claimed), (p.compulsory, "compulsory floor"))
                    self.assertIn(f"No capacity term is derived for {features}, so no phase count is taken of {statement}.", report.certificate.explanation)
                    (proof,) = report.certificate.groups
                    self.assertEqual((proof.counts, proof.mixed, proof.phase_local), ((), None, None))
                    (group,) = report.groups
                    self.assertEqual((group.bound, group.tile), (None, None))

    def test_the_gemm_shaped_rows_return_the_terms_they_already_have_at_the_stated_capacities(self):
        # GEMM at eight words: its phase count, the module command's number. The chains at three words, the §II chain at four, and the square and SYMM at
        # three, under the strict rule, where their counts stand above the floor as the tests above derive them by hand. A chain's count needs its
        # intermediate made once, so under the default rule none covers every trace and the floor is the bound, the report saying so; the square and
        # SYMM have no intermediate, so their rules coincide and the count stands under both.
        self.assertEqual((analyze_io(gemm(8, 8, 8), 8).lower_bound, analyze_io(gemm(8, 8, 8), 8).certificate.claimed), (374, "phase count of C"))
        for name, p, capacity, bound, statement, chained in (
            ("two_mm", two_mm(2, 3, 5, 7), 3, 92, "C", True), ("three_mm", three_mm(2, 3, 4, 5, 7), 3, 92, "C", True),
            ("deinsum_chain", deinsum_chain(5, 3, 2, 7, 11), 4, 349, "Z", True), ("ri_tk", ri_tk(2, 3, 5, 7), 3, 270, "B", True),
            ("syrk", syrk(5, 3), 3, 25, "C", False), ("symm", symm(3, 2), 3, 24, "C", False),
        ):
            with self.subTest(control=name):
                strict = analyze_io(p, capacity, recomputation=False)
                self.assertEqual((strict.lower_bound, strict.certificate.claimed), (bound, f"phase count of {statement}"))
                self.assertTrue(names_its_proof(strict))
                default = analyze_io(p, capacity)
                expected = (p.compulsory, "compulsory floor") if chained else (bound, f"phase count of {statement}")
                self.assertEqual((default.lower_bound, default.certificate.claimed), expected)

    def test_each_rows_docstring_cites_polybenchs_nest_at_the_pin_and_the_papers_term(self):
        # Each row whose kernel is PolyBench's names the kernel's file and the lines of its #pragma scop region at the pinned release and SOAP's Table 2
        # term; the controls of the statement model say that the paper states no row for them.
        rows = dict(gemm=gemm, two_mm=two_mm, three_mm=polybench_three_mm, syrk=syrk, symm=symm, trmm=trmm, lu=lu, cholesky=cholesky)
        for name, build in rows.items():
            with self.subTest(row=name):
                docstring = " ".join(build.__doc__.split())
                for said in ("PolyBench/C 4.2.1 at the pin", "#pragma scop", "Table 2 gives the leading term as"):
                    self.assertIn(said, docstring)
        self.assertIn("2N²/√S as printed", gemm.__doc__)
        self.assertIn("2N³/√S", gemm.__doc__)
        for build, said in ((triangular_syrk, "Table 2 gives the row's leading term as MN²/√S"), (right_looking_cholesky, "compared with no row"),
                            (example_one, "not a row of Table 2"), (fixed_tap_filter, "not a row of Table 2"), (three_tap_filter, "not a row of Table 2")):
            with self.subTest(control=build.__name__):
                self.assertIn(said, " ".join(build.__doc__.split()))
