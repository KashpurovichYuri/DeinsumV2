"""Check the chain controls against plain loops, hand counts and certified bounds."""

from itertools import product
from pathlib import Path
import unittest

from deinsum import Replay, analyze_io, chain, replay, ri_tk, schedule_in_statement_order, syrk, three_mm, two_mm

README = Path(__file__).resolve().parent.parent / "README.md"


def path(program):
    """Spell each statement as the einsum the reproduction's records name."""
    return tuple(f"{s.left.axes},{s.right.axes}->{s.output.axes}" for s in program.statements.values())


def entries(shape, salt):
    """Build a nested list of signed integers from each address and a salt, without the package."""
    def build(prefix):
        if len(prefix) == len(shape):
            value = salt + sum((index + 2) * (position + 3) ** 2 for position, index in enumerate(prefix))
            return value % 19 - 9
        return [build((*prefix, index)) for index in range(shape[len(prefix)])]
    return build(())


def two_mm_reference(i, j, k, l):
    """Compute the three inputs and both products of 2MM by plain nested loops."""
    A, B, D = entries((i, j), 1), entries((j, k), 2), entries((k, l), 3)
    X = [[0] * k for _ in range(i)]
    for a, b, c in product(range(i), range(k), range(j)):
        X[a][b] += A[a][c] * B[c][b]
    C = [[0] * l for _ in range(i)]
    for a, b, c in product(range(i), range(l), range(k)):
        C[a][b] += X[a][c] * D[c][b]
    return {"A": A, "B": B, "D": D}, {"C": C}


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
        # Default call, one group: each word stays resident from its first to its last touch, so X
        # (last read at (i, l=6, k)) is never stored and the traffic at total_words is the compulsory
        # floor: A 6, B 15 and D 35 read once, C 14 stored once. X's statement holds at most 22 words
        # (at (1, 0, 0): A[1,0] 1, every B 15, X[0,*] with X[1,0] 6). The peak is C's (0, 6, 0), the
        # last l of the first row: every X 10, D[k<5,l<6] 30 with D[0,6] 1, and C[0,6] 1.
        retained = replay(p, inputs, p.total_words, schedule_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=56, writes=14, peak=42, updates=100))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements, one group per statement: X is stored at its last j and loaded
        # back at its first l, so the traffic is the floor plus X's store and reload, twice its ten
        # words; no input is read again. X's group holds at most 17. The peak is C's (1, 0, k), the
        # first l of the second row: X[1,0..k] with every D but D[k'<k,0] 35 - k, and C[1,0] 1.
        released = replay(p, inputs, p.total_words, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual(released, Replay(outputs, reads=66, writes=24, peak=37, updates=100))
        self.assertEqual(released.traffic, p.compulsory + 2 * p.tensors["X"].size)
        # Without values the same moves are counted.
        self.assertEqual(replay(p, None, p.total_words, schedule_in_statement_order(p)), Replay(None, 56, 14, 42, 100))


def three_mm_reference(i, j, k, l, m):
    """Compute the four inputs and the three products of 3MM by plain nested loops."""
    A, B, D, E = entries((i, j), 1), entries((j, k), 2), entries((k, l), 3), entries((l, m), 4)
    X = [[0] * k for _ in range(i)]
    for a, b, c in product(range(i), range(k), range(j)):
        X[a][b] += A[a][c] * B[c][b]
    Y = [[0] * l for _ in range(i)]
    for a, b, c in product(range(i), range(l), range(k)):
        Y[a][b] += X[a][c] * D[c][b]
    C = [[0] * m for _ in range(i)]
    for a, b, c in product(range(i), range(m), range(l)):
        C[a][b] += Y[a][c] * E[c][b]
    return {"A": A, "B": B, "D": D, "E": E}, {"C": C}


class ThreeMMTests(unittest.TestCase):
    def test_three_mm_declares_a_chain_of_three_products_with_c_the_only_output(self):
        p = three_mm(2, 3, 4, 5, 7)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("A", "B", "D", "E"), ("X", "Y"), ("C",)))
        self.assertEqual([p.tensors[name].shape for name in ("X", "Y", "C")], [(2, 4), (2, 5), (2, 7)])
        self.assertEqual([p.work_of(name) for name in "XYC"], [2 * 4 * 3, 2 * 5 * 4, 2 * 7 * 5])
        # The floor is inputs plus outputs: A 6, B 12, D 20 and E 35 read once, C 14 stored once.
        self.assertEqual(p.compulsory, 6 + 12 + 20 + 35 + 14)

    def test_statement_order_replays_three_mm_and_moves_what_the_emitter_holds(self):
        p = three_mm(2, 3, 4, 5, 7)
        inputs, outputs = three_mm_reference(2, 3, 4, 5, 7)
        # Default call, one group: X and Y are never stored, so the traffic at total_words is the
        # compulsory floor: A 6, B 12, D 20 and E 35 read once, C 14 stored once. X's statement holds
        # at most 18 words (at (1, 0, 0): A 1, B 12, X 5) and Y's 30 (at its (1, 0, 0): X[1,*] 4,
        # D 20, Y 6). The peak is C's (0, 6, l), the last m of the first row: Y[0,l..4] with Y[1,*]
        # 10 - l, E[l<6,m<6] 30 with E[0..l,6] l + 1, and C[0,6] 1.
        retained = replay(p, inputs, p.total_words, schedule_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=73, writes=14, peak=42, updates=134))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements: X is stored at its last j and Y at its last k, each loaded
        # back at its first l or m, so the traffic is the floor plus twice X's 8 and Y's 10 words.
        # X's and Y's groups hold at most 14 and 22. The peak is C's (1, 0, l), the first m of the
        # second row: Y[1,0..l] with every E but E[l'<l,0] 35 - l, and C[1,0] 1.
        released = replay(p, inputs, p.total_words, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual(released, Replay(outputs, reads=91, writes=32, peak=37, updates=134))
        self.assertEqual(released.traffic, p.compulsory + 2 * (p.tensors["X"].size + p.tensors["Y"].size))
        self.assertEqual(replay(p, None, p.total_words, schedule_in_statement_order(p)), Replay(None, 73, 14, 42, 134))


def chain_reference(i, j, k, a, l):
    """Compute the §II chain's four inputs and its three results by plain nested loops."""
    J, K, T, L = entries((j, a), 1), entries((k, a), 2), entries((i, j, k), 3), entries((a, l), 4)
    X = [[[J[b][d] * K[c][d] for d in range(a)] for c in range(k)] for b in range(j)]
    Y = [[0] * a for _ in range(i)]
    for p, q, r, d in product(range(i), range(j), range(k), range(a)):
        Y[p][d] += T[p][q][r] * X[q][r][d]
    Z = [[0] * l for _ in range(i)]
    for p, d, q in product(range(i), range(a), range(l)):
        Z[p][q] += Y[p][d] * L[d][q]
    return {"J": J, "K": K, "T": T, "L": L}, {"Z": Z}


class ChainTests(unittest.TestCase):
    def test_chain_declares_the_outer_product_the_tensor_contraction_and_the_last_product(self):
        p = chain(5, 3, 2, 7, 11)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("J", "K", "T", "L"), ("X", "Y"), ("Z",)))
        self.assertEqual([p.tensors[name].shape for name in ("X", "Y", "Z")], [(3, 2, 7), (5, 7), (5, 11)])
        self.assertEqual([p.work_of(name) for name in "XYZ"], [3 * 2 * 7, 5 * 3 * 2 * 7, 5 * 11 * 7])
        self.assertEqual([p.statements[name].reduction for name in "XYZ"], ["", "jk", "a"])
        # The floor is inputs plus outputs: J 21, K 14, T 30 and L 77 read once, Z 55 stored once.
        self.assertEqual(p.compulsory, 21 + 14 + 30 + 77 + 55)

    def test_statement_order_replays_the_chain_and_moves_what_the_emitter_holds(self):
        p = chain(5, 3, 2, 7, 11)
        inputs, outputs = chain_reference(5, 3, 2, 7, 11)
        # Default call, one group: X and Y are never stored, so the traffic at total_words is the
        # compulsory floor: J 21, K 14, T 30 and L 77 read once, Z 55 stored once. X's statement
        # holds at most 44 words (J 1, K 2, X 41) and Y's 76 (T 6, X 42, Y 28). The peak is Z's
        # (0, 10, a), the last l of the first row: Y[0,a..6] with Y[1..4,*] 35 - a, L[a<7,l<10] 70
        # with L[0..a,10] a + 1, and Z[0,10] 1.
        retained = replay(p, inputs, p.total_words, schedule_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=142, writes=55, peak=107, updates=637))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements: X is stored as it is made and Y at its last (j,k), each
        # loaded back once, so the traffic is the floor plus twice X's 42 and Y's 35 words. X's group
        # holds at most 4 and Y's 49 (every X 42 with T 6 and one Y). The peak is Z's (1, l, a) for
        # l < 10, the second row before its last l: Y[1,*] 7, every L 77 (each is read until row 4),
        # and Z[1,l] 1.
        released = replay(p, inputs, p.total_words, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual(released, Replay(outputs, reads=219, writes=132, peak=85, updates=637))
        self.assertEqual(released.traffic, p.compulsory + 2 * (p.tensors["X"].size + p.tensors["Y"].size))
        self.assertEqual(replay(p, None, p.total_words, schedule_in_statement_order(p)), Replay(None, 142, 55, 107, 637))


def ri_tk_reference(i, m, s, p, n):
    """Compute RI-TK's three inputs and both results by plain nested loops."""
    C, X, other = entries((i, s), 1), entries((m, s, p), 2), entries((i, n, p), 3)
    B = [[[sum(C[a][d] * X[b][d][c] for d in range(s)) for c in range(p)] for b in range(m)] for a in range(i)]
    K = [[sum(B[a][b][c] * other[a][d][c] for a, c in product(range(i), range(p))) for d in range(n)]
         for b in range(m)]
    return {"C": C, "X": X, "B′": other}, {"K": K}


class RiTKTests(unittest.TestCase):
    def test_ri_tk_declares_b_as_the_intermediate_k_as_the_output_and_b_prime_a_distinct_input(self):
        p = ri_tk(2, 3, 5, 7, 11)
        self.assertEqual((p.inputs, p.intermediates, p.outputs), (("C", "X", "B′"), ("B",), ("K",)))
        self.assertEqual([p.tensors[name].shape for name in ("B", "K", "B′")], [(2, 3, 7), (3, 11), (2, 11, 7)])
        self.assertEqual([p.work_of(name) for name in "BK"], [2 * 3 * 7 * 5, 3 * 11 * 2 * 7])
        self.assertEqual([p.statements[name].reduction for name in "BK"], ["s", "ip"])
        # The floor is inputs plus outputs: C 10, X 105 and B′ 154 read once, K 33 stored once.
        self.assertEqual(p.compulsory, 10 + 105 + 154 + 33)

    def test_statement_order_replays_ri_tk_and_moves_what_the_emitter_holds(self):
        p = ri_tk(2, 3, 5, 7, 11)
        inputs, outputs = ri_tk_reference(2, 3, 5, 7, 11)
        # Default call, one group: B is never stored, so the traffic at total_words is the compulsory
        # floor: C 10, X 105 and B′ 154 read once, K 33 stored once. B's own statement holds at most
        # 76 words (at (m=2, i=1, p=0, s=0): C[1,*] 5, X[2,*,*] 35, B 36). The peak is K's
        # (0, 10, 0, p), in (m, n, i, p) order the last n of the first m at its first i: B but
        # B[0,0,p'<p] 42 - p, B′[i,n<10,p] 140 with B′[0,10,0..p] p + 1, and K[0,10] 1; (0, 10, 1, 6)
        # holds as many.
        retained = replay(p, inputs, p.total_words, schedule_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=269, writes=33, peak=184, updates=672))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements: B is stored at its last s and loaded back at its first n, so
        # the traffic is the floor plus twice B's 42 words. B's group holds at most 46, at its load
        # of X[1,4,6]: X[1,*,*] 35, every C 10 and one B. The peak is K's (1, n, 1, 6) for n < 10,
        # the second m before its last n, at its last i and p: B[*,1,*] 14, every B′ 154, K[1,n] 1.
        released = replay(p, inputs, p.total_words, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual(released, Replay(outputs, reads=311, writes=75, peak=169, updates=672))
        self.assertEqual(released.traffic, p.compulsory + 2 * p.tensors["B"].size)
        self.assertEqual(replay(p, None, p.total_words, schedule_in_statement_order(p)), Replay(None, 269, 33, 184, 672))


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
        # One statement, so one group either way: A is read once and C stored once, the compulsory
        # floor, with no intermediate to store or reload. In i,j,k order every A[j,k] is loaded
        # while i = 0, at its j, and stays until i = 2, and each C[i,j] is the only accumulator of
        # its (i,j). The peak is (0, 2, 4), the last k of the first row: every A 15 and C[0,2] 1,
        # C[0,0] and C[0,1] having been stored at k = 4 of their j.
        retained = replay(p, inputs, p.total_words, schedule_in_statement_order(p))
        self.assertEqual(retained, Replay(outputs, reads=15, writes=9, peak=16, updates=45))
        self.assertEqual(retained.traffic, p.compulsory)
        # Released between statements there is still one group: the same trace.
        released = replay(p, inputs, p.total_words, schedule_in_statement_order(p, release_between_statements=True))
        self.assertEqual(released, retained)
        self.assertEqual(replay(p, None, p.total_words, schedule_in_statement_order(p)), Replay(None, 15, 9, 16, 45))


class ControlTests(unittest.TestCase):
    def test_each_control_spells_the_path_its_reproduction_recorded(self):
        # The paths the harness's example table requests and its records under
        # repro/upstream-soap/observed/ store for 2mm, chain and ritk; 3mm and syrk have no record.
        for declared, recorded in [
            (two_mm(2, 3, 5, 7), ("ij,jk->ik", "ik,kl->il")),
            (three_mm(2, 3, 4, 5, 7), ("ij,jk->ik", "ik,kl->il", "il,lm->im")),
            (chain(5, 3, 2, 7, 11), ("ja,ka->jka", "ijk,jka->ia", "ia,al->il")),
            (ri_tk(2, 3, 5, 7, 11), ("is,msp->imp", "imp,inp->mn")),
            (syrk(5, 3), ("ik,jk->ij",)),
        ]:
            with self.subTest(program=tuple(declared.statements)):
                self.assertEqual(path(declared), recorded)

    def test_analyze_io_bounds_each_control_between_the_floor_and_the_fallback_and_names_its_proof(self):
        for name, p, groups in [
            ("two_mm", two_mm(2, 3, 5, 7), [("X",), ("C",), ("X", "C")]),
            ("three_mm", three_mm(2, 3, 4, 5, 7), [("X",), ("Y",), ("C",), ("X", "Y"), ("Y", "C"), ("X", "Y", "C")]),
            ("chain", chain(5, 3, 2, 7, 11), [("X",), ("Y",), ("Z",), ("X", "Y"), ("Y", "Z"), ("X", "Y", "Z")]),
            ("ri_tk", ri_tk(2, 3, 5, 7, 11), [("B",), ("K",), ("B", "K")]),
            ("syrk", syrk(5, 3), [("C",)]),
        ]:
            fallback = replay(p, None, p.total_words, schedule_in_statement_order(p, release_between_statements=True))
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

    def test_readme_names_every_published_declaration_beside_the_others(self):
        section = README.read_text().split("## Use your own declaration", 1)[1].split("\n## ", 1)[0]
        for name in ("gemm", "fusion", "mttkrp", "two_mm", "three_mm", "chain", "ri_tk", "syrk"):
            with self.subTest(declaration=name):
                self.assertIn(f"`{name}`", section)


def names_its_proof(report):
    """Tell whether a report claims the floor, or a count of one of its groups that reaches its bound."""
    certificate = report.certificate
    if certificate.claimed == "compulsory floor":
        return report.lower_bound == certificate.compulsory == report.program.compulsory
    permitted = frozenset(name for name, allowed in report.recomputation.items() if allowed)
    claims = (group.claim(permitted) for group in certificate.groups)
    return any(claim is not None and claim[1] == certificate.claimed and claim[0].value == report.lower_bound for claim in claims)
