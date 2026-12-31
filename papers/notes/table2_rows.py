"""Check selected Table 2 declarations against independent loop nests and value contracts.

Run ``PYTHONPATH=src python papers/notes/table2_rows.py``; it takes a few
seconds. Each supported row of SOAP's Table 2 and each control beside it is declared at
small extents, and a plain nest written from its kernel's loops at
PolyBench/C 4.2.1, the commit in ``repro/polybench/PIN``, or from the paper's
own nest where the paper prints one, or from the control's own, is walked in
that source's loop order: every update yields its coordinates, the address it
writes and the addresses it reads. The walk keeps a ledger of each address's
versions, so it names the update whose value each read sees and the chain of
each address. The declaration's answers are then read through its public
queries and compared with the ledger: the points as a set, and in order where
the declaration's loop order is the source's; each point's addresses; each
read's producing update by named coordinates; each address of every written
array's chain of versions, unwritten addresses having none; the work, and compulsory traffic under independently stated inputs and outputs. The
counts compared are printed per row, naming the loop orders where the
declaration's differs from its source's. The exit status is nonzero when any
answer differs, the row and the first differences being printed for the
ticket. The suite runs it at these extents.
"""

import sys
from itertools import product
from dataclasses import dataclass

from deinsum import (
    Point, Word, cholesky, deinsum_chain, example_one, fixed_tap_filter, gemm, lu, polybench_three_mm, ri_tk, right_looking_cholesky, short_inner, st1,
    symmetrized_product, symm, syrk, three_mm, three_tap_filter, triangular_sum, triangular_syrk, trmm, two_mm, uneven_split,
)


def gemm_nest(i, j, k):
    """Walk gemm.c's accumulation (lines 92–95), for i, for k, for j: C[i][j] += alpha*A[i][k]*B[k][j]."""
    for a in range(i):
        for c in range(k):
            for b in range(j):
                yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("B", (c, b)))


def two_mm_nest(i, j, k, l):
    """Walk 2mm.c (lines 89–102) in the package's axes, for i, for k, for j then for i, for l, for k: X[i,k] = Σⱼ A[i,j]·B[j,k], then C[i,l] = Σₖ X[i,k]·D[k,l]; PolyBench's tmp, D and C are X, C and D, its NJ the package's k and its NK the package's j."""
    for a in range(i):
        for c in range(k):
            for b in range(j):
                yield "X", dict(i=a, k=c, j=b), Word("X", (a, c)), (Word("A", (a, b)), Word("B", (b, c)))
    for a in range(i):
        for d in range(l):
            for c in range(k):
                yield "C", dict(i=a, l=d, k=c), Word("C", (a, d)), (Word("X", (a, c)), Word("D", (c, d)))


def three_mm_nest(i, j, k, l, m):
    """Walk the legacy left-associated chain X = A·B, Y = X·D, C = Y·E, distinct from PolyBench."""
    for a in range(i):
        for c in range(k):
            for b in range(j):
                yield "X", dict(i=a, k=c, j=b), Word("X", (a, c)), (Word("A", (a, b)), Word("B", (b, c)))
    for a in range(i):
        for d in range(l):
            for c in range(k):
                yield "Y", dict(i=a, l=d, k=c), Word("Y", (a, d)), (Word("X", (a, c)), Word("D", (c, d)))
    for a in range(i):
        for e in range(m):
            for d in range(l):
                yield "C", dict(i=a, m=e, l=d), Word("C", (a, e)), (Word("Y", (a, d)), Word("E", (d, e)))


def polybench_three_mm_nest(i, j, k, l, m):
    """Walk 3mm.c lines 85–107: E=A·B, F=C·D, G=E·F, in renamed axes."""
    for a, c, b in product(range(i), range(k), range(j)):
        yield "X", dict(i=a, k=c, j=b), Word("X", (a, c)), (Word("A", (a, b)), Word("B", (b, c)))
    for c, e, d in product(range(k), range(m), range(l)):
        yield "Y", dict(k=c, m=e, l=d), Word("Y", (c, e)), (Word("D", (c, d)), Word("E", (d, e)))
    for a, e, c in product(range(i), range(m), range(k)):
        yield "C", dict(i=a, m=e, k=c), Word("C", (a, e)), (Word("X", (a, c)), Word("Y", (c, e)))


def deinsum_chain_nest(i, j, k, a, l):
    """Walk the §II chain in its declared orders, a, j, k then i, a, j, k then i, l, a: X[j,k,a] = J[j,a]·K[k,a], Y[i,a] = Σⱼₖ T[i,j,k]·X[j,k,a], Z[i,l] = Σₐ Y[i,a]·L[a,l]; no PolyBench kernel, the path the record spells."""
    for d, b, c in product(range(a), range(j), range(k)):
        yield "X", dict(j=b, k=c, a=d), Word("X", (b, c, d)), (Word("J", (b, d)), Word("K", (c, d)))
    for f, d in product(range(i), range(a)):
        for b, c in product(range(j), range(k)):
            yield "Y", dict(i=f, a=d, j=b, k=c), Word("Y", (f, d)), (Word("T", (f, b, c)), Word("X", (b, c, d)))
    for f, g in product(range(i), range(l)):
        for d in range(a):
            yield "Z", dict(i=f, l=g, a=d), Word("Z", (f, g)), (Word("Y", (f, d)), Word("L", (d, g)))


def ri_tk_nest(i, m, s, p):
    """Walk RI-TK in its declared orders, m, i, p, s then m, n, p, i: B[i,m,p] = Σₛ C[i,s]·X[m,s,p], K[m,n] = Σₚᵢ B[i,m,p]·B[i,n,p]; no PolyBench kernel, the benchmark contract's path."""
    for b, f, g in product(range(m), range(i), range(p)):
        for d in range(s):
            yield "B", dict(m=b, i=f, p=g, s=d), Word("B", (f, b, g)), (Word("C", (f, d)), Word("X", (b, d, g)))
    for b, e in product(range(m), range(m)):
        for g, f in product(range(p), range(i)):
            yield "K", dict(m=b, n=e, p=g, i=f), Word("K", (b, e)), (Word("B", (f, b, g)), Word("B", (f, e, g)))


def syrk_nest(m, n):
    """Walk syrk.c's accumulation (lines 86–89) over the square, for i, for k, for j: C[i][j] += alpha*A[i][k]*A[j][k]; the kernel's own j <= i is the triangular nest."""
    for a in range(n):
        for c in range(m):
            for b in range(n):
                yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("A", (b, c)))


def triangular_syrk_nest(m, n):
    """Walk syrk.c's accumulation (lines 86–89) as the kernel writes it, for i, for k, for j <= i: C[i][j] += alpha*A[i][k]*A[j][k]."""
    for a in range(n):
        for c in range(m):
            for b in range(a + 1):
                yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("A", (b, c)))


def symm_nest(m, n):
    """Walk the dense symmetric product in symm.c's loop order (lines 93–94), for i, for j, for k: C[i][j] = Σₖ A[i,k]·B[k,j], the statement the spec's row decides in place of the kernel's two triangular products (lines 96–101)."""
    for a in range(m):
        for b in range(n):
            for c in range(m):
                yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("B", (c, b)))


def symmetrized_product_nest(n):
    """Walk the symmetrized product, for i, for j, for k: C[i][j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]; no PolyBench kernel."""
    for a, b, c in product(range(n), repeat=3):
        yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("B", (c, b)), Word("B", (a, c)), Word("A", (c, b)), Word("C", (a, b)))


def trmm_nest(m, n):
    """Walk the spec's trmm in trmm.c's loop order (lines 86–89), for i, for j, for k <= i: C[i][j] += A[i][k]*B[k][j]; the kernel's own in-place nest is refused by the model."""
    for a in range(m):
        for b in range(n):
            for c in range(a + 1):
                yield "C", dict(i=a, j=b, k=c), Word("C", (a, b)), (Word("A", (a, c)), Word("B", (c, b)))


def lu_nest(n):
    """Walk lu.c's two update loops (lines 91–94 and 97–101) as one nest in its loop order, for i, for j, for k < min(i, j): A[i][j] -= A[i][k]*A[k][j]; the division between them is left out."""
    for a in range(n):
        for b in range(n):
            for c in range(min(a, b)):
                yield "A", dict(i=a, j=b, k=c), Word("A", (a, b)), (Word("A", (a, b)), Word("A", (a, c)), Word("A", (c, b)))


def cholesky_nest(n):
    """Walk cholesky.c's dot-product update (lines 92–95), for i, for j < i, for k < j: A[i][j] -= A[i][k]*A[j][k]; the division, the diagonal and the square root are left out."""
    for a in range(n):
        for b in range(a):
            for c in range(b):
                yield "A", dict(i=a, j=b, k=c), Word("A", (a, b)), (Word("A", (a, b)), Word("A", (a, c)), Word("A", (b, c)))


def right_looking_cholesky_nest(n):
    """Walk the right-looking update in its declared order, for k, for i > k, for j <= i: A[i][j] -= A[i][k]*A[k][j]; the control's own nest, which no kernel writes."""
    for c in range(n):
        for a in range(c + 1, n):
            for b in range(c + 1, a + 1):
                yield "A", dict(k=c, i=a, j=b), Word("A", (a, b)), (Word("A", (a, b)), Word("A", (a, c)), Word("A", (c, b)))


def example_one_nest(n, t):
    """Walk the paper's Example 1 in its nest, for t from 1 to T, for i from t to N-t: A[i][t+1] = (A[i-1][t] + A[i][t] + A[i+1][t])/3 + B[i]."""
    for time in range(1, t):
        for a in range(time, n - time):
            yield "A", dict(t=time, i=a), Word("A", (a, time + 1)), (Word("A", (a - 1, time)), Word("A", (a, time)), Word("A", (a + 1, time)), Word("B", (a,)))


def fixed_tap_filter_nest(n):
    """Walk the fixed-tap filter, for i < N-1: O[i] = k0*I[i] + k1*I[i+1]; no PolyBench kernel."""
    for a in range(n - 1):
        yield "O", dict(i=a), Word("O", (a,)), (Word("k0", ()), Word("I", (a,)), Word("k1", ()), Word("I", (a + 1,)))


def three_tap_filter_nest(n):
    """Walk the three-tap interior filter, for 0 < i < N-1: O[i-1] = km*I[i-1] + k0*I[i] + kp*I[i+1]; no PolyBench kernel."""
    for a in range(1, n - 1):
        yield "O", dict(i=a), Word("O", (a - 1,)), (Word("km", ()), Word("I", (a - 1,)), Word("k0", ()), Word("I", (a,)), Word("kp", ()), Word("I", (a + 1,)))


def st1_nest(n, m):
    """Walk Figure 2's St1, for i, for j: C[i][j] = (A[i] + A[i+1])·(B[j] + B[j+1])."""
    for a, b in product(range(n), range(m)):
        yield "C", dict(i=a, j=b), Word("C", (a, b)), (Word("A", (a,)), Word("A", (a + 1,)), Word("B", (b,)), Word("B", (b + 1,)))


def triangular_sum_nest(n):
    """Walk the triangular sum, for i, for j <= i: s[i] = Σⱼ a[i,j]·b[j]; the diagonal ends every chain."""
    for a in range(n):
        for b in range(a + 1):
            yield "s", dict(i=a, j=b), Word("s", (a,)), (Word("a", (a, b)), Word("b", (b,)))


def uneven_split_nest(n, w):
    """Walk the uneven split, for i, for j < min(i+w, N): s[i] = Σⱼ a[i,j]·b[j]."""
    for a in range(n):
        for b in range(min(a + w, n)):
            yield "s", dict(i=a, j=b), Word("s", (a,)), (Word("a", (a, b)), Word("b", (b,)))


def short_inner_nest(n):
    """Walk the short inner domain, for i, for j < i-2, empty at i < 3: s[i] += Σⱼ a[i,j]·b[j]."""
    for a in range(n):
        for b in range(max(a - 2, 0)):
            yield "s", dict(i=a, j=b), Word("s", (a,)), (Word("a", (a, b)), Word("b", (b,)))


@dataclass(frozen=True)
class NestContract:
    """Name the initial input arrays, final arrays and implicit accumulator reads of the reference loops."""
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    implicit: tuple[str, ...]


# Each declaration with its nest, and the source's loop order per statement where it differs from the declaration's.
ROWS = (
    ("gemm 2x3x4", lambda: gemm(2, 3, 4), lambda: gemm_nest(2, 3, 4), {"C": "ikj"}, NestContract(('A', 'B'), ('C',), ('C',))),
    ("2mm 2x3x4x5", lambda: two_mm(2, 3, 4, 5), lambda: two_mm_nest(2, 3, 4, 5), {}, NestContract(('A', 'B', 'D'), ('C',), ('X', 'C'))),
    ("3mm left-chain 2x3x2x4x3", lambda: three_mm(2, 3, 2, 4, 3), lambda: three_mm_nest(2, 3, 2, 4, 3), {}, NestContract(('A', 'B', 'D', 'E'), ('C',), ('X', 'Y', 'C'))),
    ("PolyBench 3mm 2x3x2x4x3", lambda: polybench_three_mm(2, 3, 2, 4, 3), lambda: polybench_three_mm_nest(2, 3, 2, 4, 3), {}, NestContract(('A', 'B', 'D', 'E'), ('C',), ('X', 'Y', 'C'))),
    ("the §II chain 2x2x2x3x2", lambda: deinsum_chain(2, 2, 2, 3, 2), lambda: deinsum_chain_nest(2, 2, 2, 3, 2), {}, NestContract(('J', 'K', 'T', 'L'), ('Z',), ('X', 'Y', 'Z'))),
    ("RI-TK 2x2x3x2", lambda: ri_tk(2, 2, 3, 2), lambda: ri_tk_nest(2, 2, 3, 2), {}, NestContract(('C', 'X'), ('K',), ('B', 'K'))),
    ("syrk 3x4, the square", lambda: syrk(3, 4), lambda: syrk_nest(3, 4), {"C": "ikj"}, NestContract(('A',), ('C',), ('C',))),
    ("triangular syrk 3x4, the diagonal", lambda: triangular_syrk(3, 4), lambda: triangular_syrk_nest(3, 4), {"C": "ikj"}, NestContract(('A', 'C'), ('C',), ('C',))),
    ("symm 3x2", lambda: symm(3, 2), lambda: symm_nest(3, 2), {}, NestContract(('A', 'B'), ('C',), ('C',))),
    ("symmetrized product 2", lambda: symmetrized_product(2), lambda: symmetrized_product_nest(2), {}, NestContract(('A', 'B'), ('C',), ())),
    ("trmm 4x3, the diagonal", lambda: trmm(4, 3), lambda: trmm_nest(4, 3), {}, NestContract(('A', 'B'), ('C',), ('C',))),
    ("lu 5", lambda: lu(5), lambda: lu_nest(5), {"A": "ijk"}, NestContract(('A',), ('A',), ())),
    ("cholesky 5", lambda: cholesky(5), lambda: cholesky_nest(5), {}, NestContract(('A',), ('A',), ())),
    ("right-looking cholesky 5", lambda: right_looking_cholesky(5), lambda: right_looking_cholesky_nest(5), {}, NestContract(('A',), ('A',), ())),
    ("Example 1 5x3", lambda: example_one(5, 3), lambda: example_one_nest(5, 3), {}, NestContract(('A', 'B'), ('A',), ())),
    ("fixed-tap filter 4", lambda: fixed_tap_filter(4), lambda: fixed_tap_filter_nest(4), {}, NestContract(('k0', 'I', 'k1'), ('O',), ())),
    ("three-tap filter 5", lambda: three_tap_filter(5), lambda: three_tap_filter_nest(5), {}, NestContract(('km', 'I', 'k0', 'kp'), ('O',), ())),
    ("St1 2x3", lambda: st1(2, 3), lambda: st1_nest(2, 3), {}, NestContract(('A', 'B'), ('C',), ())),
    ("triangular sum 4, the diagonal", lambda: triangular_sum(4), lambda: triangular_sum_nest(4), {}, NestContract(('a', 'b'), ('s',), ('s',))),
    ("uneven split 4 by 2", lambda: uneven_split(4, 2), lambda: uneven_split_nest(4, 2), {}, NestContract(('a', 'b'), ('s',), ('s',))),
    ("short inner 6, the empty domain", lambda: short_inner(6), lambda: short_inner_nest(6), {}, NestContract(('a', 'b', 's'), ('s',), ('s',))),
)



def named(program, point):
    """Read a point's coordinates by axis name, in the order its statement's indices follow."""
    return dict(zip(program.axes[point.statement], point.indices, strict=True))


def spelled(points):
    """Freeze a list of named points for comparison as a set."""
    return {tuple(sorted(point.items())) for point in points}


def compare(program, nest, source_orders, contract):
    """Compare a declaration with the source nest and its independently stated initial/final values."""
    chains: dict[Word, list[tuple[str, dict]]] = {}
    walked: dict[str, list[dict]] = {name: [] for name in program.statements}
    counts = dict(points=0, addresses=0, reads=0, chains=0)
    differences = []
    initial_reads = set()
    visited_order = []
    if set(program.inputs) != set(contract.inputs):
        differences.append(f"inputs {program.inputs} against the nest's {contract.inputs}")
    if set(program.outputs) != set(contract.outputs):
        differences.append(f"outputs {program.outputs} against the nest's {contract.outputs}")
    implicit = {name for name, statement in program.statements.items() if statement.accumulates and not statement.lists_output}
    if implicit != set(contract.implicit):
        differences.append(f"implicit accumulators {sorted(implicit)} against the nest's {contract.implicit}")
    for name, coordinates, output, operands in nest:
        if name not in visited_order:
            visited_order.append(name)
        walked.setdefault(name, []).append(coordinates)
        counts["points"] += 1
        counts["addresses"] += len(operands) + 1
        reads = [*operands, *([output] if name in contract.implicit else [])]
        counts["reads"] += len(reads)
        expected = [chains[read][-1] if chains.get(read) else None for read in reads]
        initial_reads.update(read for read, prior in zip(reads, expected) if prior is None and read.array in contract.inputs)
        if name not in program.axes or set(coordinates) != set(program.axes[name]):
            differences.append(f"{name} refuses {coordinates}, which the nest visits")
        else:
            point = Point(name, tuple(coordinates[axis] for axis in program.axes[name]))
            if not program.in_domain(point):
                differences.append(f"{name} refuses {coordinates}, which the nest visits")
            else:
                if program.words(point) != (*operands, output):
                    differences.append(f"{name} at {coordinates}: words {program.words(point)} against the nest's {(*operands, output)}")
                sources = program.sources(point)
                if len(sources) != len(reads):
                    differences.append(f"{name} at {coordinates}: {len(sources)} sources for {len(reads)} reads")
                for read, source, produced in zip(reads, sources, expected):
                    if isinstance(source, Point) and (source.statement, named(program, source)) == produced:
                        continue
                    if isinstance(source, Word) and produced is None and source == read:
                        continue
                    differences.append(f"{name} at {coordinates}: {read} reads {source}, the nest's ledger {produced}")
        chains.setdefault(output, []).append((name, coordinates))
    if [name for name in program.statements if name in visited_order] != visited_order:
        differences.append("the statements differ from the source nest's order")
    for name in program.statements:
        points = [named(program, q) for q in program.points(name)]
        if program.work_of(name) != len(walked[name]) or len(points) != len(walked[name]):
            differences.append(f"{name}: work {program.work_of(name)} and {len(points)} points against the nest's {len(walked[name])}")
        if spelled(points) != spelled(walked[name]):
            differences.append(f"{name}: the points differ from the nest's")
        elif source_orders.get(name, program.loop_order(name)) == program.loop_order(name) and points != walked[name]:
            differences.append(f"{name}: the points come in another order than the nest's, the loop orders being the same")
    checked = set()
    for array in program.statements:
        for indices in product(*(range(n) for n in program.tensors[array].shape)):
            word = Word(array, indices)
            checked.add(word)
            chain = chains.get(word, [])
            counts["chains"] += 1
            if program.chain_length(word) != len(chain):
                differences.append(f"{word}: a chain of {program.chain_length(word)} against the nest's {len(chain)}")
            else:
                actual = [program.producer(word, step) for step in range(len(chain))]
                if [(q.statement, named(program, q)) for q in actual] != chain:
                    differences.append(f"{word}: the producing updates differ from the nest's")
    if chains.keys() - checked:
        differences.append("the nest writes addresses outside the declaration")
    if program.work != counts["points"]:
        differences.append(f"work {program.work} against the nest's {counts['points']}")
    floor = len(initial_reads) + sum(word.array in contract.outputs for word in chains)
    if program.compulsory != floor:
        differences.append(f"compulsory traffic {program.compulsory} against the nest's {floor}")
    return counts, differences


def main(arguments):
    """Compare every row and control at small extents; print each one's counts and the differences, and return 1 when any was found."""
    found = 0
    for label, declare, nest, source_orders, contract in ROWS:
        program = declare()
        counts, differences = compare(program, nest(), source_orders, contract)
        orders = ", ".join(f"{name} in {program.loop_order(name)} for the source's {source_orders[name]}" for name in program.statements
                           if source_orders.get(name, program.loop_order(name)) != program.loop_order(name))
        print(f"{label}: {counts['points']} points, {counts['addresses']} addresses, {counts['reads']} reads with their producing updates, "
              f"{counts['chains']} chains, work {program.work}" + (f"; {orders}" if orders else ""))
        found += len(differences)
        for difference in differences[:5]:
            print(f"  DIFFERS  {difference}")
    print(f"{len(ROWS)} declarations compared, {found} differences.")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
