"""Replay the two counterexamples and check the product projections in ticket 07/04.

Run ``PYTHONPATH=src python papers/notes/product_projections.py``. The traces
and their reference outputs do not use a phase bound. The printed claims come
from the installed code, so the script can also be run after the fix. The last
two checks use scalar addresses and integer inequalities independently.
"""

from itertools import permutations, product

from deinsum import (
    Access, Move, Program, Statement, Word, emit_moves_for_grouped_updates,
    phase_bounds, phase_local_holds, replay,
)


def transposed_product():
    """Keep two input rows while consuming a transposed product exactly once."""
    n, m = 64, 24
    p = Program({"i": n, "j": n, "k": m}, (
        Statement(Access("B", "ij"), Access("D", "jk"), Access("x", "ikj"), ""),
        Statement(Access("T", "ik"), Access("x", "jki"), Access("U", "ij"), "k"),
    ), outputs=("U",))
    b = [[(i - 2*j) % 7 - 3 for j in range(n)] for i in range(n)]
    d = [[(j + k) % 5 - 2 for k in range(m)] for j in range(n)]
    t = [[(3*i - k) % 9 - 4 for k in range(m)] for i in range(n)]

    def trace():
        """Make each x address at the consumer step that reads it."""
        for i in range(n):
            rows = [Word(name, (i, k)) for name in ("T", "D") for k in range(m)]
            for word in rows:
                yield Move("load", word)
            for j in range(n):
                factor, dest = Word("B", (j, i)), Word("U", (i, j))
                yield Move("load", factor)
                for k in range(m):
                    yield p.point("x", i=j, k=k, j=i)
                    yield p.point("U", i=i, j=j, k=k)
                    yield Move("drop", Word("x", (j, k, i)))
                yield Move("store", dest)
                yield Move("drop", dest)
                yield Move("drop", factor)
            for word in rows:
                yield Move("drop", word)

    run = replay(p, {"B": b, "D": d, "T": t}, 51, trace(), recomputation=False)
    assert run.outputs == {"U": [[sum(t[i][k] * b[j][i] * d[i][k] for k in range(m))
                                  for j in range(n)] for i in range(n)]}
    assert (run.traffic, run.peak, run.updates) == (p.compulsory, 51, p.work)
    return run, phase_bounds(p, "U", 51, budget=128)


def shared_factors():
    """Retain the direct operand and charge each column of a shared factor once."""
    r, columns = range(2), range(32)
    p = Program(dict(i=2, j=2, k=2, l=32), (
        Statement(Access("A", "jl"), Access("A", "kl"), Access("x", "jkl"), ""),
        Statement(Access("T", "ijk"), Access("x", "jkl"), Access("U", "il"), "jk"),
    ), outputs=("U",))
    a = [[2*j - l for l in columns] for j in r]
    t = [[[1 + i - j + 2*k for k in r] for j in r] for i in r]

    def order():
        """Finish one column at a time, consuming each product in both rows."""
        for l in columns:
            for j, k in product(r, repeat=2):
                yield p.point("x", j=j, k=k, l=l)
                for i in r:
                    yield p.point("U", i=i, j=j, k=k, l=l)

    preload = (Word("T", indices) for indices in product(r, repeat=3))
    trace = tuple(emit_moves_for_grouped_updates(p, [order()], preload, recomputation=False))
    run = replay(p, {"A": a, "T": t}, 13, trace, recomputation=False)
    assert run.outputs == {"U": [[sum(t[i][j][k] * a[j][l] * a[k][l] for j, k in product(r, repeat=2))
                                  for l in columns] for i in r]}
    assert (run.traffic, run.peak, run.updates) == (p.compulsory, 13, p.work)
    # Independently bracket the two floors for the proposed union budget at X=33.
    assert 3125*58**3 <= 16*33**5 < 3125*59**3
    assert 27*36**2 <= 33**3 < 27*37**2
    work = 2*2*2*32
    conditional = max(p.compulsory, (33-13)*((work-1)//58))
    print(f"Shared factors: union proof at X=33: mixed cap {58+36}, local cap 58, conditional bound {conditional}.")
    bounds = phase_bounds(p, "U", 13, budget=33)
    if len(bounds) == 3:
        print("Shared factors: phase-local premise at X=33:", phase_local_holds(p, "U", trace, 13, 33))
    return run, bounds


def permuted_product(write, read, product_on_left, extents, *, shared=False):
    """Declare one product with independent dimension orders at its write and read."""
    sizes = dict(extents)
    for maker_axis, consumer_axis in zip(write, read, strict=True):
        sizes[maker_axis] = sizes[consumer_axis]
    maker = Statement(Access("v", "ac"), Access("v" if shared else "w", "bc"), Access("x", write), "")
    operands = Access("x", read), Access("t", "ijk")
    if not product_on_left:
        operands = operands[::-1]
    return Program(sizes, (maker, Statement(*operands, Access("u", "il"), "jk")), ("u",))


def physical_words(program, point):
    """Find the direct operand, both actual factors, the destination and the product at a consumer."""
    left, right, dest = program.words(point)
    direct, intermediate = (right, left) if left.array == "x" else (left, right)
    v, w, result = program.words(program.producer(intermediate))
    assert result == intermediate
    return direct, v, w, dest, intermediate


def check_composed_maps():
    """Compare composed maps with actual producer addresses and detect uncovered axes."""
    extents = dict(i=2, j=2, k=3, l=4)
    covered = declarations = updates = 0
    for writer, reader, left in product(permutations("abc"), permutations("jkl"), (True, False)):
        p = permuted_product("".join(writer), "".join(reader), left, extents)
        rename = dict(zip(writer, reader, strict=True))
        axes = ("ijk", rename["a"] + rename["c"], rename["b"] + rename["c"], "il")
        for point in p.points("u"):
            coordinates = dict(zip(p.axes["u"], point.indices, strict=True))
            for word, labels in zip(physical_words(p, point)[:4], axes, strict=True):
                assert word.indices == tuple(coordinates[a] for a in labels)
            updates += 1
        # Determine incidence independently by varying one coordinate at the origin.
        origin = dict.fromkeys(extents, 0)
        first = physical_words(p, p.point("u", **origin))[:4]
        weights = []
        for axis in extents:
            other = physical_words(p, p.point("u", **(origin | {axis: 1})))[:4]
            weights.append(sum(w for w, a, b in zip((2, 1, 1, 1), first, other, strict=True) if a != b))
        assert (min(weights) >= 3) == (rename["c"] == "l")
        covered += min(weights) >= 3
        declarations += 1
    assert (declarations, updates, covered) == (72, 3456, 24)
    print(f"Composed maps: {updates} consumer points; {covered} of {declarations} declarations covered.")


def check_projection_inequalities(*, shared):
    """Check the role cover and physical union budget on every nonempty consumer subset."""
    p = permuted_product("bca", "klj", True, dict.fromkeys("ijkl", 2), shared=shared)
    coefficient = 16 if shared else 4  # numerators (2,2,1) or (2,1,1,1), in thirds
    addresses = {}
    points = []
    for point in p.points("u"):
        points.append(tuple(1 << addresses.setdefault(word, len(addresses)) for word in physical_words(p, point)))
    images = [(0,) * 5]
    for subset in range(1, 1 << len(points)):
        # Add one point to a subset whose five address sets have already been counted.
        bit = subset & -subset
        image = tuple(a | b for a, b in zip(images[subset ^ bit], points[bit.bit_length()-1], strict=True))
        images.append(image)
        t, v, w, u, x = image
        nt, nv, nw, nu, nx = (bits.bit_count() for bits in image)
        local, incoming = (t | v | w | u).bit_count(), (t | x | u).bit_count()
        size = subset.bit_count()
        if shared:
            both = (v | w).bit_count()
            assert local == nt + both + nu and nv*nw <= both**2
        else:
            assert local == nt + nv + nw + nu
        assert incoming == nt + nx + nu
        assert size**3 <= nt**2 * nv * nw * nu and 3125*size**3 <= coefficient*local**5
        assert size**2 <= nt * nx * nu and 27*size**2 <= incoming**3
    label = "Shared" if shared else "Distinct"
    print(f"{label} factors: both cover inequalities and union budgets hold on all {len(images)-1:,} nonempty subsets.")


if __name__ == "__main__":
    for label, witness in (("Transposed product", transposed_product), ("Shared factors", shared_factors)):
        run, bounds = witness()
        print(f"{label}: {run.reads} reads + {run.writes} writes; peak {run.peak}; {run.updates} updates.")
        for bound in bounds:
            print(f"  Installed count at S={bound.capacity}, X={bound.budget}: {bound.value} | {bound.scope}")
    check_composed_maps()
    check_projection_inequalities(shared=False)
    check_projection_inequalities(shared=True)
