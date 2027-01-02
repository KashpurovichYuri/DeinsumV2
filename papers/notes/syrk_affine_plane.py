"""Replay a whole SYRK schedule using an affine-space partition of output pairs.

This is a research witness for the reduced, ordered triangular SYRK
declaration, not a general tiler or a claim about Cholesky. Run with
`python papers/notes/syrk_affine_plane.py` after package installation.
"""

from itertools import combinations, product
from math import isqrt

from deinsum import Move, Point, Word, replay, triangular_syrk, scaled_syrk


def lines(q, dimension=2):
    """Partition pairs of q**dimension rows into q-point affine lines, for prime q."""
    if type(q) is not int or q < 2 or any(q % d == 0 for d in range(2, isqrt(q)+1)):
        raise ValueError("q must be prime")
    if type(dimension) is not int or dimension < 2:
        raise ValueError("dimension must be at least two")
    # Each direction has its first nonzero coordinate normalized to one.
    # Each line has exactly one representative with that coordinate zero.
    def index(coords):
        return sum(c*q**(dimension-1-i) for i,c in enumerate(coords))

    for pivot in range(dimension):
        for tail in product(range(q), repeat=dimension-pivot-1):
            direction = (0,)*pivot + (1,) + tail
            for rest in product(range(q), repeat=dimension-1):
                base = rest[:pivot]+(0,)+rest[pivot:]
                yield tuple(sorted(index(tuple((a+t*b)%q for a,b in zip(base,direction)))
                                   for t in range(q)))


def trace(q, m, dimension=2):
    """Load one line's output pairs and stream its q factor words per level."""
    n = q**dimension
    p = triangular_syrk(m, n)
    for line in lines(q, dimension):
        pairs = tuple((i,j) for j,i in combinations(line, 2))
        outputs = tuple(Word("C", pair) for pair in pairs)
        for word in outputs:
            yield Move("load", word)
        for k in range(m):
            factors = tuple(Word("A", (i,k)) for i in line)
            for word in factors:
                yield Move("load", word)
            for i,j in pairs:
                yield p.point("C", i=i, j=j, k=k)
            for word in factors:
                yield Move("drop", word)
        for word in outputs:
            yield Move("store", word)
            yield Move("drop", word)
    for i in range(n):
        word = Word("C", (i,i))
        yield Move("load", word)
        for k in range(m):
            factor = Word("A", (i,k))
            yield Move("load", factor)
            yield p.point("C", i=i, j=i, k=k)
            yield Move("drop", factor)
        yield Move("store", word)
        yield Move("drop", word)


def counts(q, m, dimension=2):
    """Predict peak, factor loads, output loads and stores independently of replay."""
    n = q**dimension
    return q*(q+1)//2, m*(n*(n-1)//(q-1)+n), n*(n+1)//2, n*(n+1)//2


def scaled_trace(q, m, dimension=2):
    """Replay the source scaling pass and alpha/beta scalar input words."""
    n = q**dimension
    p, reduced = scaled_syrk(m,n), triangular_syrk(m,n)
    beta,alpha=Word("beta",()),Word("alpha",())
    yield Move("load",beta)
    for i in range(n):
        for j in range(i+1):
            word=Word("C",(i,j))
            yield Move("load",word)
            yield Point("scale",(i,j))
            yield Move("store",word)
            yield Move("drop",word)
    yield Move("drop",beta)
    yield Move("load",alpha)
    for op in trace(q,m,dimension):
        if isinstance(op,Point):
            coords=dict(zip(reduced.axes[op.statement],op.indices,strict=True))
            yield Point("product",tuple(coords[a] for a in p.axes["product"]))
        else:
            yield op
    yield Move("drop",alpha)


def scaled_counts(q,m,dimension=2):
    """Add the scaling pass and two scalar loads to the reduced witness."""
    capacity,factors,loads,stores=counts(q,m,dimension)
    return capacity+1,factors+2*loads+2,2*stores


def main():
    """Compare finite witness traffic, the certified bound and the printed leading term."""
    from deinsum import analyze_projections
    for q in (2,3,5,7):
        n = q*q
        p = triangular_syrk(n,n)
        capacity, factors, loads, stores = counts(q,n)
        result = replay(p,None,capacity,trace(q,n),recomputation=False)
        assert (result.peak, result.reads, result.writes) == (capacity,factors+loads,stores)
        lower = analyze_projections(p).finite_bound(capacity).value
        assert lower <= result.traffic
        print(f"q={q}: N=M={n}, S={capacity}, lower={lower}, witness={result.traffic}, "
              f"witness/paper leading term={result.traffic*capacity**.5/n**3:.5f}")
        full_capacity,reads,writes=scaled_counts(q,n)
        print(f"  full scaling+scalar source witness: S={full_capacity}, Q={reads+writes}, "
              f"Q/paper={((reads+writes)*full_capacity**.5/n**3):.5f}")


if __name__ == "__main__":
    main()
