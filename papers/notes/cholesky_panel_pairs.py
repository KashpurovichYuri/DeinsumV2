"""Check a panel Cholesky witness with transversal pair tiles.

This is a research schedule for the ordered lower Cholesky declaration,
not a generic optimizer or a trace obtained from the original DaCe
estimator. The analytic count bounds traffic without enumerating updates.
"""

from itertools import combinations
from math import isqrt

from deinsum import Move, Point, Word, ordered_cholesky


def _next_prime(n):
    """Find a prime at least n for the transversal arrangement."""
    while any(n%d==0 for d in range(2,isqrt(n)+1)):
        n+=1
    return n


def _groups(start,n,q):
    """Divide the trailing rows into at most q prime-sized groups."""
    remaining=n-start
    if remaining<q*q:
        return None,(range(start,n),)
    m=_next_prime((remaining+q-1)//q)
    return m,tuple(range(a,min(a+m,n)) for a in range(start,n,m))


def _shape(n,q,panel):
    """Validate the schedule sizes and sufficient pair-tile capacity."""
    if any(type(x) is not int or x<1 for x in (n,q,panel)) or q<2:
        raise ValueError("require positive N, panel width and q>=2")
    capacity=q*(q+1)//2
    side=isqrt(capacity+1)-1
    return capacity,side


def _pairs(start,n,q,side):
    """Partition all trailing lower-triangular addresses exactly once.

    Across groups use slopes/intercepts in the prime field. Within each
    group use ordinary clipped lower-triangular square tiles. Small
    trailing domains use only square tiles.
    """
    m,groups=_groups(start,n,q)
    if m is not None:
        for slope in range(m):
            for intercept in range(m):
                rows=tuple(g.start+slot for index,g in enumerate(groups)
                           if (slot:=(intercept+index*slope)%m)<len(g))
                if len(rows)>1:
                    yield tuple((i,j) for j,i in combinations(rows,2))
    for group in groups:
        blocks=tuple(range(a,min(a+side,group.stop)) for a in range(group.start,group.stop,side))
        for i,rows in enumerate(blocks):
            for cols in blocks[:i+1]:
                yield tuple((r,c) for r in rows for c in cols if c<=r)


def panel_pair_trace(n,q,panel):
    """Perform panel writers in order and defer only the trailing triangle."""
    _,side=_shape(n,q,panel)
    p=ordered_cholesky(n)

    def point(name,**coords):
        """Spell a legal point in the original declaration's coordinate order."""
        return Point(name,tuple(coords[a] for a in p.axes[name]))

    def one(name,dest,words,**coords):
        """Load, execute, store and drop a single panel update."""
        for w in dict.fromkeys(words):
            yield Move("load",w)
        yield point(name,**coords)
        yield Move("store",dest)
        for w in dict.fromkeys(words):
            yield Move("drop",w)

    for start in range(0,n,panel):
        end=min(start+panel,n)
        # Normalize each panel column; update only columns of this
        # panel. No later column is needed before the panel completes.
        for k in range(start,end):
            pivot=Word("A",(k,k))
            yield from one("sqrt",pivot,(pivot,),k=k)
            for i in range(k+1,n):
                dest=Word("A",(i,k))
                yield from one("divide",dest,(dest,pivot),i=i,k=k)
            for j in range(k+1,end):
                for i in range(j,n):
                    dest=Word("A",(i,j))
                    yield from one("update",dest,(dest,Word("A",(i,k)),Word("A",(j,k))),
                                   i=i,j=j,k=k)
        # Values at (i,k) for k in this panel are terminal. Every
        # remaining destination chain executes the panel k in order.
        for pairs in _pairs(end,n,q,side):
            outputs=tuple(Word("A",pair) for pair in pairs)
            rows=tuple(sorted({i for pair in pairs for i in pair}))
            for w in outputs:
                yield Move("load",w)
            for k in range(start,end):
                factors=tuple(Word("A",(i,k)) for i in rows)
                for w in factors:
                    yield Move("load",w)
                for i,j in pairs:
                    yield point("update",i=i,j=j,k=k)
                for w in factors:
                    yield Move("drop",w)
            for w in outputs:
                yield Move("store",w)
                yield Move("drop",w)


def panel_pair_counts(n,q,panel):
    """Return sufficient peak, read bound and exact store count.

    A real row belongs to m transversal lines, but we can skip lines
    with <2 real rows. Within a group each row is used in one tile per
    partner block. Panel operations have exactly the stated loads.
    """
    capacity,side=_shape(n,q,panel)
    reads=n+2*(n*(n-1)//2)
    writes=n+n*(n-1)//2
    for start in range(0,n,panel):
        end=min(start+panel,n)
        depth=end-start
        # Panel update count sum_{j=start+1}^{end-1}(j-start)*(n-j).
        r=depth-1
        diagonal=r*(r+1)//2
        work=(n-start)*diagonal-r*(r+1)*(2*r+1)//6
        reads+=3*work-diagonal
        writes+=work
        remaining=n-end
        m,groups=_groups(end,n,q)
        pairs=remaining*(remaining+1)//2
        reads+=pairs
        writes+=pairs
        if m is not None:
            reads+=depth*remaining*m
        reads+=depth*sum(len(g)*((len(g)+side-1)//side) for g in groups)
    return capacity,reads,writes


def main():
    """Replay small controls and print the predicted and actual counts."""
    from deinsum import analyze_ordered_projections, replay_ordered
    for n,q,b in ((12,3,2),(20,4,5),(28,4,8)):
        p=ordered_cholesky(n)
        s,r,w=panel_pair_counts(n,q,b)
        run=replay_ordered(p,None,s,panel_pair_trace(n,q,b))
        proof=analyze_ordered_projections(p,"update")
        assert run.peak<=s and run.reads<=r and run.writes==w
        assert proof.finite_bound(s).value<=run.traffic
        print(f"N={n}, q={q}, panel={b}: S={s}, Q={run.traffic}, upper={r+w}")


if __name__=="__main__":
    main()
