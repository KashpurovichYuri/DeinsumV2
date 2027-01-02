"""Independently check the exact shared-factor and blocked-tile algebra.

Optional research script requiring SymPy; the engine and replay do
not import it. These checks manipulate the stated formulas, not
the discrete legality proof or the prime proximity theorem.
"""

import sympy as sp


def main():
    """Check the maximum of the role-union cap and the witness limits."""
    X,a,q=sp.symbols("X a q",positive=True)
    h=a*sp.sqrt((X-a)/2)
    arg=sp.solve(sp.diff(h,a),a)
    assert arg==[2*X/3]
    assert sp.simplify(h.subs(a,arg[0])-sp.sqrt(2)*(X/3)**sp.Rational(3,2))==0
    print("shared-factor cap:",sp.simplify(h.subs(a,arg[0])))
    S=q*(q+1)/2+1
    Q=q**5+4*q**4+2*q**2+2
    assert sp.limit(Q*sp.sqrt(S)/q**6,q,sp.oo)==sp.sqrt(2)/2
    print("full scaled SYRK / printed leading:",sp.sqrt(2)/2)
    t=sp.symbols("t",integer=True,nonnegative=True)
    panels=q**2
    b=q**2
    N=q**4
    cross=b**3*sp.summation(t**2,(t,0,panels-1))/q
    assert sp.limit(cross/(N**3/(3*q)),q,sp.oo)==1
    for term in (N**2*b,N**3/b,N**3/q**2):
        assert sp.limit(term/(N**3/q),q,sp.oo)==0
    print("Cholesky panel leading sum:",sp.factor(cross))
    assert sp.limit((3*q**5+q**4)/q**5,q,sp.oo)==3
    print("direct ordered contraction tile / lower leading: 3")


if __name__=="__main__":
    main()
