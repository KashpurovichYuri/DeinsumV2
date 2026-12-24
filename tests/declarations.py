"""Supply shared control declarations for the sequential analysis and replay tests."""

from deinsum import Access, Program, Statement


def fan_out():
    """Declare a matrix product read by two reductions over different axes."""
    return Program(dict(i=2, k=2, j=2), (
        Statement(Access("A", "ik"), Access("B", "kj"), Access("h", "ij"), "k"),
        Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j"),
        Statement(Access("h", "ij"), Access("v", "i"), Access("z", "j"), "i")), ("y", "z"))


def ritj(p, n):
    """Declare dense RI-TJ (Eq. 9) with supplied transformed integrals, p auxiliaries and n AOs."""
    return Program({"p": p, "i": n, "j": n}, (
        Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
        Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p"),
    ), ("J",))
