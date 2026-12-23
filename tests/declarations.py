"""Supply shared control declarations for the sequential analysis and replay tests."""

from deinsum import Access, Program, Statement


def ritj(p, n):
    """Declare dense RI-TJ (Eq. 9) with supplied transformed integrals, p auxiliaries and n AOs."""
    return Program({"p": p, "i": n, "j": n}, (
        Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
        Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p"),
    ), ("J",))
