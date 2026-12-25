"""Share the sequential controls' declarations between the notes and the replay tests."""

from deinsum import Access, Program, Statement


def ritj(p, n):
    """Declare dense RI-TJ (Eq. 9) with supplied transformed integrals E, p auxiliaries and n AOs."""
    return Program({"p": p, "i": n, "j": n}, (
        Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
        Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p"),
    ), ("J",))


def four_axis():
    """Declare a product reduced by its only reader over four axes of equal reference side."""
    return Program(dict(i=2, j=2, k=2, h=2, m=8, l=4), (
        Statement(Access("v", "jhl"), Access("w", "kml"), Access("x", "jkhml"), ""),
        Statement(Access("t", "ijkhm"), Access("x", "jkhml"), Access("u", "il"), "jkhm"),
    ), ("u",))
