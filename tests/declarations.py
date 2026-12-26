"""Supply the declarations the sequential analysis and replay tests share."""

from deinsum import Access, Program, Statement


def fan_out():
    """Declare a matrix product read by two reductions over different axes."""
    return Program(dict(i=2, k=2, j=2), (
        Statement(Access("A", "ik"), Access("B", "kj"), Access("h", "ij"), "k"),
        Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j"),
        Statement(Access("h", "ij"), Access("v", "i"), Access("z", "j"), "i")), ("y", "z"))


def rank_one_in_place():
    """Declare A[i,j] += u[i]·v[j] in place on the input A, A the only output."""
    update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
    return Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",))


def read_then_update_in_place():
    """Declare y[i] = Σⱼ A[i,j]·w[j], then A[i,j] += u[i]·v[j] in place on the input A, both results stored."""
    reader = Statement(Access("A", "ij"), Access("w", "j"), Access("y", "i"), "j")
    update, = rank_one_in_place().statements.values()
    return Program({"i": 2, "j": 2}, [reader, update], ("y", "A"), in_place=("A",))
