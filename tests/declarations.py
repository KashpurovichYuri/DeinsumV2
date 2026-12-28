"""Supply the declarations and the plain-loop references the tests share."""

import re

from deinsum import Access, Program, Statement


def entries(shape, salt):
    """Build a nested list of signed integers from each address and a salt, without the package."""
    def build(prefix):
        """Fill the array at one prefix of indices over the next extent."""
        if len(prefix) == len(shape):
            value = salt + sum((index + 2) * (position + 3) ** 2 for position, index in enumerate(prefix))
            return value % 19 - 9
        return [build((*prefix, index)) for index in range(shape[len(prefix)])]
    return build(())


def triangular_product(A, B):
    """Multiply a triangular matrix by a rectangular one by plain nested loops, C[i,j] = Σₖ₌₀ⁱ A[i,k]·B[k,j], TRMM's reference."""
    return [[sum(A[i][k] * B[k][j] for k in range(i + 1)) for j in range(len(B[0]))] for i in range(len(A))]


def term_value(bound, coordinates, extents):
    """Evaluate a declared bound by plain arithmetic: a sum of signed axes, of extents spelled in uppercase and of integers."""
    if type(bound) is int:
        return bound
    return sum((-1 if term[0] == "-" else 1) * (extents[term[-1].lower()] if term[-1].isupper() else coordinates[term[-1]] if term[-1].islower() else int(term.lstrip("+-")))
               for term in re.findall(r"[+-]?[^+-]+", bound))


def nest_points(axes, extents, bounds):
    """List the points of a nest by plain loops over ``axes`` in that order, each axis from its lower to its upper bound as declared, cut to its extent."""
    points = []

    def loop(level, coordinates):
        """Run the axis at ``level`` over its clipped range and the axes inside it."""
        if level == len(axes):
            points.append(tuple(coordinates[axis] for axis in axes))
            return
        axis = axes[level]
        lower, upper = bounds.get(axis, (0, extents[axis]))
        for value in range(max(0, term_value(lower, coordinates, extents)), min(term_value(upper, coordinates, extents), extents[axis])):
            coordinates[axis] = value
            loop(level + 1, coordinates)

    loop(0, {})
    return points


def random_bound(random, outer, axes):
    """Spell a random bound: signed outer axes, an extent of any axis and a constant that often falls outside the extent's range."""
    parts = [sign + axis for axis in outer if random.random() < 0.4 and (sign := random.choice("+-"))]
    if random.random() < 0.3:
        parts.append(random.choice("+-") + random.choice(axes).upper())
    constant = random.randint(-3, 5)
    if constant or not parts:
        parts.append("+" + str(constant) if constant >= 0 else str(constant))
    return "".join(parts).lstrip("+")


# The ruled controls' statements, as the tests declare them at extents of their own where the kernels bind them.
TRMM = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})  # C[i,j] = Σ_{k<=i} A[i,k]·B[k,j].
TRIANGULAR_SUM = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i+1")})  # s[i] = Σ_{j<=i} a[i,j]·b[j].
UNEVEN_SPLIT = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i+W")})  # s[i] = Σ_{j<i+W} a[i,j]·b[j], the clip at N cutting it.
SHORT_INNER = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i-2")})  # s[i] = Σ_{j<i-2} a[i,j]·b[j], empty at i < 3.
TRAILING_SQUARE_SUM = Statement(Access("a", "ijk"), Access("b", "ijk"), Access("u", ""), "ijk", order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")})  # u = Σ over i, j > k of a[i,j,k]·b[i,j,k], a scalar sum over LU's nest.
# Other ruled shapes the tests share, which no kernel declares.
INSIDE_OUT_TRIANGLE = Statement(Access("a", "ki"), Access("b", "k"), Access("s", "i"), "k", order="ki", bounds={"i": (0, "k+1")})  # s[i] = Σ_{k>=i} a[k,i]·b[k]: TRMM's triangle with its nest turned inside out, the reduction outermost and the output axis inside it, bounded by it.
BAND = Statement(Access("a", "ki"), Access("b", "k"), Access("y", "i"), "k", order="ki", bounds={"i": ("k-W", "k+W+1")})  # y[i] = Σ_{|k-i|<W} a[k,i]·b[k], a band of the same nest.
UNORDERABLE_BOUNDS = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": ("j+1", "i-j+1")})  # k from j+1 to i-j+1: which bound wins depends on i-2j, a condition on two axes that no bound on one of them gives.


def trailing_square_product(n):
    """Declare LU's trailing-square product in place, U[i,j] = Σₖ A[i,k]·A[k,j] over i, j > k, in LU's nest kij: the output axes are bounded by the chain axis."""
    update = Statement(Access("A", "ik"), Access("A", "kj"), Access("U", "ij"), "k", order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")})
    return Program({"i": n, "j": n, "k": n}, [update], ("U",), in_place=("U",))


def three_tap_window(n):
    """Declare the three-tap window O[i-1] = I[i-1] + I[i] + I[i+1] over 0 < i < N-1: the rule keeps the shifted reads inside I, and O of N-2 words has every address written."""
    window = Statement(output=Access("O", "i", offsets=(-1,)), operands=(Access("I", "i", offsets=(-1,)), Access("I", "i"), Access("I", "i", offsets=(1,))),
                       reduction="", function=lambda a, b, c: a + b + c, bounds={"i": (1, "I-1")})
    return Program({"i": n}, [window], ("O",), shapes={"I": (n,), "O": (n - 2,)})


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
