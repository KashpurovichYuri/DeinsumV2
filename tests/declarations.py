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
