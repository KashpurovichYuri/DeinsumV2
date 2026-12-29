"""Supply the declarations and the plain-loop references the tests share."""

from fractions import Fraction
import re

from deinsum import Access, Point, Program, Statement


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


def factorization_reference(A, upper):
    """Subtract the products of LU's nest from A by plain loops, k outermost and i, j trailing it: A[i,j] -= A[i,k]·A[k,j] for k < i and k < j, or over Cholesky's triangle k < j <= i where ``upper`` is false."""
    A = [row[:] for row in A]
    n = len(A)
    for k in range(n):
        for i in range(k + 1, n):
            for j in range(k + 1, n if upper else i + 1):
                A[i][j] -= A[i][k] * A[k][j]
    return A


def stencil_reference(A, B):
    """Run the paper's Example 1 by plain loops, t outermost and i inside it, in exact rationals: A[i,t+1] = (A[i-1,t] + A[i,t] + A[i+1,t])/3 + B[i] for 1 <= t < T and t <= i < N-t."""
    A = [row[:] for row in A]
    n, t = len(A), len(A[0]) - 1
    for time in range(1, t):
        for i in range(time, n - time):
            A[i][time + 1] = Fraction(A[i - 1][time] + A[i][time] + A[i + 1][time], 3) + B[i]
    return A


def floor_by_walk(program):
    """Count the compulsory floor by walking the updates in loop order and tracking each address's version: an input address a read finds at version 0 is charged one read, and each address of a final output that an update writes one store.

    The walk is the floor's rule itself: every read of an update, the
    accumulator's implicit one included, is charged where the address is
    still at version 0, an input's value, whichever statement or access
    reads it; a written address is charged once more where its array is a
    final output. It visits the updates, so it is a reference for tiny
    declarations, not the floor's own count.
    """
    version = {}
    reads, stores = set(), set()
    for name in program.statements:
        statement = program.statements[name]
        for q in program.points(name):
            words = program.words(q)
            touched = list(words[:-1])
            if statement.accumulates and not statement.lists_output:
                touched.append(words[-1])  # The accumulator a statement reads implicitly.
            reads.update(word for word in touched if word.array in program.inputs and version.get(word, 0) == 0)
            version[words[-1]] = version.get(words[-1], 0) + 1
            if words[-1].array in program.outputs:
                stores.add(words[-1])
    return len(reads) + len(stores)


def own_array_declaration(random, assign=False):
    """Declare at random a statement that reads the array it writes through another access than its listed output, and return its pieces for a test to enumerate before it constructs: s[...] += s[...]·b, or s[...] = s[...] + b where ``assign`` holds.

    The output's axes are a subset of the axes, all of them where the
    statement assigns, since an assignment has no reduction axis, with
    random offsets in 0..1 and a random loop order and bounds; the other
    access maps the output's axes in another order, each axis keeping its
    offset, so it is a transposed access, or a shifted one where the
    permutation is the identity. The array's shape gives each dimension
    two addresses beyond the larger of the two extents that reach it
    through the two accesses, which keeps every offset access inside it at
    both ends. A transposed read meets the address its update writes on a
    near-diagonal of the nest, the shape whose charge no image carries and
    the floor visits the array's addresses for. Returns the statement, the
    extents, the read access, the loop order, the bounds and the array's
    shape.
    """
    axes = "ijk"[:random.randint(1, 3)]
    free = axes if assign else "".join(axis for axis in axes if random.random() < 0.6) or axes[0]
    reduction = "".join(axis for axis in axes if axis not in free)
    order = list(axes)
    random.shuffle(order)
    order = "".join(order)
    extents = {axis: random.randint(2, 4) for axis in axes}
    bounds = {axis: tuple(random_bound(random, order[:position], order) for _ in range(2)) for position, axis in enumerate(order) if random.random() < 0.5}
    output = Access("s", free, offsets=(1,) + tuple(random.choice((0, 1)) for _ in free[1:]))  # Some access offsets the array, whose shape is then stated.
    read = output
    while read == output:  # The other access is another one: the listed output's own access reads the previous step, not the array through another access.
        mapped = list(free)
        random.shuffle(mapped)
        offsets = tuple(output.offsets[free.index(axis)] for axis in mapped)  # Each axis keeps its offset, so a permuting read meets the address it writes on a near-diagonal.
        read = Access("s", "".join(mapped), offsets=tuple(1 - offset for offset in offsets) if "".join(mapped) == free else offsets)  # The identity permutes nothing: a shift instead.

    if assign:
        statement = Statement(output=output, operands=(read, Access("b", "")), reduction="", function=lambda other, scalar: other + scalar, order=order, bounds=bounds)
    else:
        statement = Statement(output=output, operands=(output, read, Access("b", "")), reduction=reduction, function=lambda previous, other, scalar: previous + other * scalar,
                              order=order, bounds=bounds)
    shape = tuple(max(extents[axis], extents[other]) + 2 for axis, other in zip(output.axes, read.axes, strict=True))
    return statement, extents, read, order, bounds, shape


def own_array_reader(random, assign=False):
    """Construct the declaration ``own_array_declaration`` describes, s updated in place and the only output; raise ``ValueError`` where it is refused: a bound that cannot be ordered, or a read whose first reader precedes its address's first update."""
    statement, extents, read, order, bounds, shape = own_array_declaration(random, assign)
    program = Program(extents, [statement], ("s",), in_place=("s",), shapes={"s": shape})
    return program, read, order, extents, bounds


def forward_reader(order, extents, bounds, output, read):
    """Tell by enumeration whether some point of a nest reads, through ``read``, an address whose first update follows it, and give the first such reader with that update in loop order, or ``None``.

    The points are the nest's by plain loops in ``order``. An address's
    updates are the points whose output access writes it, in that order; a
    reader is forward where the address has updates and it precedes their
    first, so it sees the input where the statement writes the address
    later. A reader that is itself the address's first update, as a listed
    output is at its first step, reads version 0 as a listed output does
    and is not forward.
    """
    points = nest_points(order, extents, bounds)
    updates = {}
    for position, coordinates in enumerate(points):
        updates.setdefault(selected(output.axes, output.offsets, dict(zip(order, coordinates, strict=True))), []).append(position)
    for position, coordinates in enumerate(points):
        written = updates.get(selected(read.axes, read.offsets, dict(zip(order, coordinates, strict=True))), ())
        if written and position < min(written):
            return coordinates, points[written[0]]
    return None


def selected(word_axes, offsets, coordinates):
    """Give the address an access selects at coordinates given per axis: each selected coordinate with its offset added."""
    return tuple(coordinates[axis] + offset for axis, offset in zip(word_axes, offsets, strict=True))


def producing_update(order, points, output, address, reader):
    """Give the last point of a nest, in its order, before the reader's whose output access writes an address, or ``None`` where none precedes it: the update whose version a read of the address at the reader sees.

    The nest is walked in its order and the walk stops at ``reader``, the
    reader's own coordinates in that order: an update after the reader
    writes a version the read cannot see.
    """
    producer = None
    for coordinates in points:
        if coordinates == reader:
            break
        if selected(output.axes, output.offsets, dict(zip(order, coordinates, strict=True))) == address:
            producer = coordinates
    return None if producer is None else Point("s", producer)
