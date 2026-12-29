"""Share the random declaration generators between the notes and the tests."""

from deinsum import Access, Statement


def random_bound(random, outer, axes):
    """Spell a random bound: signed outer axes, an extent of any axis and a constant that often falls outside the extent's range."""
    parts = [sign + axis for axis in outer if random.random() < 0.4 and (sign := random.choice("+-"))]
    if random.random() < 0.3:
        parts.append(random.choice("+-") + random.choice(axes).upper())
    constant = random.randint(-3, 5)
    if constant or not parts:
        parts.append("+" + str(constant) if constant >= 0 else str(constant))
    return "".join(parts).lstrip("+")


def own_array_declaration(random, assign=False):
    """Declare at random a statement that reads the array it writes through another access than its listed output, and return its pieces for a caller to enumerate before it constructs: s[...] += s[...]·b, or s[...] = s[...] + b where ``assign`` holds.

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
