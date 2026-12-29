"""Census declarations the model accepts and check that ``analyze_io`` answers on each.

Run ``PYTHONPATH=src python papers/notes/report_census.py [--size N]
[--seed S]``; the default census of three hundred accepted declarations
takes a minute or two. The declarations on which the report once raised are
run first as named examples: an output updated in place through a shifted
access, a program with no input, a group whose every access is its own
intermediate and a ruled consumer that leaves part of its intermediate
unread; GEMM at two and at three, whose floor is claimed below the
capacity a trace first fits at and whose phase count from there; and a
scalar sum no order of the family fits below six words, none proved
impossible. Then random declarations are drawn until ``size`` are accepted,
those the model refuses being counted by their rule and those of more
prescribed updates than the work cap, or of more candidate orders than
the orders cap, set aside as slow to replay, and each is analyzed
at the capacities around the fewest words an update needs and at half and
all of the program's words. A report must answer, never raise; its bound is
at least the compulsory floor and never above a replayed candidate, which
replays again to its counts under the report's rule; a miss peaks above the
capacity; where the certificate names evidence that nothing runs at the
capacity, the floor is the bound. The exit status is nonzero when a report
raises, the declaration being printed for the ticket. The same-statement
shape of the model's census (``tests/declarations.py``) is drawn by a
generator of this program that follows the same recipe, so the exclusion
the ticket first wrote for it is lifted. The test suite runs the census at
a small size with a fixed seed.
"""

import argparse
from collections import Counter
from itertools import product
from random import Random
import traceback

from deinsum import Access, Candidate, Miss, NoFit, Program, Statement, Word, analyze_io, gemm, replay

AXES = "ijkl"
WORK_CAP = 400  # The census is of shapes: a declaration of more prescribed updates than this is set aside, its orders being slow to replay.
ORDERS_CAP = 400  # Likewise one whose family of candidate orders is larger than this.
EXAMPLES = (
    ("O[j+1] += sum_i A[i]*A[j], O in place of four words", Program({"i": 3, "j": 3}, [Statement(Access("A", "i"), Access("A", "j"), Access("O", "j", offsets=(1,)), "i")],
                                                                  ("O",), in_place=("O",), shapes={"O": (4,)})),
    ("x = x*x from the free zero, no input", Program({}, [Statement(output=Access("x", ""), operands=(Access("x", ""), Access("x", "")), reduction="", function=lambda a, b: a * b)], ("x",))),
    ("x[i] = x[i]*x[i], then y[i] = x[i] + x[i], the group with no entry", Program({"i": 3}, [
        Statement(output=Access("x", "i"), operands=(Access("x", "i"), Access("x", "i")), reduction="", function=lambda a, b: a * b),
        Statement(output=Access("y", "i"), operands=(Access("x", "i"),), reduction="", function=lambda a: a + a)], ("y",))),
    ("x[i,k] = A[i,k], then C[i,j] += x[i,k]*B[k,j] over k <= i", Program({"i": 3, "j": 3, "k": 3}, [
        Statement(output=Access("x", "ik"), operands=(Access("A", "ik"),), reduction="", function=lambda a: a),
        Statement(Access("x", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})], ("C",))),
    ("GEMM 2^3: no legal trace below three words, the phase count above the floor", gemm(2, 2, 2)),
    ("GEMM 3^3: the phase count claimed again from the first capacity a trace fits", gemm(3, 3, 3)),
    ("s = sum A[k]*B[l]: no trace of the family fits from three to five words, none proved impossible",
     Program({"k": 4, "l": 4}, [Statement(Access("A", "k"), Access("B", "l"), Access("s", ""), "kl")], ("s",))),
)


def spelled(program):
    """Spell a declaration as the census prints it: extents, each statement's accesses and form, the arrays in place, the shapes and the outputs."""
    statements = []
    for statement in program.statements.values():
        operands = ", ".join(f"{a.name}[{','.join(a.axes)}]" for a in statement.operands)
        statements.append(f"{statement.output.name}[{','.join(statement.output.axes)}]{'+=' if statement.accumulates else '='}({operands}) over {statement.reduction!r}"
                          + (f" order {statement.order}" if statement.order else "") + (f" bounds {dict(statement.bounds)}" if statement.bounds else ""))
    updated = tuple(name for name in program.statements if program.updates_in_place(name))
    shapes = {name: tensor.shape for name, tensor in program.tensors.items() if any(a.has_offsets for s in program.statements.values() for a in s.accesses if a.name == name)}
    return f"extents {dict(program.extents)}; {'; '.join(statements)}; in_place {updated}; shapes {shapes}; outputs {program.outputs}"


def random_bound(random, outer, axes):
    """Spell a random bound: signed outer axes, an extent of any axis and a constant that often falls outside the extent's range."""
    parts = [sign + axis for axis in outer if random.random() < 0.4 and (sign := random.choice("+-"))]
    if random.random() < 0.3:
        parts.append(random.choice("+-") + random.choice(axes).upper())
    constant = random.randint(-3, 5)
    if constant or not parts:
        parts.append("+" + str(constant) if constant >= 0 else str(constant))
    return "".join(parts).lstrip("+")


def own_array_declaration(random, assign):
    """Declare at random a statement that reads the array it writes through another access than its listed output, by the model's census's recipe; return the statement, the extents, the bounds and the array's shape.

    The output's axes are a subset of the axes, all of them where the
    statement assigns, with offsets in 0..1, a random loop order and
    bounds; the other access maps the output's axes in another order, each
    axis keeping its offset, a transposed access, or a shifted one where the
    permutation is the identity. The shape gives each dimension two
    addresses beyond the larger extent that reaches it, which keeps every
    offset access inside the array at both ends.
    """
    axes = AXES[:random.randint(1, 3)]
    free = axes if assign else "".join(axis for axis in axes if random.random() < 0.6) or axes[0]
    reduction = "".join(axis for axis in axes if axis not in free)
    order = list(axes)
    random.shuffle(order)
    order = "".join(order)
    extents = {axis: random.randint(2, 4) for axis in axes}
    bounds = {axis: tuple(random_bound(random, order[:position], order) for _ in range(2)) for position, axis in enumerate(order) if random.random() < 0.5}
    output = Access("s", free, offsets=(1,) + tuple(random.choice((0, 1)) for _ in free[1:]))
    read = output
    while read == output:
        mapped = list(free)
        random.shuffle(mapped)
        offsets = tuple(output.offsets[free.index(axis)] for axis in mapped)
        read = Access("s", "".join(mapped), offsets=tuple(1 - offset for offset in offsets) if "".join(mapped) == free else offsets)
    if assign:
        statement = Statement(output=output, operands=(read, Access("b", "")), reduction="", function=lambda other, scalar: other + scalar, order=order, bounds=bounds)
    else:
        statement = Statement(output=output, operands=(output, read, Access("b", "")), reduction=reduction, function=lambda previous, other, scalar: previous + other * scalar,
                              order=order, bounds=bounds)
    return statement, extents, bounds, tuple(max(extents[axis], extents[other]) + 2 for axis, other in zip(output.axes, read.axes, strict=True))


def own_array_program(random):
    """Declare a statement reading its own array, updated in place and the only output; the model's refusal propagates."""
    statement, extents, _, shape = own_array_declaration(random, random.random() < 0.5)
    return Program(extents, [statement], ("s",), in_place=("s",), shapes={"s": shape})


def random_statement(random, extents, name, layouts):
    """Declare at random one statement writing ``name``, over the axes of ``extents``.

    The statement takes the positional form or the general form of one to
    three operands, inputs, earlier outputs or its own output, a reduction,
    an output at an offset, a loop order and bounds. ``layouts`` records
    each array's axis selection, inputs' and outputs' alike, and gains this
    statement's; an earlier output is met through it. Returns the statement
    and whether its array is to be updated in place: an output written at an
    offset leaves addresses unwritten, and a ruled domain usually does.
    """
    axes = "".join(extents)
    rank = random.randint(0, min(len(axes), 3))
    free = "".join(random.sample(axes, rank))
    reduction = "".join(axis for axis in axes if axis not in free and random.random() < 0.4)
    order = list(free + reduction)
    random.shuffle(order)
    order = "".join(order)
    bounds = {axis: tuple(random_bound(random, order[:position], order) for _ in range(2)) for position, axis in enumerate(order) if random.random() < 0.3}
    shifted = bool(free) and random.random() < 0.15
    output = Access(name, free, offsets=(1,) * rank) if shifted else Access(name, free)
    layouts[name] = free

    def operand():
        """Pick one operand's access: an array met, an earlier output or an input, whose layout the statement's axes cover, or a new input over the statement's axes; offsets in 0..1 on either."""
        met = [array for array, layout in layouts.items() if array != name and set(layout) <= set(free + reduction)]
        if met and random.random() < 0.7:
            array = random.choice(met)
        else:
            array = f"a{len(layouts)}"
            layouts[array] = "".join(random.sample(free + reduction, random.randint(0, rank + len(reduction))))
        return Access(array, layouts[array], offsets=tuple(random.choice((0, 1)) for _ in layouts[array]) if random.random() < 0.25 else ())

    if not shifted and random.random() < 0.4:  # The positional form: two operands, the output never listed, no function.
        statement = Statement(operand(), operand(), output, reduction, order=order if random.random() < 0.3 else None, bounds=bounds)
    else:
        operands = [output] if random.random() < 0.08 else [operand() for _ in range(random.randint(1, 3))]
        if operands != [output] and not reduction and random.random() < 0.15:
            operands.append(output)  # The statement lists its output and assigns: its first version is the free zero.
        if reduction:
            statement = Statement(output=output, operands=(*operands, output), reduction=reduction, function=lambda *values: values[-1] + sum(values[:-1]),
                                  order=order if random.random() < 0.3 else None, bounds=bounds)
        else:
            statement = Statement(output=output, operands=tuple(operands), reduction="", function=lambda *values: sum(values),
                                  order=order if random.random() < 0.3 else None, bounds=bounds)
    return statement, shifted or (bool(bounds) and random.random() < 0.7)


def random_program(random):
    """Declare at random a program the model may accept or refuse: a statement reading its own array, or one to three statements chained through their outputs."""
    if random.random() < 0.25:
        return own_array_program(random)
    extents = {axis: random.choice((2, 3, 3, 4, 4, 5, 5, 6)) for axis in AXES[:random.randint(1, 4)]}
    layouts, statements, in_place, earlier = {}, [], [], []
    for index in range(random.randint(1, 3)):
        name = f"t{index}"
        statement, updated = random_statement(random, extents, name, layouts)
        statements.append(statement)
        earlier.append(name)
        if updated:
            in_place.append(name)
    # An array an access reads at an offset is wider than its output's image, so its unwritten addresses are kept by an update in place.
    in_place += [name for name in earlier if name not in in_place and any(a.name == name and a.has_offsets for statement in statements for a in statement.operands)]
    shapes = {}
    for array, layout in layouts.items():
        touched = [a for statement in statements for a in statement.accesses if a.name == array]
        if any(a.has_offsets for a in touched):
            shapes[array] = tuple(max(extents[axis] + a.offsets[d] for a in touched) for d, axis in enumerate(layout))
    outputs = (earlier[-1],) + tuple(name for name in earlier[:-1] if random.random() < 0.3)
    return Program(extents, statements, outputs, in_place=in_place, shapes=shapes)


def capacities(program):
    """List the capacities a declaration is analyzed at: one below and at the fewest words an update needs, half the program's words and all of them."""
    fewest = min(len(program.update_with_most_words(name)[1]) for name in program.statements)
    return sorted({max(0, fewest - 1), fewest, program.total_words // 2, program.total_words})


def refusal(error):
    """Name the rule a refusal cites: the first of its words the list below meets, else the start of its message."""
    text = str(error)
    rules = ("cannot order the bounds", "not a loop nest", "leaves", "no update of", "same-statement read", "needs a preceding producer", "lists", "loop order", "dimension",
             "shape", "reduction", "in_place", "outputs", "access", "statement", "axis", "bounds", "extent")
    return next((rule for rule in rules if rule in text), text.split(":")[0][:40])


def check(program, name, counts):
    """Analyze one declaration at its capacities and count what the report answered; return the evidence of a raise, or None."""
    fewest = min(len(program.update_with_most_words(member)[1]) for member in program.statements)
    for capacity in capacities(program):
        counts["reports"] += 1
        try:
            report = analyze_io(program, capacity)
            fallback = report.fallback
            chosen = report.candidate()
            certificate = report.certificate  # Read after the counting: where no order of the family fits, it names the miss.
            assert report.lower_bound >= certificate.compulsory, (report.lower_bound, certificate.compulsory)
            assert certificate.no_trace is None or (report.lower_bound, certificate.claimed) == (certificate.compulsory, "compulsory floor"), certificate
            if isinstance(fallback, Candidate):
                assert replay(program, None, capacity, fallback.order.trace(program), report.strategies[0].certificate.rule) == fallback.counted
            else:
                assert fallback.counted.peak > capacity, fallback
            if isinstance(chosen, Candidate):
                assert report.lower_bound <= chosen.counted.traffic, (report.lower_bound, chosen.counted)
                assert replay(program, None, capacity, report.candidate_trace(), report.recomputation) == chosen.counted
            elif isinstance(chosen, NoFit):
                assert all(miss.counted.peak > capacity for miss in chosen.misses) and isinstance(certificate.no_trace, Miss), chosen
            else:
                assert len(chosen.words) > capacity and certificate.no_trace is chosen, chosen
        except Exception:
            return f"{name}: {spelled(program)} at {capacity} words\n{traceback.format_exc()}"
        counts["fallback", type(fallback).__name__] += 1
        counts["candidate", type(chosen).__name__] += 1
        counts["claim", certificate.claimed] += 1
        if certificate.no_trace is not None:
            counts["no trace", type(certificate.no_trace).__name__] += 1
        counts["below the fewest words"] += capacity < fewest
    return None


def kinds(program):
    """Name the features an accepted declaration holds, for the census's tally."""
    found = set()
    for name, statement in program.statements.items():
        if any(a.has_offsets for a in statement.accesses):
            found.add("offsets")
        if len(statement.operands) > 2:
            found.add("several operands")
        elif len(statement.operands) == 1:
            found.add("one operand")
        if statement.bounds:
            found.add("ruled domain")
        if program.updates_in_place(name):
            found.add("update in place")
        if program.same_statement_reads(name):
            found.add("same-statement read")
        if statement.accumulates and not statement.lists_output:
            found.add("positional form")
    if not program.inputs:
        found.add("no input")
    if program.intermediates:
        found.add("intermediate")
        if any(program.uses_of(Word(name, indices)) == 0 for name in program.intermediates for indices in product(*(range(n) for n in program.tensors[name].shape))):
            found.add("unread intermediate")
    if len(program.statements) > 1:
        found.add("several statements")
    return found


def examples(counts):
    """Run the named declarations the report once raised on; return the evidence of a raise, or None."""
    for name, program in EXAMPLES:
        raised = check(program, name, counts)
        if raised:
            return raised
    return None


def draws(size, seed, counts):
    """Draw random declarations until ``size`` are accepted and within the work and orders caps, the refusals counted by their rule; return the evidence of a raise, or None."""
    random = Random(seed)
    while counts["accepted"] < size:
        counts["drawn"] += 1
        try:
            program = random_program(random)
        except ValueError as error:
            counts["refused", refusal(error)] += 1
            continue
        if program.work > WORK_CAP:
            counts["set aside", "above the work cap"] += 1
            continue
        if sum(len(family.orders) for family in analyze_io(program, 0).strategies) > ORDERS_CAP:
            counts["set aside", "above the orders cap"] += 1
            continue
        counts["accepted"] += 1
        counts["statements", len(program.statements)] += 1
        for kind in kinds(program):
            counts["kind", kind] += 1
        raised = check(program, f"draw {counts['drawn']}", counts)
        if raised:
            return raised
    return None


def tally(counts, prefix):
    """Spell the counts under one prefix as ``name count`` entries, the larger count first and the name's order breaking ties."""
    entries = sorted(((key[1], value) for key, value in counts.items() if isinstance(key, tuple) and key[0] == prefix), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{name} {value}" for name, value in entries)


def set_aside(counts):
    """Count the draws set aside above the work cap or the orders cap."""
    return sum(value for key, value in counts.items() if isinstance(key, tuple) and key[0] == "set aside")


def main(argv=None):
    """Run the census with the size and seed given, print its counts and return the exit status: nonzero where a report raised."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=300, help="the number of accepted declarations to analyze")
    parser.add_argument("--seed", type=int, default=2026, help="the random seed")
    args = parser.parse_args(argv)
    counts = Counter()
    raised = examples(counts)
    print(f"examples {len(EXAMPLES)}, reports {counts['reports']}, {'a report raised' if raised else 'no raise'}")
    if raised is None:
        raised = draws(args.size, args.seed, counts)
    print(f"census: seed {args.seed}, {counts['accepted']} accepted of {counts['drawn']} drawn, {counts['drawn'] - counts['accepted'] - set_aside(counts)} refused: "
          f"{tally(counts, 'refused')}; set aside: {tally(counts, 'set aside')}")
    print(f"  statements per declaration: {tally(counts, 'statements')}; features: {tally(counts, 'kind')}")
    print(f"  reports {counts['reports']}, of which below the fewest words an update needs {counts['below the fewest words']}; claims: {tally(counts, 'claim')}; "
          f"no trace fits: {tally(counts, 'no trace')}")
    print(f"  fallback: {tally(counts, 'fallback')}; candidate: {tally(counts, 'candidate')}")
    if raised:
        print("A REPORT RAISED\n" + raised)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
