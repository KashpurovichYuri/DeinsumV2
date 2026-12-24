"""Print the tables of research note 5 and check its statements by integer arithmetic.

Run ``PYTHONPATH=src python papers/notes/strongest_budget.py``; add
``--all`` to replay the family of box orders at 8^4, which takes about a
minute, and to time the vertex enumeration at each size. Each table of the
note is printed from the installed code, and beside it the same quantity is
recomputed here without the package's stopping rule: a full scan of the
budgets and an integer-only skip. The last section prints the family of box
orders that the report selects, at a size that replays in seconds, and
checks note 4's winning order trace for trace against the hand schedule.
"""

import argparse
from fractions import Fraction
from math import ceil, comb, exp, log
from time import perf_counter

from deinsum import (
    BOX_SIDE, Access, BoxOrder, Program, Statement, WorkCap, analyze_io, least_cost, mttkrp, optimal_cover, phase_bound,
    phase_bounds, recompute_x_in_box, replay, tile_constants,
)

HALF = WorkCap.from_weights((Fraction(1, 2),) * 3)
SQUARE = WorkCap.from_weights((Fraction(1), Fraction(1, 2)))
FUSED = WorkCap.from_weights((Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))
LINEAR = WorkCap.from_weights((Fraction(1, 2), Fraction(1, 2)))
FOUR_TERMS = ((1, 1, 0, 0), (0, 0, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1))


def scan(S, W, caps, artificial=0):
    """Scan all budgets through the first whose cap holds the work; maximize before applying the floor."""
    best, budgets, x, evaluations = -artificial, [], S + 1, 0
    while True:
        cap = sum(limit.floor(x) for limit in caps)
        if not cap:
            x += 1
            continue
        value = (x - S) * (ceil(Fraction(W, cap)) - 1) - artificial
        evaluations += 1
        if value > best:
            best, budgets = value, [x]
        elif value == best:
            budgets.append(x)
        if cap >= W:
            return best, budgets, evaluations
        x += 1


def skip(S, W, caps, artificial=0):
    """Skip through twice the budget when none can improve the best term; return the maximum and evaluation count."""
    best, x, evaluations = -artificial, S + 1, 0
    while True:
        cap = sum(limit.floor(x) for limit in caps)
        if not cap:
            x += 1
            continue
        phases = ceil(Fraction(W, cap)) - 1
        best = max(best, (x - S) * phases - artificial)
        evaluations += 1
        if cap >= W:
            return best, evaluations
        if (2 * x - S) * phases - artificial <= best:
            x = 2 * x + 1
        else:
            x += 1


def cover_table(timed):
    """Print Part A's controls: two optimal vertices with their midpoint, the matrix square charged by tensor, and the enumeration's size."""
    print("Part A. Covers, their exponents and the constants of their caps")
    for n in (3, 4, 6, 8):
        cycle = tuple(tuple(int(a in (m, (m + 1) % n)) for a in range(n)) for m in range(n))  # Each access reads two axes in a cycle.
        seconds = ""
        if timed:
            started = perf_counter()
            cover = optimal_cover(cycle)
            seconds = f", {cover.exponent} by vertex enumeration in {perf_counter() - started:.1f} s"
        print(f"  {n} accesses and {n} axes: {2 * comb(2 * n, n)} systems{seconds}")
    for weights in [(Fraction(1), Fraction(1), 0, 0), (Fraction(1, 2),) * 4]:
        alpha = sum(weights)
        entropy = -sum(w / alpha * log(w / alpha) for w in weights if w)
        cap = WorkCap.from_weights(weights)
        print(f"  ab + cd + ac + bd <= X, weights {tuple(str(w) for w in weights)}: exponent {alpha}, entropy {entropy:.4f}, "
              f"constant exp(-alpha H) = {exp(-alpha * entropy):.4f}, cap at X=4: {cap.floor(4)}, at X=16: {cap.floor(16)}")
    cover = optimal_cover(FOUR_TERMS)
    a, b, c, d = 2, 2, 2, 2  # Attained at X = 16: a*b + c*d + a*c + b*d = 16 <= 16 and a*b*c*d = 16.
    print(f"  the default keeps {tuple(str(w) for w in cover.weights)} (proposed by {cover.proposer}); the tile of side 2 at X=16 "
          f"reads {a * b + c * d + a * c + b * d} words and does {a * b * c * d} updates")
    print(f"  matrix square: charged (A 1, C 1/2); cap at X=24: {SQUARE.floor(24)}; charging the two reads of A as disjoint "
          f"addresses would give {HALF.floor(24)}")
    print(f"  tile constants of the four-term cover: {tile_constants(cover)}")


def stopping_table():
    """Compare the stopping rule with the scan and the skip on the note's controls."""
    # At S=1 the cap is zero at X=2. X=3 is the one budget whose term is evaluated, and there the cap first holds the work.
    assert scan(1, 1, (HALF,)) == (0, [3], 1)
    assert skip(1, 1, (HALF,)) == (0, 1)
    print("Part B. Budgets evaluated: the package's rule | the full scan | the integer-only skip")
    once, mixed, _ = phase_bounds(mttkrp(8, 8, 8, 8), "u", 8)
    controls = [
        ("GEMM 8^3", phase_bound(8, 512, (HALF,), floor=192), 512, (HALF,)),
        ("GEMM 8^3", phase_bound(32, 512, (HALF,), floor=192), 512, (HALF,)),
        ("GEMM 64^3", phase_bound(64, 64**3, (HALF,)), 64**3, (HALF,)),
        ("GEMM 128^3", phase_bound(128, 128**3, (HALF,)), 128**3, (HALF,)),
        ("square 2(X/3)^(3/2)", phase_bound(8, 512, (SQUARE,), floor=128), 512, (SQUARE,)),
        ("MTTKRP, each x once", once, 4096, (HALF,)),
        ("MTTKRP, mixed", mixed, 4096, (FUSED, HALF)),
        ("linear X/2", phase_bound(8, 512, (LINEAR,)), 512, (LINEAR,)),
    ]
    for name, bound, work, caps in controls:
        term, budgets, scanned = scan(bound.capacity, work, caps, bound.artificial)
        other, skipped = skip(bound.capacity, work, caps, bound.artificial)
        print(f"  {name}, S={bound.capacity}: term {bound.term} at X={bound.budget} by {bound.stop.rule}, "
              f"{bound.stop.evaluated} | {scanned} | {skipped}; scan maximizers {budgets}; bound {bound.value}")
        assert term == other == bound.term and bound.budget in budgets, name
        assert max(bound.compulsory, term) == bound.value, name


def bijection_table():
    """Check Part C: a statement in bijection with one operand exceeds its floor only at three words, by the stated condition."""
    print("Part C. RI-TJ: V[p] = sum_ij E[p,i,j] D[i,j], then J[i,j] = sum_p E[p,i,j] V[p]")
    for p, n in [(2, 32), (4, 8), (5, 4), (5, 5), (8, 2), (8, 8), (17, 8), (32, 8), (32, 32)]:
        program = Program({"p": p, "i": n, "j": n}, (
            Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
            Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p")), ("J",))
        W = p * n * n
        floor = p * n * n + 2 * n * n
        predicted = max(floor, 3 * (ceil(Fraction(W, 2)) - 1) - p)
        # V is an intermediate, so its count assumes it is made once: the strict rule claims it, the default rule keeps the floor.
        strict = analyze_io(program, capacity=3, recomputation=False)
        count = strict.certificate.groups[0].counts[0]
        at_three, at_four = strict.lower_bound, analyze_io(program, capacity=4, recomputation=False).lower_bound
        condition = (p - 4) * n * n > 2 * p + 6 - 3 * (W % 2)
        print(f"  p={p}, n={n}: floor {floor}; V's strongest count at S=3 is {count.value} at X={count.budget}, so the strict rule "
              f"claims {at_three}, {'above' if at_three > floor else 'at'} the floor, parity-adjusted condition {condition}; "
              f"at S=4 the claim is {at_four}")
        assert count.value == at_three == predicted and at_four == floor and (at_three > floor) == condition
        assert analyze_io(program, capacity=3).lower_bound == floor


def winners(program, capacities):
    """Measure each distinct order once, then replay each winner at its own capacity."""
    measured = []
    rows = {}
    for capacity in capacities:
        report = analyze_io(program, capacity)
        # Preserve the report's tie order and the reference boxes offered at this S.
        reuse, again = report.strategies
        fitting = []
        assert all(order in again.orders for order in reuse.orders)
        for strategy in report.strategies:
            for order in strategy.orders:
                if strategy is again and order in reuse.orders:
                    continue
                run = next((result for previous, result in measured if previous == order), None)
                if run is None:
                    run = replay(program, None, program.total_words, order.trace(program), strategy.certificate.rule)
                    measured.append((order, run))
                if run.peak <= capacity:
                    fitting.append((order, run))
        order, best = least_cost(fitting)
        witness = replay(program, None, capacity, order.trace(program), report.recomputation)
        assert witness.cost == best.cost and report.lower_bound <= witness.traffic
        rows[capacity] = witness.cost
        extents = "x".join(str(program.extents[axis]) for axis in "ijkl")
        print(f"  {extents} at S={capacity}: {len(again.orders)} orders, {best.traffic} transfers, peak {best.peak}, "
              f"{best.updates} updates | {order.label}")
    return rows


def box_table(all_sizes):
    """Print Part D: the winners of the box family at a size that replays in seconds, and note 4's winner as one order."""
    print("Part D. Best order in the supplied family, by capacity")
    winners(mttkrp(8, 3, 3, 3), range(4, 11))
    large = mttkrp(8, 8, 8, 8)
    if all_sizes:
        rows = winners(large, range(5, 13))
        assert rows[8] == (5248, 7, 4608)
        report = analyze_io(large, 8)
        cut, = (order for order in report.strategies[1].orders if isinstance(order, BoxOrder) and order.reduction_sides)
        assert cut.within_step == "li" and cut.reduction_sides == {"k": 2}
        assert replay(large, None, 8, cut.trace(large), report.recomputation).cost == (9152, 8, 6144)
    hand_order = BoxOrder("u", {"i": 4, "l": 1}, supply="x", hold={"w": "jk"}, within_step="li")
    same = list(hand_order.trace(large)) == list(recompute_x_in_box(large, 4, 1, hold={"w": "jk"}))
    run = replay(large, None, 8, hand_order.trace(large))
    stored = replay(large, None, large.total_words, BoxOrder("u", {"i": 1, "l": 4}).trace(large))
    bare = replay(large, None, large.total_words, BoxOrder("u", {"i": 4, "l": 1}, supply="x", within_step="li").trace(large))
    print(f"  8^4: {hand_order.label}: {run.traffic} transfers, peak {run.peak}, {run.updates} updates; the same trace as the hand "
          f"schedule: {same}; without the span the box peaks at {bare.peak}; a stored box at {stored.peak} for x's own statement group")
    assert same and (run.traffic, run.peak, run.updates) == (5312, 7, 5120)
    print(f"  sides tried per free axis: 1 to {BOX_SIDE}, with the reference tile's side and its two neighbours")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="also replay the box family at 8^4 (about a minute) and time the enumeration")
    arguments = parser.parse_args()
    cover_table(arguments.all)
    stopping_table()
    bijection_table()
    box_table(arguments.all)
