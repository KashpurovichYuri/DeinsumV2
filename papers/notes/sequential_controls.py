"""Print the frozen sequential controls and name every quantity that moved.

Run ``PYTHONPATH=src python papers/notes/sequential_controls.py``; it takes
about three minutes, or name controls as arguments to derive those alone. Each
control is a declaration at a capacity under a recomputation rule. Every
quantity is derived again through the public interface: the report's
applicable lower bound with the claim that carries it, the order the family
selects with its replay at the same capacity, and an independent comparison,
an exhaustive tiny search, a retained hand schedule or the continuous
reference. ``FROZEN`` holds the values of the sequential baseline. A quantity
that differs, or that is not frozen, is listed at the end and the exit status
is nonzero: explain such a move in the ticket that caused it, then freeze the
new value here. The budget and stopping tables are ``strongest_budget.py``;
each quantity here also has a named test, which checks the signed outputs that
this value-free run leaves aside.
"""

import sys
from collections.abc import Callable

from deinsum import (
    Access, BoxOrder, Candidate, Infeasible, Program, Statement, analyze_io, consume_each_h, emit_moves_for_grouped_updates, fusion, gemm,
    min_capacity_at_compulsory_traffic, mttkrp, one_extra_read_witness, peak_histogram, recompute_x_in_box, replay, store_x_then_tile_u,
    tile_gemm_output,
)


def permitted(report):
    """Return the names a report's rule permits to repeat, as ``Scope.covers`` takes them."""
    return frozenset(name for name, allowed in report.recomputation.items() if allowed)


def claimed(report):
    """Return the count the certificate selects: each group's strongest count covering every trace under the rule, by maximum term."""
    counts = [group.claim(permitted(report)) for group in report.certificate.groups]
    return max((count for count in counts if count is not None), key=lambda pair: pair[0].term, default=None)


def selected(report):
    """Replay the family's selection at the report's capacity without values, and return it with the candidate."""
    chosen = report.candidate()
    if not isinstance(chosen, Candidate):
        raise ValueError(f"the family offers no fitting order at S={report.capacity}: {type(chosen).__name__}")
    return chosen, replay(report.program, None, report.capacity, report.candidate_trace(), report.recomputation)


def exact(enclosure):
    """Return an enclosure's value where both ends agree, and both ends elsewhere."""
    low, high = enclosure
    return int(low) if low == high else (low, high)


def gemm_two():
    """Measure GEMM 2^3: the floor, the family on each side of the exhaustive threshold and the hand order that attains it."""
    program = gemm(2, 2, 2)
    searched = min_capacity_at_compulsory_traffic(program)
    hand = replay(program, None, searched.capacity, emit_moves_for_grouped_updates(program, [tuple(program.points("C"))]))
    measured = {
        "exhaustive threshold": searched.capacity,
        "legal orders": searched.legal_orders,
        "peak histogram": peak_histogram(program),
        "hand order (traffic, peak, updates)": hand.cost,
    }
    for capacity in (5, 6):  # One word below the threshold, where the family pays a second pass, and at it.
        report = analyze_io(program, capacity)
        measured[f"lower bound at S={capacity}"] = report.lower_bound
        measured[f"selected order at S={capacity} (traffic, peak, updates)"] = selected(report)[1].cost
    return measured


def gemm_eight():
    """Measure GEMM 8^3 at eight words: the phase count against the derived box, the kernel tiler and the count at the reference budget."""
    program = gemm(8, 8, 8)
    report = analyze_io(program, capacity=8)
    count, _ = claimed(report)
    _, run = selected(report)
    reference = report.soap_reference[0].count
    return {
        "compulsory floor": report.certificate.compulsory,
        "lower bound": report.lower_bound,
        "claim": report.certificate.claimed,
        "budget of the claim": count.budget,
        "count at the continuous reference budget (term, budget)": (reference.term, reference.budget),
        "selected order (traffic, peak, updates)": run.cost,
        "kernel tiler 2x2 (traffic, peak, updates)": replay(program, None, 8, tile_gemm_output(program, 2)).cost,
    }


def fusion_two():
    """Measure fusion 2^3 at six words: the floor against the selected order, the exhaustive threshold and the orders attaining it."""
    program = fusion(2, 2, 2)
    report = analyze_io(program, capacity=6)
    _, run = selected(report)
    searched = min_capacity_at_compulsory_traffic(program)
    return {
        "lower bound": report.lower_bound,
        "claim": report.certificate.claimed,
        "selected order (traffic, peak, updates)": run.cost,
        "exhaustive threshold": searched.capacity,
        "legal orders": searched.legal_orders,
        "peak histogram": peak_histogram(program),
        "hand schedule (traffic, peak, updates)": replay(program, None, 7, consume_each_h(program)).cost,
    }


def mttkrp_two(capacity):
    """Measure MTTKRP 2^4 at ``capacity`` words under both rules against the independent optimum at that capacity."""
    program = mttkrp(2, 2, 2, 2)
    searched = min_capacity_at_compulsory_traffic(program)
    if capacity == searched.capacity:
        optimum = replay(program, None, capacity, emit_moves_for_grouped_updates(program, [searched.order]))
        label = "searched order (traffic, peak, updates)"
    else:
        optimum = replay(program, None, capacity, one_extra_read_witness(program))
        label = "hand witness (traffic, peak, updates)"
    measured = {"exhaustive threshold": searched.capacity, "legal orders": searched.legal_orders, label: optimum.cost}
    for name, rule in (("default", True), ("strict", False)):
        report = analyze_io(program, capacity, recomputation=rule)
        _, run = selected(report)
        measured[f"lower bound, {name} rule"] = report.lower_bound
        measured[f"selected order, {name} rule (traffic, peak, updates)"] = run.cost
    return measured


def mttkrp_eight():
    """Measure MTTKRP 8^4 at eight words: three counts, the continuous term, the family's selection under each rule and two hand orders."""
    program = mttkrp(8, 8, 8, 8)
    default = analyze_io(program, capacity=8)
    strict = analyze_io(program, capacity=8, recomputation=False)
    consumer = next(group for group in default.certificate.groups if group.statements == ("u",))
    _, run = selected(default)
    _, strict_run = selected(strict)
    return {
        "compulsory floor": default.certificate.compulsory,
        "lower bound, default rule": default.lower_bound,
        "claim, default rule": default.certificate.claimed,
        "budget of the claim, default rule": claimed(default)[0].budget,
        "lower bound, x made once": strict.lower_bound,
        "claim, x made once": strict.certificate.claimed,
        "budget of the claim, x made once": claimed(strict)[0].budget,
        "conditional term, carried and not claimed": consumer.phase_local.term,
        "conditional budget": consumer.phase_local.budget,
        "continuous fused term": exact(default.soap_reference[2].leading_term),
        "selected order, default rule (traffic, peak, updates)": run.cost,
        "selected order, x made once (traffic, peak, updates)": strict_run.cost,
        "hand order 4x1 (traffic, peak, updates)": replay(program, None, 8, recompute_x_in_box(program, 4, 1, hold={"w": "jk"})).cost,
        "hand order 2x2 (traffic, peak, updates)": replay(program, None, 8, store_x_then_tile_u(program, 2, 2)).cost,
    }


def ritj(p, n):
    """Declare dense RI-TJ (Eq. 9) with supplied transformed integrals, ``p`` auxiliaries and ``n`` AOs."""
    return Program({"p": p, "i": n, "j": n}, (
        Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
        Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p")), ("J",))


def ritj_eight(capacity):
    """Measure dense RI-TJ at eight AOs and eight auxiliaries at ``capacity`` words under both rules."""
    measured = {}
    for name, rule in (("default", True), ("strict", False)):
        report = analyze_io(ritj(8, 8), capacity, recomputation=rule)
        count = claimed(report)  # None under the default rule: every count needs V made once, so the report claims the floor.
        _, run = selected(report)
        measured[f"lower bound, {name} rule"] = report.lower_bound
        measured[f"claim, {name} rule"] = report.certificate.claimed
        measured[f"budget of the claim, {name} rule"] = count[0].budget if count else None
        measured[f"selected order, {name} rule (traffic, peak, updates)"] = run.cost
    return measured


def four_axis():
    """Declare a product reduced by its only reader over four axes of equal reference side."""
    return Program(dict(i=2, j=2, k=2, h=2, m=8, l=4), (
        Statement(Access("v", "jhl"), Access("w", "kml"), Access("x", "jkhml"), ""),
        Statement(Access("t", "ijkhm"), Access("x", "jkhml"), Access("u", "il"), "jkhm")), ("u",))


def streaming():
    """Measure the streaming correction: a short extent that hid a tie, and a full inner side that still gives two blocks."""
    program = mttkrp(8, 2, 8, 8)
    report = analyze_io(program, capacity=64)
    _, run = selected(report)
    cut = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"k": 4})
    uncut = BoxOrder("u", {"i": 8, "l": 4}, supply="x", hold={"w": "jk"}, within_step="li")
    whole = program.total_words
    four = four_axis()
    measured = {
        "lower bound": report.lower_bound,
        "pair tile's reduction cut": report.groups[2].tile.reduction_sides,
        "cut order, x permitted (traffic, peak, updates)": replay(program, None, whole, cut.trace(program), {"x": True}).cost,
        "uncut supplied box, x made once (traffic, peak, updates)": replay(program, None, whole, uncut.trace(program), False).cost,
        "selected order (traffic, peak, updates)": run.cost,
    }
    for name, rule in (("default", True), ("strict", False)):
        four_report = analyze_io(four, 64, recomputation=rule)
        four_chosen, four_run = selected(four_report)
        measured[f"four-axis lower bound, {name} rule"] = four_report.lower_bound
        measured[f"four-axis selected order's reduction cut, {name} rule"] = four_chosen.order.reduction_sides
        measured[f"four-axis selected order, {name} rule (traffic, peak, updates)"] = four_run.cost
    return measured


def unit_gemm():
    """Measure GEMM 1^3 at one word: a phase count exists and the update still cannot fit."""
    report = analyze_io(gemm(1, 1, 1), capacity=1)
    count = report.certificate.groups[0].counts[0]
    return {
        "phase (cap, last phase, budget)": (count.cap, count.last_phase, count.budget),
        "update proved infeasible": isinstance(report.candidate(), Infeasible),
    }


CONTROLS: dict[str, Callable[[], dict]] = {
    "GEMM 2^3": gemm_two,
    "GEMM 8^3 at S=8": gemm_eight,
    "fusion 2^3 at S=6": fusion_two,
    "MTTKRP 2^4 at S=10": lambda: mttkrp_two(10),
    "MTTKRP 2^4 at S=11": lambda: mttkrp_two(11),
    "MTTKRP 8^4 at S=8": mttkrp_eight,
    "RI-TJ (8, 8) at S=3": lambda: ritj_eight(3),
    "RI-TJ (8, 8) at S=4": lambda: ritj_eight(4),
    "MTTKRP 8x2x8x8 at S=64": streaming,
    "GEMM 1^3 at S=1": unit_gemm,
}

# The sequential baseline. A value that moves is explained in the ticket that moved it before it is changed here.
FROZEN: dict[str, dict] = {
    "GEMM 2^3": {
        "exhaustive threshold": 6,
        "legal orders": 2520,
        "peak histogram": {6: 400, 7: 1544, 8: 504, 9: 72},
        "hand order (traffic, peak, updates)": (12, 6, 8),
        "lower bound at S=5": 12,
        "selected order at S=5 (traffic, peak, updates)": (16, 4, 8),
        "lower bound at S=6": 12,
        "selected order at S=6 (traffic, peak, updates)": (12, 6, 8),
    },
    "GEMM 8^3 at S=8": {
        "compulsory floor": 192,
        "lower bound": 374,
        "claim": "phase count of C",
        "budget of the claim": 19,
        "count at the continuous reference budget (term, budget)": (368, 24),
        "selected order (traffic, peak, updates)": (576, 7, 512),
        "kernel tiler 2x2 (traffic, peak, updates)": (576, 8, 512),
    },
    "fusion 2^3 at S=6": {
        "lower bound": 14,
        "claim": "compulsory floor",
        "selected order (traffic, peak, updates)": (14, 6, 12),
        "exhaustive threshold": 6,
        "legal orders": 92400,
        "peak histogram": {6: 3516, 7: 65124, 8: 23760},
        "hand schedule (traffic, peak, updates)": (14, 7, 12),
    },
    "MTTKRP 2^4 at S=10": {
        "exhaustive threshold": 11,
        "legal orders": 619518072549376,
        "hand witness (traffic, peak, updates)": (21, 10, 24),
        "lower bound, default rule": 20,
        "selected order, default rule (traffic, peak, updates)": (24, 10, 24),
        "lower bound, strict rule": 20,
        "selected order, strict rule (traffic, peak, updates)": (24, 10, 24),
    },
    "MTTKRP 2^4 at S=11": {
        "exhaustive threshold": 11,
        "legal orders": 619518072549376,
        "searched order (traffic, peak, updates)": (20, 11, 24),
        "lower bound, default rule": 20,
        "selected order, default rule (traffic, peak, updates)": (20, 11, 24),
        "lower bound, strict rule": 20,
        "selected order, strict rule (traffic, peak, updates)": (20, 11, 24),
    },
    "MTTKRP 8^4 at S=8": {
        "compulsory floor": 704,
        "lower bound, default rule": 1551,
        "claim, default rule": "mixed count of u",
        "budget of the claim, default rule": 19,
        "lower bound, x made once": 2498,
        "claim, x made once": "phase count of u",
        "budget of the claim, x made once": 22,
        "conditional term, carried and not claimed": 3212,
        "conditional budget": 19,
        "continuous fused term": 3072,
        "selected order, default rule (traffic, peak, updates)": (5248, 7, 4608),
        "selected order, x made once (traffic, peak, updates)": (5248, 7, 4608),
        "hand order 4x1 (traffic, peak, updates)": (5312, 7, 5120),
        "hand order 2x2 (traffic, peak, updates)": (5248, 7, 4608),
    },
    "RI-TJ (8, 8) at S=3": {
        "lower bound, default rule": 640,
        "claim, default rule": "compulsory floor",
        "budget of the claim, default rule": None,
        "selected order, default rule (traffic, peak, updates)": (2120, 3, 1024),
        "lower bound, strict rule": 757,
        "claim, strict rule": "phase count of V",
        "budget of the claim, strict rule": 6,
        "selected order, strict rule (traffic, peak, updates)": (2120, 3, 1024),
    },
    "RI-TJ (8, 8) at S=4": {
        "lower bound, default rule": 640,
        "claim, default rule": "compulsory floor",
        "budget of the claim, default rule": None,
        "selected order, default rule (traffic, peak, updates)": (1608, 4, 1024),
        "lower bound, strict rule": 640,
        "claim, strict rule": "compulsory floor",
        "budget of the claim, strict rule": 11,
        "selected order, strict rule (traffic, peak, updates)": (1608, 4, 1024),
    },
    "MTTKRP 8x2x8x8 at S=64": {
        "lower bound": 272,
        "pair tile's reduction cut": {"k": 4},
        "cut order, x permitted (traffic, peak, updates)": (896, 46, 1280),
        "uncut supplied box, x made once (traffic, peak, updates)": (464, 46, 1152),
        "selected order (traffic, peak, updates)": (464, 46, 1152),
        "four-axis lower bound, default rule": 216,
        "four-axis selected order's reduction cut, default rule": {"j": 1},
        "four-axis selected order, default rule (traffic, peak, updates)": (296, 48, 768),
        "four-axis lower bound, strict rule": 216,
        "four-axis selected order's reduction cut, strict rule": {"j": 1},
        "four-axis selected order, strict rule (traffic, peak, updates)": (296, 48, 768),
    },
    "GEMM 1^3 at S=1": {
        "phase (cap, last phase, budget)": (1, 1, 3),
        "update proved infeasible": True,
    },
}


def measure(controls=None):
    """Derive each control's quantities through the public interface, those named or all."""
    return {name: control() for name, control in CONTROLS.items() if controls is None or name in controls}


def moved(measured, frozen=None):
    """List each quantity that differs from its frozen value, has none, or is frozen and no longer derived, oldest value first."""
    frozen = FROZEN if frozen is None else frozen
    differences = [(name, quantity, frozen.get(name, {}).get(quantity, "not frozen"), value)
                   for name, quantities in measured.items() for quantity, value in quantities.items()
                   if quantity not in frozen.get(name, {}) or frozen[name][quantity] != value]
    stale = [(name, quantity, value, "no longer derived") for name, quantities in measured.items()
             for quantity, value in frozen.get(name, {}).items() if quantity not in quantities]
    return sorted(differences + stale)


def main(arguments):
    """Print the quantities of the named controls, or of all, then those that moved; return 1 when any did."""
    unknown = [name for name in arguments[1:] if name not in CONTROLS]
    if unknown:
        raise ValueError(f"unknown control {unknown[0]!r}; this reference holds {tuple(CONTROLS)}")
    measured = measure(set(arguments[1:]) or None)
    for name, quantities in measured.items():
        print(name)
        for quantity, value in quantities.items():
            print(f"  {quantity}: {value}")
    differences = moved(measured)
    for name, quantity, before, now in differences:
        print(f"MOVED  {name} | {quantity} | frozen {before} | now {now}")
    total = sum(map(len, measured.values()))
    print(f"{total - len(differences)} of {total} quantities match the frozen controls.")
    return int(bool(differences))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
