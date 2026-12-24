"""Print the frozen sequential controls and name every quantity that moved.

Run ``PYTHONPATH=src python papers/notes/sequential_controls.py``; it takes
about three minutes, or name controls as arguments to derive those alone. Each
control is one declaration at one capacity. Where the declaration has an
intermediate, the control is measured under the default rule and under the
strict rule; where it has none, the two rules are the same empty mapping and it
is measured once. Every quantity is derived again through the public
interface: the report's applicable lower bound with the strongest applicable
term beside it, the order the family selects with its replay at the same
capacity and under the report's rule, and an independent comparison, an
exhaustive tiny search, a retained hand schedule or the continuous reference.
``FROZEN`` holds the values of the sequential baseline. A quantity that
differs, has no frozen value, or is frozen and no longer derived is listed at
the end and the exit status is nonzero: explain such a move in the ticket that
caused it, then freeze the new value here. The budget and stopping tables are
``strongest_budget.py``. The tests check the signed outputs behind these
controls; the ticket names the quantities that this program alone retains.
"""

import sys
from collections.abc import Callable

from deinsum import (
    Access, BoxOrder, Candidate, Infeasible, Program, Statement, analyze_io, consume_each_h, emit_moves_for_grouped_updates, fusion, gemm,
    min_capacity_at_compulsory_traffic, mttkrp, one_extra_read_witness, peak_histogram, recompute_x_in_box, replay, store_x_then_tile_u,
    tile_gemm_output,
)

RULES = (("default", True), ("strict", False))


def under_both_rules(program, capacity):
    """Yield each rule's name with its report at ``capacity``, the default rule first."""
    for name, rule in RULES:
        yield name, analyze_io(program, capacity, recomputation=rule)


def permitted(report):
    """Return the names a report's rule permits to repeat, as ``Scope.covers`` takes them."""
    return frozenset(name for name, allowed in report.recomputation.items() if allowed)


def claimed(report):
    """Return the strongest applicable count as the certificate selects it, checking its name against the certificate's."""
    counts = [group.claim(permitted(report)) for group in report.certificate.groups]
    count, name = max((entry for entry in counts if entry is not None), key=lambda entry: entry[0].term, default=(None, None))
    if count is not None and count.term > report.certificate.compulsory:
        assert name == report.certificate.claimed, (name, report.certificate.claimed)
    return count, name


def selected(report):
    """Replay the family's selection at the report's capacity and under its rule, without values; return it with the candidate."""
    chosen = report.candidate()
    if not isinstance(chosen, Candidate):
        raise ValueError(f"the family offers no fitting order at S={report.capacity}: {type(chosen).__name__}")
    return chosen, replay(report.program, None, report.capacity, report.candidate_trace(), report.recomputation)


def note_bound(measured, name, report):
    """Record a report's lower bound, its claim, the budget of its strongest applicable term and its selected order under ``name``."""
    count, _ = claimed(report)
    measured[f"lower bound, {name}"] = report.lower_bound
    measured[f"claim, {name}"] = report.certificate.claimed
    measured[f"budget of the strongest applicable term, {name}"] = count.budget if count else None
    measured[f"selected order, {name} (traffic, peak, updates)"] = selected(report)[1].cost


def exact(enclosure):
    """Return an enclosure's value where both ends agree, and both ends elsewhere."""
    low, high = enclosure
    return int(low) if low == high else (low, high)


def gemm_two_below():
    """Measure GEMM 2^3 at five words, one below the exhaustive threshold: the family reads an input again and misses the floor."""
    report = analyze_io(gemm(2, 2, 2), capacity=5)
    return {"lower bound": report.lower_bound, "selected order (traffic, peak, updates)": selected(report)[1].cost}


def gemm_two_at():
    """Measure GEMM 2^3 at six words, the exhaustive threshold: the family and the hand order attain the floor."""
    program = gemm(2, 2, 2)
    report = analyze_io(program, capacity=6)
    searched = min_capacity_at_compulsory_traffic(program)
    hand = replay(program, None, searched.capacity, emit_moves_for_grouped_updates(program, [tuple(program.points("C"))]))
    return {
        "exhaustive threshold": searched.capacity,
        "legal orders": searched.legal_orders,
        "peak histogram": peak_histogram(program),
        "hand order (traffic, peak, updates)": hand.cost,
        "lower bound": report.lower_bound,
        "selected order (traffic, peak, updates)": selected(report)[1].cost,
    }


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
        "budget of the strongest applicable term": count.budget,
        "count at the continuous reference budget (term, budget)": (reference.term, reference.budget),
        "selected order (traffic, peak, updates)": run.cost,
        "kernel tiler 2x2 (traffic, peak, updates)": replay(program, None, 8, tile_gemm_output(program, 2)).cost,
    }


def fusion_two():
    """Measure fusion 2^3 at six words under both rules: the floor against the selected order, the exhaustive threshold and its orders."""
    program = fusion(2, 2, 2)
    searched = min_capacity_at_compulsory_traffic(program)
    measured = {
        "exhaustive threshold": searched.capacity,
        "legal orders": searched.legal_orders,
        "peak histogram": peak_histogram(program),
        "hand schedule at S=7 (traffic, peak, updates)": replay(program, None, 7, consume_each_h(program)).cost,
    }
    for name, report in under_both_rules(program, 6):
        measured[f"lower bound, {name} rule"] = report.lower_bound
        measured[f"claim, {name} rule"] = report.certificate.claimed
        measured[f"selected order, {name} rule (traffic, peak, updates)"] = selected(report)[1].cost
    return measured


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
    for name, report in under_both_rules(program, capacity):
        measured[f"lower bound, {name} rule"] = report.lower_bound
        measured[f"selected order, {name} rule (traffic, peak, updates)"] = selected(report)[1].cost
    return measured


def mttkrp_eight():
    """Measure MTTKRP 8^4 at eight words: three counts, the continuous term, the family's selection under each rule and two hand orders."""
    program = mttkrp(8, 8, 8, 8)
    default = analyze_io(program, capacity=8)
    consumer = next(group for group in default.certificate.groups if group.statements == ("u",))
    again = replay(program, None, 8, recompute_x_in_box(program, 4, 1, hold={"w": "jk"}), {"x": True})
    stored = replay(program, None, 8, store_x_then_tile_u(program, 2, 2))
    measured = {
        "compulsory floor": default.certificate.compulsory,
        "conditional term, carried and claimed under no rule": consumer.phase_local.term,
        "conditional budget": consumer.phase_local.budget,
        "continuous fused term": exact(default.soap_reference[2].leading_term),
        "hand order 4x1, x permitted (traffic, peak, updates)": again.cost,
        "hand order 2x2, every rule (traffic, peak, updates)": stored.cost,
    }
    for name, report in (("default rule", default), ("x made once", analyze_io(program, capacity=8, recomputation=False))):
        note_bound(measured, name, report)
    return measured


def ritj(p, n):
    """Declare dense RI-TJ (Eq. 9) with supplied transformed integrals, ``p`` auxiliaries and ``n`` AOs."""
    return Program({"p": p, "i": n, "j": n}, (
        Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
        Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p")), ("J",))


def ritj_eight(capacity):
    """Measure dense RI-TJ at eight AOs and eight auxiliaries at ``capacity`` words under both rules."""
    measured = {}
    for name, report in under_both_rules(ritj(8, 8), capacity):
        note_bound(measured, f"{name} rule", report)  # Under the default rule no count applies, so the budget is None.
    return measured


def four_axis():
    """Declare a product reduced by its only reader over four axes of equal reference side."""
    return Program(dict(i=2, j=2, k=2, h=2, m=8, l=4), (
        Statement(Access("v", "jhl"), Access("w", "kml"), Access("x", "jkhml"), ""),
        Statement(Access("t", "ijkhm"), Access("x", "jkhml"), Access("u", "il"), "jkhm")), ("u",))


def short_extent():
    """Measure the short extent that hid a tie in the reduction sides: MTTKRP 8x2x8x8 at 64 words."""
    program = mttkrp(8, 2, 8, 8)
    cut = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"k": 4})
    uncut = BoxOrder("u", {"i": 8, "l": 4}, supply="x", hold={"w": "jk"}, within_step="li")
    closure = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"j": 2})
    measured = {
        "cut order, x permitted (traffic, peak, updates)": replay(program, None, 64, cut.trace(program), {"x": True}).cost,
        "uncut supplied box, x made once (traffic, peak, updates)": replay(program, None, 64, uncut.trace(program), False).cost,
        # The cut the closure package derived does not fit 64 words, so it is replayed at the capacity that admits any order.
        "the closure package's cut, x permitted, at any capacity (traffic, peak, updates)":
            replay(program, None, program.total_words, closure.trace(program), {"x": True}).cost,
    }
    for name, report in under_both_rules(program, 64):
        measured["pair tile's reduction cut"] = report.groups[2].tile.reduction_sides
        measured[f"lower bound, {name} rule"] = report.lower_bound
        measured[f"selected order, {name} rule (traffic, peak, updates)"] = selected(report)[1].cost
    return measured


def full_side():
    """Measure a full inner side that still gives two blocks: the four-axis reduction at 64 words."""
    measured = {}
    for name, report in under_both_rules(four_axis(), 64):
        chosen, run = selected(report)
        measured[f"lower bound, {name} rule"] = report.lower_bound
        measured[f"selected order's reduction cut, {name} rule"] = chosen.order.reduction_sides
        measured[f"selected order, {name} rule (traffic, peak, updates)"] = run.cost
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
    "GEMM 2^3 at S=5": gemm_two_below,
    "GEMM 2^3 at S=6": gemm_two_at,
    "GEMM 8^3 at S=8": gemm_eight,
    "fusion 2^3 at S=6": fusion_two,
    "MTTKRP 2^4 at S=10": lambda: mttkrp_two(10),
    "MTTKRP 2^4 at S=11": lambda: mttkrp_two(11),
    "MTTKRP 8^4 at S=8": mttkrp_eight,
    "RI-TJ (8, 8) at S=3": lambda: ritj_eight(3),
    "RI-TJ (8, 8) at S=4": lambda: ritj_eight(4),
    "MTTKRP 8x2x8x8 at S=64": short_extent,
    "Four-axis reduction at S=64": full_side,
    "GEMM 1^3 at S=1": unit_gemm,
}

# The sequential baseline. A value that moves is explained in the ticket that moved it before it is changed here.
FROZEN: dict[str, dict] = {
    "GEMM 2^3 at S=5": {
        "lower bound": 12,
        "selected order (traffic, peak, updates)": (16, 4, 8),
    },
    "GEMM 2^3 at S=6": {
        "exhaustive threshold": 6,
        "legal orders": 2520,
        "peak histogram": {6: 400, 7: 1544, 8: 504, 9: 72},
        "hand order (traffic, peak, updates)": (12, 6, 8),
        "lower bound": 12,
        "selected order (traffic, peak, updates)": (12, 6, 8),
    },
    "GEMM 8^3 at S=8": {
        "compulsory floor": 192,
        "lower bound": 374,
        "claim": "phase count of C",
        "budget of the strongest applicable term": 19,
        "count at the continuous reference budget (term, budget)": (368, 24),
        "selected order (traffic, peak, updates)": (576, 7, 512),
        "kernel tiler 2x2 (traffic, peak, updates)": (576, 8, 512),
    },
    "fusion 2^3 at S=6": {
        "exhaustive threshold": 6,
        "legal orders": 92400,
        "peak histogram": {6: 3516, 7: 65124, 8: 23760},
        "hand schedule at S=7 (traffic, peak, updates)": (14, 7, 12),
        "lower bound, default rule": 14,
        "claim, default rule": "compulsory floor",
        "selected order, default rule (traffic, peak, updates)": (14, 6, 12),
        "lower bound, strict rule": 14,
        "claim, strict rule": "compulsory floor",
        "selected order, strict rule (traffic, peak, updates)": (14, 6, 12),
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
        "conditional term, carried and claimed under no rule": 3212,
        "conditional budget": 19,
        "continuous fused term": 3072,
        "hand order 4x1, x permitted (traffic, peak, updates)": (5312, 7, 5120),
        "hand order 2x2, every rule (traffic, peak, updates)": (5248, 7, 4608),
        "lower bound, default rule": 1551,
        "claim, default rule": "mixed count of u",
        "budget of the strongest applicable term, default rule": 19,
        "selected order, default rule (traffic, peak, updates)": (5248, 7, 4608),
        "lower bound, x made once": 2498,
        "claim, x made once": "phase count of u",
        "budget of the strongest applicable term, x made once": 22,
        "selected order, x made once (traffic, peak, updates)": (5248, 7, 4608),
    },
    "RI-TJ (8, 8) at S=3": {
        "lower bound, default rule": 640,
        "claim, default rule": "compulsory floor",
        "budget of the strongest applicable term, default rule": None,
        "selected order, default rule (traffic, peak, updates)": (2120, 3, 1024),
        "lower bound, strict rule": 757,
        "claim, strict rule": "phase count of V",
        "budget of the strongest applicable term, strict rule": 6,
        "selected order, strict rule (traffic, peak, updates)": (2120, 3, 1024),
    },
    "RI-TJ (8, 8) at S=4": {
        "lower bound, default rule": 640,
        "claim, default rule": "compulsory floor",
        "budget of the strongest applicable term, default rule": None,
        "selected order, default rule (traffic, peak, updates)": (1608, 4, 1024),
        "lower bound, strict rule": 640,
        "claim, strict rule": "compulsory floor",
        "budget of the strongest applicable term, strict rule": 11,
        "selected order, strict rule (traffic, peak, updates)": (1608, 4, 1024),
    },
    "MTTKRP 8x2x8x8 at S=64": {
        "cut order, x permitted (traffic, peak, updates)": (896, 46, 1280),
        "uncut supplied box, x made once (traffic, peak, updates)": (464, 46, 1152),
        "the closure package's cut, x permitted, at any capacity (traffic, peak, updates)": (352, 102, 1280),
        "pair tile's reduction cut": {"k": 4},
        "lower bound, default rule": 272,
        "selected order, default rule (traffic, peak, updates)": (464, 46, 1152),
        "lower bound, strict rule": 272,
        "selected order, strict rule (traffic, peak, updates)": (464, 46, 1152),
    },
    "Four-axis reduction at S=64": {
        "lower bound, default rule": 216,
        "selected order's reduction cut, default rule": {"j": 1},
        "selected order, default rule (traffic, peak, updates)": (296, 48, 768),
        "lower bound, strict rule": 216,
        "selected order's reduction cut, strict rule": {"j": 1},
        "selected order, strict rule (traffic, peak, updates)": (296, 48, 768),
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
    """List each quantity that differs from its frozen value, has none, or is frozen and no longer derived."""
    frozen = FROZEN if frozen is None else frozen
    differences = [(name, quantity, frozen.get(name, {}).get(quantity, "not frozen"), value)
                   for name, quantities in measured.items() for quantity, value in quantities.items()
                   if quantity not in frozen.get(name, {}) or frozen[name][quantity] != value]
    stale = [(name, quantity, value, "no longer derived") for name, quantities in measured.items()
             for quantity, value in frozen.get(name, {}).items() if quantity not in quantities]
    return differences + stale


def main(arguments):
    """Print the quantities of the named controls, or of all, then those that moved, in control and quantity order; return 1 when any did."""
    unknown = [name for name in arguments[1:] if name not in CONTROLS]
    if unknown:
        raise ValueError(f"unknown control {unknown[0]!r}; this reference holds {tuple(CONTROLS)}")
    measured = measure(set(arguments[1:]) or None)
    differences = moved(measured)
    if len(measured) == len(CONTROLS):  # Only a full run can see that a frozen control is gone.
        differences += [(name, "the whole control", "derived", "no longer derived") for name in sorted(set(FROZEN) - set(measured))]
    for name, quantities in measured.items():
        print(name)
        for quantity, value in quantities.items():
            print(f"  {quantity}: {value}")
    for name, quantity, before, now in sorted(differences):
        print(f"MOVED  {name} | {quantity} | frozen {before} | now {now}")
    unchanged = sum(1 for name, quantities in measured.items() for quantity, value in quantities.items()
                    if quantity in FROZEN.get(name, {}) and FROZEN[name][quantity] == value)
    total = sum(map(len, measured.values()))
    print(f"{unchanged} of {total} quantities match the frozen controls.")
    return int(bool(differences))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
