"""Print the frozen sequential controls and name every quantity that moved.

Run ``PYTHONPATH=src python papers/notes/sequential_controls.py``; it takes
about three minutes, or name controls as arguments to derive those alone. Each
control is one declaration at one capacity. Where the declaration has an
intermediate, the control is measured under the default rule and under the
strict rule; where it has none, the two rules are the same empty mapping and it
is measured once. Every quantity is derived again through the public
interface. Compare each selection, replayed at the report's capacity and
under its rule, with the strict materialized statement order. A miss has
only a peak, not a traffic cost. Tiny thresholds, orders and histograms
are strict; the ticket links the separate evidence under permission.
``FROZEN`` holds the values of the sequential baseline. A quantity that
differs, has no frozen value, or is frozen and no longer derived is listed at
the end and the exit status is nonzero: explain such a move in the ticket that
caused it, then freeze the new value here. The budget and stopping tables are
``strongest_budget.py``. The tests check numerical outputs independently.
"""

import sys
from collections.abc import Callable

from deinsum import (
    BoxOrder, BoxSequence, Candidate, Infeasible, Miss, analyze_io, consume_each_h, each_intermediate_feeds_one_consumer,
    emit_moves_for_grouped_updates, fusion, gemm, min_capacity_at_compulsory_traffic, mttkrp, one_extra_read_witness, peak_histogram,
    recompute_x_in_box, replay, store_x_then_tile_u, tile_gemm_output,
)

if __package__:
    from .control_declarations import four_axis, ritj
else:  # Running the file directly puts the notes directory on the import path.
    from control_declarations import four_axis, ritj

RULES = (("default", True), ("strict", False))
MATERIALIZED = "strict materialized statement order (traffic, peak, updates) or (Miss, peak)"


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


def materialized(report):
    """Replay the unfused store-and-release order strictly, or retain only its miss and peak."""
    fallback = report.fallback
    if isinstance(fallback, Miss):
        return "Miss", fallback.counted.peak
    return replay(report.program, None, report.capacity, fallback.order.trace(report.program), recomputation=False).cost


def note_selection(measured, report, rule=""):
    """Record the bound and replayed selection beside one strict baseline; return the selected order, if any."""
    if MATERIALIZED not in measured:  # The fallback is the same strict order under both rules.
        measured[MATERIALIZED] = materialized(report)
    suffix = f", {rule}" if rule else ""
    measured[f"lower bound{suffix}"] = report.lower_bound
    key = f"selected order{suffix} (traffic, peak, updates)"
    chosen = report.candidate()
    if not isinstance(chosen, Candidate):
        measured[key] = type(chosen).__name__  # NoFit and Infeasible are different outcomes, neither with a cost.
        return None
    measured[key] = replay(report.program, None, report.capacity, report.candidate_trace(), report.recomputation).cost
    return chosen.order


def note_bound(measured, name, report):
    """Record the claim and strongest applicable budget beside the selection; return its order, if any."""
    count, _ = claimed(report)
    measured[f"claim, {name}"] = report.certificate.claimed
    measured[f"budget of the strongest applicable term, {name}"] = count.budget if count else None
    return note_selection(measured, report, name)


def enclosed_value(enclosure):
    """Keep the exact rational when both ends agree, and both endpoints otherwise."""
    low, high = enclosure
    return low if low == high else enclosure


def strict_search(program, capacity):
    """Count strict orders and replay the searched witness when this control is at the threshold."""
    searched = min_capacity_at_compulsory_traffic(program)
    measured = {"strict exhaustive threshold": searched.capacity, "strict legal orders": searched.legal_orders}
    if capacity == searched.capacity:
        trace = emit_moves_for_grouped_updates(program, [searched.order], recomputation=False)
        measured["strict searched order (traffic, peak, updates)"] = replay(program, None, capacity, trace, recomputation=False).cost
    return measured


def gemm_two_below():
    """Measure GEMM 2^3 at five words, one below the exhaustive threshold: the family reads an input again and misses the floor."""
    measured = {}
    note_selection(measured, analyze_io(gemm(2, 2, 2), capacity=5))
    return measured


def gemm_two_at():
    """Measure GEMM 2^3 at six words, the exhaustive threshold: the family and the strict hand order attain the floor."""
    program = gemm(2, 2, 2)
    measured = strict_search(program, 6)
    measured["strict peak histogram"] = peak_histogram(program)
    trace = emit_moves_for_grouped_updates(program, [tuple(program.points("C"))])
    measured["strict hand order (traffic, peak, updates)"] = replay(program, None, 6, trace, recomputation=False).cost
    note_selection(measured, analyze_io(program, capacity=6))
    return measured


def gemm_eight():
    """Measure GEMM 8^3 at eight words: the phase count against the derived box, the kernel tiler and the count at the reference budget."""
    program = gemm(8, 8, 8)
    report = analyze_io(program, capacity=8)
    count, _ = claimed(report)
    reference = report.soap_reference[0].count
    measured = {
        "compulsory floor": report.certificate.compulsory,
        "claim": report.certificate.claimed,
        "budget of the strongest applicable term": count.budget,
        "count at the continuous reference budget (term, budget)": (reference.term, reference.budget),
        "kernel tiler 2x2 (traffic, peak, updates)": replay(program, None, 8, tile_gemm_output(program, 2)).cost,
    }
    note_selection(measured, report)
    return measured


def fusion_two():
    """Measure fusion 2^3 at six words under both rules: the floor against the selected order, the exhaustive threshold and its orders."""
    program = fusion(2, 2, 2)
    measured = strict_search(program, 6)
    measured["strict peak histogram"] = peak_histogram(program)
    measured["threshold transfers to default by single use"] = each_intermediate_feeds_one_consumer(program)
    hand = replay(program, None, 7, consume_each_h(program), recomputation=False)
    measured["strict hand schedule at S=7 (traffic, peak, updates)"] = hand.cost
    for name, report in under_both_rules(program, 6):
        measured[f"claim, {name} rule"] = report.certificate.claimed
        note_selection(measured, report, f"{name} rule")
    return measured


def mttkrp_two(capacity):
    """Measure MTTKRP 2^4 at ``capacity`` words under both rules against the independent optimum at that capacity."""
    program = mttkrp(2, 2, 2, 2)
    measured = strict_search(program, capacity)
    if capacity == 10:
        hand = replay(program, None, capacity, one_extra_read_witness(program), recomputation=False)
        measured["strict hand witness (traffic, peak, updates)"] = hand.cost
    for name, report in under_both_rules(program, capacity):
        note_selection(measured, report, f"{name} rule")
    return measured


def mttkrp_eight():
    """Measure MTTKRP 8^4 at eight words: three counts, the continuous term, the family's selection under each rule and two hand orders."""
    program = mttkrp(8, 8, 8, 8)
    default = analyze_io(program, capacity=8)
    consumer = next(group for group in default.certificate.groups if group.statements == ("u",))
    again = replay(program, None, 8, recompute_x_in_box(program, 4, 1, hold={"w": "jk"}), {"x": True})
    stored = replay(program, None, 8, store_x_then_tile_u(program, 2, 2), recomputation=False)
    measured = {
        "compulsory floor": default.certificate.compulsory,
        "conditional term, carried and claimed under no rule": consumer.phase_local.term,
        "conditional budget": consumer.phase_local.budget,
        "continuous fused term": enclosed_value(default.soap_reference[2].leading_term),
        "hand order 4x1, x permitted (traffic, peak, updates)": again.cost,
        "hand order 2x2, every rule (traffic, peak, updates)": stored.cost,
    }
    for name, report in (("default rule", default), ("x made once", analyze_io(program, capacity=8, recomputation=False))):
        note_bound(measured, name, report)
    return measured


def ritj_eight(capacity):
    """Measure dense RI-TJ at eight AOs and eight auxiliaries at ``capacity`` words under both rules."""
    measured = {}
    for name, report in under_both_rules(ritj(8, 8), capacity):
        order = note_bound(measured, f"{name} rule", report)
        measured[f"selected boxes, {name} rule"] = (
            tuple((box.statement, dict(box.sides)) for box in order.members) if isinstance(order, BoxSequence) else None
        )
    return measured


def short_extent():
    """Measure the short extent that hid a tie in the reduction sides: MTTKRP 8x2x8x8 at 64 words."""
    program = mttkrp(8, 2, 8, 8)
    cut = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"k": 4})
    uncut = BoxOrder("u", {"i": 8, "l": 4}, supply="x", hold={"w": "jk"}, within_step="li")
    closure = BoxOrder("u", {"i": 4, "l": 8}, supply="x", within_step="li", reduction_sides={"j": 2})
    old = replay(program, None, program.total_words, closure.trace(program), {"x": True})
    measured = {
        "cut order, x permitted (traffic, peak, updates)": replay(program, None, 64, cut.trace(program), {"x": True}).cost,
        "uncut supplied box, x made once (traffic, peak, updates)": replay(program, None, 64, uncut.trace(program), False).cost,
        "closure cut, x permitted, at S=64": ("Miss", old.peak) if old.peak > 64 else old.cost,
        f"closure cut, x permitted, at S={program.total_words} (traffic, peak, updates)": old.cost,
    }
    for name, report in under_both_rules(program, 64):
        pair = next(group for group in report.groups if group.statements == ("x", "u"))
        measured[f"pair tile's reduction cut, {name} rule"] = pair.tile.reduction_sides if pair.tile else None
        note_selection(measured, report, f"{name} rule")
    return measured


def full_side():
    """Measure a full inner side that still gives two blocks: the four-axis reduction at 64 words."""
    measured = {}
    for name, report in under_both_rules(four_axis(), 64):
        order = note_selection(measured, report, f"{name} rule")
        measured[f"selected order's reduction cut, {name} rule"] = order.reduction_sides if isinstance(order, BoxOrder) else None
    return measured


def unit_gemm():
    """Measure GEMM 1^3 at one word: a phase count exists and the update still cannot fit."""
    report = analyze_io(gemm(1, 1, 1), capacity=1)
    count = report.certificate.groups[0].counts[0]
    return {
        MATERIALIZED: materialized(report),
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
        MATERIALIZED: ("Miss", 6),
        "lower bound": 12,
        "selected order (traffic, peak, updates)": (16, 4, 8),
    },
    "GEMM 2^3 at S=6": {
        MATERIALIZED: (12, 6, 8),
        "strict exhaustive threshold": 6,
        "strict legal orders": 2520,
        "strict searched order (traffic, peak, updates)": (12, 6, 8),
        "strict peak histogram": {6: 400, 7: 1544, 8: 504, 9: 72},
        "strict hand order (traffic, peak, updates)": (12, 6, 8),
        "lower bound": 12,
        "selected order (traffic, peak, updates)": (12, 6, 8),
    },
    "GEMM 8^3 at S=8": {
        MATERIALIZED: ("Miss", 73),
        "compulsory floor": 192,
        "lower bound": 374,
        "claim": "phase count of C",
        "budget of the strongest applicable term": 19,
        "count at the continuous reference budget (term, budget)": (368, 24),
        "selected order (traffic, peak, updates)": (576, 7, 512),
        "kernel tiler 2x2 (traffic, peak, updates)": (576, 8, 512),
    },
    "fusion 2^3 at S=6": {
        MATERIALIZED: (22, 4, 12),
        "strict exhaustive threshold": 6,
        "strict legal orders": 92400,
        "strict searched order (traffic, peak, updates)": (14, 6, 12),
        "strict peak histogram": {6: 3516, 7: 65124, 8: 23760},
        "threshold transfers to default by single use": True,
        "strict hand schedule at S=7 (traffic, peak, updates)": (14, 7, 12),
        "lower bound, default rule": 14,
        "claim, default rule": "compulsory floor",
        "selected order, default rule (traffic, peak, updates)": (14, 6, 12),
        "lower bound, strict rule": 14,
        "claim, strict rule": "compulsory floor",
        "selected order, strict rule (traffic, peak, updates)": (14, 6, 12),
    },
    "MTTKRP 2^4 at S=10": {
        MATERIALIZED: (36, 10, 24),
        "strict exhaustive threshold": 11,
        "strict legal orders": 619518072549376,
        "strict hand witness (traffic, peak, updates)": (21, 10, 24),
        "lower bound, default rule": 20,
        "selected order, default rule (traffic, peak, updates)": (24, 10, 24),
        "lower bound, strict rule": 20,
        "selected order, strict rule (traffic, peak, updates)": (24, 10, 24),
    },
    "MTTKRP 2^4 at S=11": {
        MATERIALIZED: (36, 10, 24),
        "strict exhaustive threshold": 11,
        "strict legal orders": 619518072549376,
        "strict searched order (traffic, peak, updates)": (20, 11, 24),
        "lower bound, default rule": 20,
        "selected order, default rule (traffic, peak, updates)": (20, 11, 24),
        "lower bound, strict rule": 20,
        "selected order, strict rule (traffic, peak, updates)": (20, 11, 24),
    },
    "MTTKRP 8^4 at S=8": {
        MATERIALIZED: ("Miss", 521),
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
        MATERIALIZED: ("Miss", 66),
        "lower bound, default rule": 640,
        "claim, default rule": "compulsory floor",
        "budget of the strongest applicable term, default rule": None,
        "selected order, default rule (traffic, peak, updates)": (2120, 3, 1024),
        "selected boxes, default rule": (("V", {"p": 1}), ("J", {"i": 1, "j": 1})),
        "lower bound, strict rule": 757,
        "claim, strict rule": "phase count of V",
        "budget of the strongest applicable term, strict rule": 6,
        "selected order, strict rule (traffic, peak, updates)": (2120, 3, 1024),
        "selected boxes, strict rule": (("V", {"p": 1}), ("J", {"i": 1, "j": 1})),
    },
    "RI-TJ (8, 8) at S=4": {
        MATERIALIZED: ("Miss", 66),
        "lower bound, default rule": 640,
        "claim, default rule": "compulsory floor",
        "budget of the strongest applicable term, default rule": None,
        "selected order, default rule (traffic, peak, updates)": (1608, 4, 1024),
        "selected boxes, default rule": (("V", {"p": 2}), ("J", {"i": 1, "j": 2})),
        "lower bound, strict rule": 640,
        "claim, strict rule": "compulsory floor",
        "budget of the strongest applicable term, strict rule": 11,
        "selected order, strict rule (traffic, peak, updates)": (1608, 4, 1024),
        "selected boxes, strict rule": (("V", {"p": 2}), ("J", {"i": 1, "j": 2})),
    },
    "MTTKRP 8x2x8x8 at S=64": {
        MATERIALIZED: ("Miss", 137),
        "cut order, x permitted (traffic, peak, updates)": (896, 46, 1280),
        "uncut supplied box, x made once (traffic, peak, updates)": (464, 46, 1152),
        "closure cut, x permitted, at S=64": ("Miss", 102),
        "closure cut, x permitted, at S=400 (traffic, peak, updates)": (352, 102, 1280),
        "pair tile's reduction cut, default rule": {"k": 4},
        "pair tile's reduction cut, strict rule": {"k": 4},
        "lower bound, default rule": 272,
        "selected order, default rule (traffic, peak, updates)": (464, 46, 1152),
        "lower bound, strict rule": 272,
        "selected order, strict rule (traffic, peak, updates)": (464, 46, 1152),
    },
    "Four-axis reduction at S=64": {
        MATERIALIZED: ("Miss", 258),
        "lower bound, default rule": 216,
        "selected order's reduction cut, default rule": {"j": 1},
        "selected order, default rule (traffic, peak, updates)": (296, 48, 768),
        "lower bound, strict rule": 216,
        "selected order's reduction cut, strict rule": {"j": 1},
        "selected order, strict rule (traffic, peak, updates)": (296, 48, 768),
    },
    "GEMM 1^3 at S=1": {
        MATERIALIZED: ("Miss", 3),
        "phase (cap, last phase, budget)": (1, 1, 3),
        "update proved infeasible": True,
    },
}


def measure(controls=None):
    """Derive each control's quantities through the public interface, those named or all."""
    return {name: control() for name, control in CONTROLS.items() if controls is None or name in controls}


def compare(measured, frozen):
    """Count matches and name every changed, added or missing quantity, including missing controls."""
    matches = 0
    differences = []
    for name in sorted(measured.keys() | frozen.keys()):
        before, now = frozen.get(name, {}), measured.get(name, {})
        for quantity in sorted(before.keys() | now.keys()):
            if quantity in before and quantity in now and before[quantity] == now[quantity]:
                matches += 1
            else:
                differences.append((name, quantity, before.get(quantity, "not frozen"), now.get(quantity, "no longer derived")))
    return matches, differences


def main(arguments):
    """Print the quantities of the named controls, or of all, then those that moved, in control and quantity order; return 1 when any did."""
    unknown = [name for name in arguments[1:] if name not in CONTROLS]
    if unknown:
        raise ValueError(f"unknown control {unknown[0]!r}; this reference holds {tuple(CONTROLS)}")
    requested = set(arguments[1:])
    measured = measure(requested or None)
    frozen = {name: values for name, values in FROZEN.items() if not requested or name in requested}
    matches, differences = compare(measured, frozen)
    for name, quantities in measured.items():
        print(name)
        for quantity, value in quantities.items():
            print(f"  {quantity}: {value}")
    for name, quantity, before, now in differences:
        print(f"MOVED  {name} | {quantity} | frozen {before} | now {now}")
    print(f"{matches} of {matches + len(differences)} quantities match the frozen controls.")
    return int(bool(differences))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
