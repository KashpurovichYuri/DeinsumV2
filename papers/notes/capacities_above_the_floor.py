"""Print, for each control and rule, the capacities at which the certified bound exceeds the compulsory floor.

Run ``PYTHONPATH=src python papers/notes/capacities_above_the_floor.py``; it
takes about a minute. Add ``--replay`` to replay the family's selected order at
each of those capacities too, which takes a few minutes more. For the chain
controls and the two Table 2 rows of one statement, under the default and the
strict rule, every capacity from one word to ``total_words`` is analyzed, and
each whose certified lower bound stands above its compulsory floor is printed
with the bound and the proof the certificate claims. Under the default rule a
chain's count needs its intermediate made once, so none covers every trace and
the floor is the bound at every capacity; under the strict rule every count
covers every trace, and a phase count stands above the floor at the smallest
capacities. From some capacity on no count passes the floor, and that capacity
is the scan's finding. The test suite asserts these bounds at these capacities
against one replayed order each; this program retains the whole scan.
"""

import argparse

from deinsum import Candidate, analyze_io, deinsum_chain, replay, ri_tk, symm, syrk, three_mm, two_mm

CONTROLS = (
    ("2MM 2x3x5x7", two_mm(2, 3, 5, 7)),
    ("3MM 2x3x4x5x7", three_mm(2, 3, 4, 5, 7)),
    ("the §II chain 5x3x2x7x11", deinsum_chain(5, 3, 2, 7, 11)),
    ("RI-TK 2x3x5x7", ri_tk(2, 3, 5, 7)),
    ("SYRK 5x3", syrk(5, 3)),
    ("SYMM 3x2", symm(3, 2)),
)
RULES = (("default", True), ("strict", False))


def capacities_above_the_floor(program, rule):
    """Analyze every capacity from one word to total_words; return those whose certified bound exceeds the floor with their claims."""
    above = []
    for capacity in range(1, program.total_words + 1):
        report = analyze_io(program, capacity, recomputation=rule)
        if report.lower_bound > report.certificate.compulsory:
            above.append((capacity, report.lower_bound, report.certificate.claimed))
    return above


def selected_traffic(program, capacity, rule):
    """Replay the family's selected order at one capacity; return its traffic and peak, or the outcome's name."""
    report = analyze_io(program, capacity, recomputation=rule)
    chosen = report.candidate()
    if not isinstance(chosen, Candidate):
        return type(chosen).__name__
    run = replay(program, None, capacity, report.candidate_trace(), report.recomputation)
    assert run.cost == chosen.counted.cost, (run.cost, chosen.counted.cost)
    return f"the family's selection moves {run.traffic} in {run.peak} words: {chosen.order.label}"


def scan(with_replay):
    """Print each control's floor and, per rule, every capacity claiming above it, with the replayed selection on request."""
    for name, program in CONTROLS:
        print(f"{name}: floor {program.compulsory}, total_words {program.total_words}")
        for rule_name, rule in RULES:
            above = capacities_above_the_floor(program, rule)
            if not above:
                print(f"  {rule_name} rule: no capacity from 1 to {program.total_words} claims above the floor")
            for capacity, bound, claimed in above:
                line = f"  {rule_name} rule, S={capacity}: claims {bound}, {claimed}"
                if with_replay:
                    line += f"; {selected_traffic(program, capacity, rule)}"
                print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replay", action="store_true", help="also replay the family's selection at each capacity above the floor (minutes)")
    scan(parser.parse_args().replay)
