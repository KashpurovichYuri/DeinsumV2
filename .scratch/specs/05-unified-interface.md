# One interface for ordered contractions

## Problem statement

A researcher encounters two representations of GEMM words and updates, two threshold operations with different results, and example-specific ways to launch a calculation. The mathematical distinction between a bound, an observed schedule cost and an exact tiny optimum is more important than which example introduced them.

## Solution

Declare any supported ordered dense program once. Use that declaration to inspect projections and dependencies, construct an addressed schedule, independently replay it and compare evidence. Run the three published examples through one installed Python package or its module command.

## User stories

1. As a researcher, I want to declare unfamiliar tensor names and reductions so the shared operations work beyond three named examples.
2. As a schedule author, I want to keep or release words across statements so I can measure both choices on identical arithmetic.
3. As a reader, I want one runnable demonstration per note so I can reproduce its values and scalar-word counts.
4. As a user, I want to distinguish an all-schedules bound, a replayed cost, a family optimum and a minimum capacity at compulsory traffic so I know what a comparison establishes.
5. As a reviewer, I want a witness independent of the search and small independent reference counts so that shared mistakes cannot certify themselves.
6. As a maintainer, I want one representation of addresses and updates so changing the memory model does not require updating a second GEMM implementation.

## Implementation decisions

- Use the declared tensor axis order for inputs and final outputs, including permutations. Retire the old prototype imports after migrating callers; git history retains them.
- Keep general declaration, replay, schedule construction and threshold operations independent of kernel names. Keep specialized tilings and proof assumptions explicit. Size a phase with SOAP-style analysis; a suggested shape still needs a feasible schedule (COSMA); a grouping in Deinsum's SDG is distinct from a scalar execution order.
- Publish one import interface and one command with three example choices. Installation and execution need no DaCe, MATLAB or scientific Python packages. Amended on 2026-12-19 by the [08/02 decisions](../tickets/08-analyze-io/02-projections-and-tile.md): the package still installs and runs on the standard library alone, and has one solver seam, a cover proposer behind an optional extra, whose answers the exact primal/dual check alone admits.

## Testing decisions

Test through declaration, public operations and command output. Check signed unequal extents and actual addresses, not just zero or constant results. Keep invalid trace tests, independent numerical references, the tiny GEMM peak histogram, independent fusion count and the two MTTKRP witnesses. Test a new declaration with a reduction order different from its domain order.

## Out of scope

Automatic SOAP optimization for arbitrary programs, contraction path selection, unrestricted spill optimization, new chemistry programs and distributed execution.

## Tickets

[01 — Common interface](../tickets/05-unified-interface/01-common-interface.md) ·
[02 — GEMM](../tickets/05-unified-interface/02-gemm.md) ·
[03 — Fusion](../tickets/05-unified-interface/03-fusion.md) ·
[04 — MTTKRP](../tickets/05-unified-interface/04-mttkrp.md) ·
[05 — Retire duplicates](../tickets/05-unified-interface/05-retire-duplicates.md)

## Review of the four original milestones

Range: `c717ab6...df7864d`. References below describe the **pre-migration** code. The later uncommitted theory review was preserved separately.

### Standards

- Logical indices must be integers. Replay's dictionary lookup accepted `False` and `0.0` as address coordinates; the old GEMM membership predicate accepted in-range fractions. Validate a move's address before lookup.
- The GEMM excerpt and enumerator restated the reduction chain. Derive incident edges and readiness from the declaration, including when asking for one vertex of a large domain.
- Public schedule functions described order and memory assumptions without runnable examples.
- Two design smells: the specialized `Access.coordinates` changed a keyword in the shared interface; separate first/last-use trace builders duplicated the store/drop rules. Use one access and one trace representation. Preserve the histogram even though it cannot be recovered from the threshold alone.

### Spec

- The fusion and MTTKRP schedules relied on extent insertion order when constructing points. A permuted declaration must still follow its specified reduction order and address the intended product.
- The old graph and exact enumeration implemented GEMM successors separately from the declaration. Retain the graph queries and exhaustive histogram while sharing the dependency rule.
- Noninteger moves passed a replay meant to accept integer indices. Test address validity independently of Python's numerical key equality. No cross-milestone scope creep was identified.

The migration tests these findings through public operations. Per the review decision, a permuted output is returned in its declared orientation; the old GEMM-only logical-output adapter and its imports are retired.
