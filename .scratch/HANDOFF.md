# Handoff

State of 2026-12-13, written before a context compaction. Read this, then run
`git status` and `git log --oneline -8`. It is a working note. The rules are in
[AGENTS.md](../AGENTS.md), the vocabulary in [GLOSSARY.md](../GLOSSARY.md), and
the plans in the [specs](specs/) and [tickets](tickets/).

## Objective

Deinsum's method with a fresh API: an automatic, checkable I/O analysis for
tensor contractions, where every claim comes as a lower bound, an executable
schedule and an independent replay. The interface should be clear, convenient,
maintainable and extendable.

The strict rules of the installed package (a fixed reduction order, no
reassociation, no recomputation) describe the current verified mode. They are
not a permanent restriction. A relaxed mode, such as choosing a contraction
path with opt_einsum, may be added as an option.

**Current milestone: 06**, reproduce the pinned upstream SOAP analysis on GEMM,
fusion and MTTKRP, before the general `analyze_io` of
[spec 07](specs/07-analyze-io.md).

## State

- `main` is two commits ahead of `origin/main`. `d3e30c0` and `6ea5e70` are
  **not pushed**. The remote server clones from GitHub, so push before the run
  there: it needs the hardened capture.
- Package, `src/deinsum/`: 79 tests pass with
  `python -m unittest discover -s tests`, after `python -m pip install -e .`
  or with `PYTHONPATH=src`.
- Reproduction, [`repro/upstream-soap/`](../repro/upstream-soap/README.md):
  25 tests pass with `python -m unittest discover -s . -t . -p 'test_*.py'`
  from that directory. They need SymPy and SciPy.
- [Ticket 06/01](tickets/06-upstream-soap/01-gemm.md): the real pinned DaCe
  ran for **GEMM only, on the development machine**, with the open solver. The
  record is under `repro/upstream-soap/observed/local-gemm-open/`.
- Outstanding: the run from a clean clone on the remote server, for all three
  examples. The user starts it there and passes `observed/` back.
- Fusion and MTTKRP have never been run against the real upstream source.

## Decisions taken

| Decision | Reason |
|---|---|
| The solver is a seam, open by default | No MATLAB. `capture.py --solver` takes `open`, `cache=PATH` or `upstream`. |
| An open-solver reply is a labelled reference | Spec 06 counts only upstream's own solver as an observation of that step. |
| General spilling is deferred | 07/01 releases live words at statement boundaries. Eviction inside a group is out of scope. |
| 07 takes the strongest integer budget | The phase argument holds for every integer `X > S`. GEMM 8³ at `S = 8`: 374 at `X = 19`, against 368 at `X = 3S`. MTTKRP joint proof: 2,498 at `X = 22`, against 2,464. |
| Axis labels bind per access | Accesses of one tensor may use different labels but must agree on its ordered shape, as in einsum. `ik,kj->ij` on one square matrix is a legal program. |
| The reproduction does not run in the development environment | The user wants it on a remote server. Another agent made a local preflight anyway, in a temporary harness under `/tmp/opencode`. |
| Third-party PDFs stay out of the repository | `papers/gpt/` and `papers/z-ai/` are ignored by git. |

## Architecture direction for milestone 07

Agreed with the user, presented only. None of it is implemented.

1. **Order to moves.** `emit_moves_for_grouped_updates` ignores capacity, and
   `tile_gemm_output` emits its own moves. Direction: one module that turns an
   ordered update stream plus a capacity into moves, owning residency, release
   at statement boundaries, final stores and a structured infeasibility result.
   Orders stay outside. The user agreed to explore this one first.
2. **The proof.** `three_projection_bound` takes a statement name, one
   three-projection cover and a caller's budget. Direction: a module fed by
   facts about a set of updates, deriving covers from axis incidence, with the
   charge model (which words a phase pays for) as an explicit choice.
3. **The declaration.** `Program` has no clipped-box enumeration and no
   projection size per access for a box. Direction: keep such derived facts on
   `Program`.

## Facts established in conversation and not written elsewhere

1. **A generic tile already works.** Clipped boxes of the free axes, with the
   reduction axis streamed outermost and fed through the existing emitter,
   reproduce `tile_gemm_output`'s traffic for GEMM (512 + 64 = 576 at 8³) with
   correct outputs, at peak 7 instead of 8. The box grouping alone fails at
   `S = 8`. The traversal is the substance of ticket 07/02.
2. **The README's planned weighted-sum example** (`h = A v`, then
   `score = h · w`, extents 2×3): statement order with release costs 16
   transfers at peak 5. Its exact compulsory-traffic threshold is 4 words, so
   12 is the true minimum at `S = 5`.
3. **MTTKRP's consumer alone** (`Dom = ijk + jkl + il`) has its true optimum at
   `(X/3)^(3/2)` with intensity `√S/2`, on a family of tiles with `j` and `k`
   smaller than `i` and `l`. It is not the symmetric cube.
4. **Smallest non-vacuous test of the bound.** 3×3×3 GEMM at `S = 3`: the bound
   is 30 against a compulsory 27. No test reaches that regime today.
5. **A point's tuple follows the declared extent order.** Two programs that
   compare equal with `same_as` on reversed extent dictionaries cannot be
   compared point for point.
6. **The recorder reports `variables` as it was before the solve.** The GEMM
   record shows this: the first solve lists no variables although it reached
   the solver. No evidence is lost, because each reply names the variables.
   Fix: add `variables` to `RESULT` in `recorder.py`.

## Predictions for the remote run

These come from reading the pinned source. The run decides. Where the record
disagrees, the record is right and this section should be replaced.

What the real GEMM run taught, so expect it for the others: `Dom_size` and
`H_size` are in iteration variables, `V` is in the extent symbols `S0, S1, …`,
and `Q = V / rhoOpts`.

**Fusion** (`ijk,k,j->i`), with sample extents where `k` exceeds `2*i` and `j`
is below `k`:

| Group | `Dom_size` | `H_size` | Branch | Solver request |
|---|---|---|---|---|
| `h` alone | `i*j + i*j*k` | `i*j*k` | constant intensity, ρ = 1 | none |
| `y` alone | `i + i*j + j` | `i*j` | constant intensity, ρ = 1 | none |
| `h` and `y` fused | `i*j*k` | `i*j*k` | constant intensity | none |

- No group asks a solver for fusion.
- The first attempt, at equal extents, should record a different program: the
  outer product `v*w` first, then its contraction with `T`.
- Expected selection, from reading upstream's `compare_st`: the two statements
  **separately**, not the fused group. It prefers a group whose cost is far
  below the larger group's, and `y` alone costs ∝ `I·J` against ∝ `I·J·K`.

**MTTKRP** (`ijk,jl,kl->il`):

| Group | `Dom_size` | Branch | Open solver's answer |
|---|---|---|---|
| `x` alone | `j*l + k*l` | solver | tiles `X/2, X/2, 1`; `X = 2S`; ρ = `S` |
| `u` alone | `i*j*k + j*k*l + i*l` | solver | `X = 3S`; ρ = `√S/2` |
| `x` and `u` fused | `i*j*k + i*l + j*l + k*l` | solver | `I = J = K = (2X/5)^(1/3)`, `L = (2X/5)^(2/3)/2`; `X = 5S/2`; ρ = `S^(2/3)/3` |

- The fused row is the four-projection relaxation of
  [note 3](../papers/notes/mttkrp.pdf). At the best budget its tile is
  `I = J = K = S^(1/3)`, `L = S^(2/3)/2`, the parameters Deinsum's Fig. 4
  prints.
- The output projection `i*l` is expected in the fused group's `Dom_size`.
- Expected selection: the fused group.

## Next steps

1. Push, if `main` is still ahead of `origin/main`.
2. On the remote server, from a clean clone:
   `cd repro/upstream-soap && ./bootstrap.sh && ./run.sh`. Check
   `observed/summary.md` and send `observed/` back.
3. Compare the fusion and MTTKRP records with the predictions. Record what
   differs.
4. Fill tickets [06/02](tickets/06-upstream-soap/02-fusion.md) and
   [06/03](tickets/06-upstream-soap/03-mttkrp.md): observations, the mapping to
   our model, what can be reused. Close the first box of 06/01 once the
   clean-clone run exists.
5. Milestone 07 in ticket order: 07/01, 07/02, 07/03, 07/04.

## Questions waiting for the user

- Does the local preflight count for the two ticked boxes of ticket 06/01, or
  only the remote run?
- Should this handoff be committed, or stay local?
- After 07, the next milestone is expected to be dense RI-TJ, but no spec
  exists. The user wants to discuss the fundamentals first.

## Working notes

- Pushing from an agent's process needs the user's SSH agent. Without it Git
  answers `Permission denied (publickey)`.
- `/tmp/opencode/deinsum-preflight.L6sH7kS0` (333 MB) is the other agent's
  local harness, with its own virtual environment. It is outside the
  repository and safe to delete.
- `/to-spec` and `/to-tickets` are invoked by the user only.
- A claim of optimality needs a lower bound and an attaining schedule, replayed
  independently.
