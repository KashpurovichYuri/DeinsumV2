# I/O for tensor contractions

**Goal:** Deinsum's method rebuilt as a native SOAP engine in DaCe's shape,
extended to multi-statement programs. Give any statically analyzable
loop-nest program an automatic, checkable I/O analysis: for a stated execution
contract, a certified lower bound, a tile, a schedule that replays and a
decomposition as data. Every number either matches the pinned DaCe/Deinsum
pipeline or names the difference.

Declare each supported program once; derive projections, dependencies and
replay checks from that declaration. Follow the
[engine plan](.scratch/plans/soap-engine.md) until its phases land, then the
[09–20 roadmap](.scratch/plans/09-20.md). SOAP is the primary method. Study
the pinned DaCe counterpart before settling a new interface; record what to
adopt, adapt or replace and why. Keep the mathematical method replaceable
independently of its solver, and keep certificates and replay on exact
rationals from the standard library; every other dependency sits behind a
seam.

The RI program, in variations to be chosen later, is a deferred application
of the engine. General and correct SOAP coverage comes first; do not
introduce RI-specific proof rules or prioritize RI-TK before it.
Its first variation is RI-TK, `is,msp->imp` then `imp,inp->mn`, for which no
bound is known: what the engine states for it is a result to derive under
each contract. The controls before it are 2MM, the chain of Deinsum's §II,
fusion, MTTKRP, and a stencil and LU. The [RI benchmark](.scratch/specs/09-analysis-and-ri.md#benchmark-contract)
and the [six RI controls](.scratch/specs/09-ri-sequences.md) keep their ticket
paths, under the aliases RI-01 through RI-08, and wait for the engine's
fundamentals.

## Project structure and entry points

- [`src/deinsum/`](src/deinsum/) is the single installed package. Start with
  its public imports and the [runnable example](README.md#use-your-own-declaration).
  `model.py` owns domains, accesses and value sources; `graphs.py` queries them
  and lists the statement groups a report may count. `schedules.py` constructs
  traces or compares supplied candidates; `replay.py` checks the trace
  independently. `solvers.py` answers the cover problem at the solver seam, by
  exact vertex enumeration by default and through an optional adapter behind the
  `solver` extra; `covers.py` certifies what it answers and caps the work of a
  tile from the cover; `bounds.py` implements phase bounds, for one statement or
  a group of them, each with the traces it covers; `exact.py` searches tiny
  scalar orders.
- [`kernels/`](src/deinsum/kernels/) holds the worked declarations, specialized
  loop orders and retained witnesses. They use the shared `Program`, `Point`,
  `Word`, `Move` and replay result. Put a rule in the shared package when its
  assumptions can be stated and checked without recognizing a kernel by name.
- [`tests/`](tests/) exercises public behavior, independent numerical references,
  tiny enumerations, executable docstrings and the installed module command. Keep
  it flat: name files for the module or kernel whose guarantee is under test.
  Install with `python -m pip install -e .`; run `python -m deinsum gemm`
  (or `fusion`, `mttkrp`) and `python -m unittest discover -s tests -v`.
- [`benchmarks/`](benchmarks/) holds versioned benchmark cases as plain data
  outside the installed package: a manifest of the requested paths and
  contracts, the fixtures, the generator that reproduces them, and the
  reference that evaluates the equations on them. Read one revision through
  the standard library from the pilot, the package's tests and the isolated
  captures alike, importing none of the others. Change a case's meaning or
  inputs only under a new revision; numerical results and measurements are
  recorded in their tickets.
- [`repro/upstream-soap/`](repro/upstream-soap/) reproduces the pinned upstream
  analysis on a remote server. It stays outside the installed package and needs its
  own environment; its solver is a seam with an open default.
- [`papers/notes/`](papers/notes/) pairs derivations and figures with replayable
  programs. The [note index](papers/notes/README.md) distinguishes current
  proofs, open discrepancies and historical evidence. [Specs](.scratch/specs/) are numbered by milestone; keep one
  [ticket directory](.scratch/tickets/) per matching milestone and number
  tickets in dependency order. Link specs, blockers and verification evidence.

## Model and evidence

- Measure reads plus writes in scalar words between slow memory and an initially
  empty fast memory of capacity \(S\). Specify the inputs and final outputs of
  each contraction. For \(C=AB\), inputs start in slow memory, accumulators start
  at zero without a read, and the completed output must be stored in slow memory.
- The verified model optimizes over all legal interleavings of the prescribed
  updates. Each reduction keeps its stated order, without reassociation, and
  both operands and a distinct, in-place accumulator fit simultaneously,
  including on a first update. Recomputation is an option of `replay`, and its
  default follows SOAP and Deinsum: an intermediate may run more than one pass,
  a final output is computed once under every rule, and `False` computes each
  point once. State the rule a result assumes, and the premise it needs to
  carry over from one rule or one declaration to another, checked on the
  declaration. A relaxed mode, such as choosing a contraction path with
  opt_einsum, may be added as an option once its own accounting and replay
  rules are stated.
- Prototype in Python. For a claimed optimum, give both a lower bound and a
  schedule that attains it under the same assumptions. For a tiny exact search,
  explain why its search space is exhaustive and retain a witness that can be
  replayed independently to check dependencies, capacity, traffic, and output.
- Compare four distinct results: a SOAP-style bound, with the traces it
  covers; an executable schedule as in COSMA; the lowest replayed traffic over
  a supplied family; and the tiny global threshold at compulsory traffic.
  Compare a bound with replay at the **same capacity** and on a trace inside
  its scope, and keep independent tiny counts. Deinsum's statement-grouping
  analysis does not enumerate scalar orders.
- For planned distributed work specify initial copies, required owners,
  arithmetic, rank balance and local storage. Distinguish local I/O, aggregate
  sends, maximum sends per rank and measured communication. Require a matching
  proof and independent replay for a tightness claim under one contract.
- Use [GLOSSARY.md](GLOSSARY.md) for the meanings of indices, graph edges, and
  I/O quantities. Start function docstrings with an imperative verb and its
  object (e.g. “Count consumer updates”). Give small helpers a purpose line;
  document each module's role and give user-facing classes and operations a
  characteristic runnable example where units, ordering or memory affect use.
- Test public interfaces and their interactions. Exercise the smallest public
  operation that exposes the guarantee; if a search promises a feasible order,
  replay its witness. Name the test for the claim and show the inputs and expected
  result. Add a case for a distinct guarantee, failure mode or independent
  correctness check. Extend an existing case when only the data changes.
  Remove repeated checks with the same reasoning; keep independent evidence
  such as the tiny order counts. Private helpers do not need tests of their own.
  Use the fast/extended tiers for local feedback; normal discovery covers
  both and is required before release or schedule-search changes. Move
  host-dependent latency measurements to benchmarks while retaining
  deterministic correctness and complexity checks.
- Follow COSMA/SOAP/Deinsum notation for I/O and the RI paper for chemistry.
  Identify the equation, figure, or section being used and explain any change
  of symbols or assumptions. Treat `papers/gpt/` and `papers/z-ai/` (third-party
  notes kept out of the repository) as research notes whose claims need verification.

## Working together

Review one mathematical milestone at a time: use `to-spec` to formulate the
problem and `to-tickets` to agree on tasks before implementation. For a
milestone review, pin the commit range and use `code-review` to distinguish
standards findings from spec findings. Use the
`codebase-design` skill when changing code or writing
about its interfaces. Keep paper figures tied to a derivation or a replayable schedule.
Use the [pinned upstream reproduction](.scratch/specs/06-upstream-soap.md)
and [stage 09 comparison](.scratch/specs/09-analysis-and-ri.md#upstream-comparison)
for native SOAP work. Verify virtual-rank schedules before general distribution
search. RI's variations after RI-TK wait for the engine's fundamentals, and
their raw threshold and excess tickets follow distributed verification.

The skills come from a clone of [mattpocock/skills](https://github.com/mattpocock/skills).
Its location differs per install: each install lists the clone's `skills/` directory
under `skills` in `~/.config/opencode/opencode.jsonc`, and the project configuration
[`opencode.jsonc`](opencode.jsonc) names no path. It sets automatic compaction
at 85% of the model's usable input window.

Write every commit message as the same two parts, so the log reads as a list of like
entries. The subject is an imperative verb and what the commit changed, its one or two
largest changes, within 50 characters. The body, when the commit changed more than that or
the diff leaves a question, names the rest and says why the repository needed the change,
in at most three sentences. Write for a reader who has the repository and nothing else: name
kinds, not instances. A host, an account, a path, a date, a commit hash, a review round or a
count is an instance; the records, tickets and handoff keep those, and a message points to
them by name at most. A recurring kind of commit keeps its subject, so every recapture of
the records is `Recapture the records`.
