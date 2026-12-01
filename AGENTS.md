# Sequential I/O for tensor contractions

Declare each supported dense, ordered contraction once; derive projections,
dependencies and replay checks from that declaration. From classical GEMM,
test fusion on the [two-statement example](.scratch/ordered-contractions/spec.md)
before Deinsum's MTTKRP.
The first chemistry target is **dense RI-TJ** (Eq. 9 of the paper in `papers/ri/`):
one Coulomb build with the transformed three-center integrals supplied. Keep
the auxiliary index and both atomic-orbital indices explicit. RI-J with raw
integrals and the inverse metric (Eq. 6) is a different program.

## Model and evidence

- Measure reads plus writes in scalar words between slow memory and an initially
  empty fast memory of capacity \(S\). Specify the inputs and final outputs of
  each contraction. For \(C=AB\), inputs start in slow memory, accumulators start
  at zero without a read, and the completed output must be stored in slow memory.
- Optimize over all legal interleavings of the prescribed updates. Keep each
  reduction in its stated order; allow neither reassociation nor recomputation.
  Both operands and a distinct, in-place accumulator must fit simultaneously,
  including on its first update.
- Prototype in Python. For a claimed optimum, give both a lower bound and a
  schedule that attains it under the same assumptions. For a tiny exact search,
  explain why its search space is exhaustive and retain a witness that can be
  replayed independently to check dependencies, capacity, traffic, and output.
- Use [GLOSSARY.md](GLOSSARY.md) for the meanings of indices, graph edges, and
  I/O quantities. Describe each module's role and give runnable examples in
  public docstrings where units, ordering, or memory assumptions affect use.
- Follow COSMA/SOAP/Deinsum notation for I/O and the RI paper for chemistry.
  Identify the equation, figure, or section being used and explain any change
  of symbols or assumptions. Treat `papers/gpt/` and `papers/z-ai/` as research
  notes whose claims need verification.

## Working together

Review one mathematical milestone at a time: use `to-spec` to formulate the
problem and `to-tickets` to agree on tasks before implementation. Use the
`codebase-design` skill when changing code or writing
about its interfaces. Keep paper figures tied to a derivation or a replayable schedule.
Defer the general SOAP engine, RI-K, and distributed execution until the
sequential examples they depend on are understood.
