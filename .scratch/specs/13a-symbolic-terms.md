# A3 follow-up and A4 symbolic terms

## Goal and acceptance

Derive SOAP Table 2 results from declarations, rather than storing expected
expressions in the engine. This milestone closes the identified A3
declaration mismatches and adds a native symbolic path for a restricted
class of A4 statements. The [Table 2 census](../../papers/notes/soap-table2.md)
remains the acceptance register for the complete goal.

1. Verify the actual PolyBench 3MM fork with non-square dimensions and a
   numerical reference; retain the legacy chain as a separate control.
   Independently specify each source nest's inputs, implicit accumulator
   reads and required outputs. Compare source versions and compulsory
   traffic as well as points; include negative tests.
2. Derive rectangular domain volumes and exact image volumes as symbolic
   polynomials, with explicit dimension aliases preserved in the declaration and shape equalities.
   Support the common equal-extent ordered domain work volumes as well, including
   triangular and strict triangular chains, without interpolation.
3. For a single fresh statement in the justified phase-count scope (including supported ordered domains), certify
   fractional cover (incidence and dual), grouped tensor weights, exact
   cap, stationary budget or limiting branch, intensity and work/intensity.
   Expose the continuous equality box only when the budget equality is
   checked; distinguish a cap from an attaining schedule. Identify when
   the box violates extent constraints. Do not treat a continuous leading
   term as a finite lower bound. Reuse existing integer phase counts.
4. Test independent rectangle and equal-extent specialization, repeated
   storage, non-square shapes, linear exponent, domain count, and extent
   saturation. Compare against independent formulae and small replay.
   Unsupported cases (offsets, in-place versions, several statements,
   general ruled domains) retain explicit reasons, not a guessed proof.

This continuation of stage 13 leaves the roadmap’s stage 14 (symmetry and layouts) intact.
The symbolic path uses exact rational coefficients and rational powers,
with the existing solver seam. No kernel-name recognition, fixture lookups,
or numeric fitting. A4's clipped optimization, A5's projection/version
lemmas, and the A6–A9 joint accounting remain separate steps. Do not claim
that a Table 2 row is proved solely because a reference formula agrees.

## Upstream correspondence

DaCe's pinned `SoapStatement.solve`, `simplify_dom_size` and
`MaxRho.m` transform the domain/objective and solve for a continuous budget
and lengths. Adopt the stationary-budget relation; replace sample-based
selection and heuristic removal of negative terms with exact certificates
and explicit scope. Preserve the existing finite/native analysis independently.
