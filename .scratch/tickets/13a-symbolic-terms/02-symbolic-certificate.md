# A4: Derive a symbolic statement certificate

- [Spec](../../specs/13a-symbolic-terms.md), acceptance 2–4.
- Blocked by 01 for source-row validation.
- Keep exact dimension constraints and volume; derive cover cap and
  stationary/limiting intensity; report extent regime and finite check.
- Compare to paper and captured upstream terms, documenting differences.
- Leave unsupported joint and version-dependent claims explicit.

## Evidence and review

- The [proof note](../../../papers/notes/symbolic-a4.md) derives the
  ordered-partition volume, fractional-cover cap, exact coefficient,
  continuous optimum/limit of the cap, and finite phase theorem.
- `papers/notes/table2_symbolic.py` checks four symbolic terms algebraically,
  including shared storage and a fresh ruled domain. Work-only and joint
  cases retain reasons. The test suite includes finite/replay comparison,
  unit-depth and all-data-fit checks, distinct dimensions, and exactness.
- Independent specification review checked 1,440 ordered-domain counts and
  5,373 update subsets of small contractions. Independent standards review
  checked 343 projection patterns. Findings addressed: reserved symbol
  collision, uppercase extent vs axis bound, duplicate/inexact polynomial
  terms, revalidation of reconstructed finite certificates, mixed-case and
  Unicode extent references, and numerical
  expectations vs exact enclosures.
- Not done: active extent optimization, a global choice of optimal constant
  among exponent-minimal covers, general affine/translated images,
  same-statement version proof and joint accounting. No attained optimum
  is claimed. The finite group analyzer remains unchanged.
- All 595 tests in the full regression run passed before the declaration-alias
  extension; the subsequent focused regression included 289 tests and passed.
  Source declarations now carry their symbolic dimension families; the audit
  invokes the triangular and symmetric controls without supplying aliases.
- The final review confirmed the mathematical scope and direct specialization
  without caller aliases. Each remaining review correction has a targeted
  regression (15 symbolic/polynomial and 8 control/README tests passed).
