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

## Final regression record

The second full discovery run collected 600 tests: 599 passed and one
wall-clock assertion failed at 53.04 ms against its existing 50 ms limit
(`test_model.RuledWorkTests.test_the_work_of_a_ruled_domain_costs_the_same_at_a_thousand_as_at_four`,
LU-shaped domain at extent 1000). The computed work remained correct.
Five isolated runs of that test passed. A local repeated comparison of
the same 1000-extent declaration (25 trials per version, no other change
to the timer) measured median/max 32.57/40.41 ms at the pinned main and
29.33/38.40 ms with the symbolic changes. Neither sample crossed 50 ms.
These timings show no reproducible slowdown in this check; they are not
a general performance guarantee. The original timing threshold was left
unchanged. After the final Unicode guard and documentation corrections,
32 focused tests covering the symbolic, ruled-domain, source and README
checks also passed.

Reproduce with `PYTHONPATH=src python -m unittest discover -s tests -v`
and, separately, `PYTHONPATH=src python -m unittest tests.test_model.RuledWorkTests -v`.
