# A3: Correct declaration identity and independent ledger

- [Spec](../../specs/13a-symbolic-terms.md), acceptance 1.
- Correct 3MM source graph; keep the legacy control.
- Compare independent initial values, outputs, reads, versions and compulsory
  count; reject mismatched declarations without crashing.
- Verify non-square arithmetic and deliberately incorrect declarations.

## Evidence

- The source 3MM uses X=AB and Y=DE before C=XY. On the asymmetric
  2×3×2×4×3 case it performs 48 updates versus the legacy chain's 52;
  independent numeric replay gives 32 reads, 6 writes and peak 21.
- The ledger checked 21 declarations with zero differences. Negative
  cases reject mismatched initial input, accumulator mode and missing or
  out-of-domain points. It compares producer statement identity and
  coordinates, the source statement order, and compulsory count.
- Cholesky producer coordinates and initial reads were corrected;
  source substitutions are explicit. The other 22 PolyBench names and
  eight non-PolyBench applications still need source declarations.
