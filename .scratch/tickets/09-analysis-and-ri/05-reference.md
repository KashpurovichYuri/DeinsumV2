# 09/05: Check the dense reference with explicit index sums

**What to build:** An independent executable T and one-iteration reference
on the [benchmark cases](../../specs/09-analysis-and-ri.md#shared-cases).

**Blocked by:** [09/04](04-benchmark.md).

**Status:** ready-for-agent

- [ ] Compare NumPy contractions with independent index loops on `(1,1,1)`, `(3,5,2)`, `(4,2,3)`. Verify `G,V,J,H,K,Y` individually, a supplied-G start and `h+Y`. Keep package declarations, planning and replay out of both references.
- [ ] Catch `G[s,m,P]` substituted for `G[m,s,P]` on nonsymmetric data. On physically symmetric data compare the literal RI equations with the shared-H formula.
- [ ] Include a half-integer K, a sign error detector, a nonzero h and documented tolerances on nonexact data. Check raw vs transformed values with `X=L Lᵀ` on a tiny matched input.
- [ ] Archive commands, seed, versions, precision, expected outputs and the first mismatch if any.
