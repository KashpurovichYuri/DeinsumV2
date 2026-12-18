# 04: Check the charged projections of a reduction-free product

**What to build:** Make `phase_bounds` and `phase_local_holds` use the same declaration check for the [product proof](../../specs/07-recomputation.md#product-projections-across-statements). Check coverage on the composed accesses; then sum their weights by tensor identity to bound distinct charged storage. Feed those exact rational weights to the existing work-cap calculation. Keep the public operations and the separate compute-once result.

**Blocked by:** [03 — Prove rule-qualified bounds](03-phase-proofs.md) (done). No replay changes are needed for these strict witnesses.

**Status:** closed. `30b5c4b` records the derivation and witnesses; `e92b24a` implements the correction. See the [review at `8cf26bd`](../../HANDOFF.md#review-of-the-pre-08-corrections).

### Reproduce the two failures

From the repository root run `PYTHONPATH=src python papers/notes/product_projections.py`. The [witnesses](../../../papers/notes/product_projections.py) replay under `False`, check the full signed output against a direct sum, and attain compulsory traffic. The wrong numbers below are observations at `3d0c178`, **not** expected bounds after correction.

| Declaration | What the proof misses | Replay at the same capacity and rule |
|---|---|---|
| `x[i,k,j]=B[i,j]D[j,k]`; `U[i,j]=Σₖ T[i,k]x[j,k,i]`; `I=J=64`, `K=24` | The consumer reads `B[j,i]` and `D[i,k]`. Only `B` and `U` cover `j`, with total weight `2/3`. At `S=51,X=128` the claimed unrestricted count is 12,012. | Retain `T[i,:]` and `D[i,:]`; for each `j` load `B[j,i]` once and make/consume one product per `k`. 7,168 reads + 4,096 writes = **11,264**; peak 51. |
| `x[j,k,l]=A[j,l]A[k,l]`; `U[i,l]=Σⱼₖ T[i,j,k]x[j,k,l]`; `I=J=K=2`, `L=32` | The two factor projections can charge the same words. At `S=13,X=33` the locality check says true and the conditional count is 140. | Preload eight `T` words. Each column has four marks: two factor loads and two first output creations. After the first three columns a full phase holds five columns (40 consumer updates, claimed cap 36). 72 reads + 64 writes = **136**; peak 13. |

### Acceptance

- [x] On the transposed counterexample retain only the three-projection result (11,264, with its compute-once scope). `phase_local_holds` refuses an unsupported count even on an empty trace. It should not certify a count at a capacity rejected by `phase_bounds` either (e.g. `S=2` for three distinct required words).
- [x] On the shared-factor witness the role cover holds. The tensor weights are `(2/3,2/3,1/3)` on `T,A,U`; `3125·58³ ≤ 16·33⁵ < 3125·59³`. At `S=13,X=33` return caps `(36,94,58)` and values `(136,136,136)` for compute-once, mixed and phase-local respectively. The trace still meets locality, now with a valid bound. Also exercise a direct operand sharing a factor: `x[i,k]=A[i,k]B[k]`, `U[i]=Σₖ x[i,k]A[i,k]`. At `I=2,K=3,S=3,X=8`, weights `(1,1/3,1/3)` on `A,B,U` give caps `(4,10,6)`. Equal entries in differently named tensors do not merge their weights.
- [x] Accept a **valid** change of coordinates: write `x[c,a,b]=v[a,c]w[b,c]`, read `x[l,j,k]` on the left of `T[i,j,k]` in the MTTKRP consumer. The actual factors are `v[j,l]` and `w[k,l]`. At `I=2,J=2,K=3,L=4` give `(a,b,c)` extents `(2,3,4)`; at `S=3,X=6` the canonical values are `(45,40,69)`. At all extents eight reproduce the strongest `(value,X)` pairs `(2498,22),(1551,19),(3212,19)` at `S=8`, and `(2368,1488,3060)` at the common `X=20`. Rejecting all differing label spellings would lose this valid proof.
- [x] Keep the existing final-output, reduction-free, external-input and phase-cut controls. Extend the public premise tests rather than testing a private map helper. When demonstrating locality at several budgets, give each check the complete trace from its beginning.
- [x] Prove composition and the union-address budget in the addendum to [note 4](../../../papers/notes/recomputation.tex), with independent executable checks.
- [x] Update the public docstrings and README to describe the implemented check. Run both witnesses and `python -m unittest discover -s tests -v`; record the implementation revision and results here. No solver run, new budget search or change to the published family is required.

**Verification at `8cf26bd`:** both signed witnesses reproduced the traffic and peaks in the table. The transposed case returned only the compute-once 11,264; the shared case passed locality and attained its corrected 136. The finite checks below passed. [`tests/test_bounds.py`](../../../tests/test_bounds.py) exercises the public premise checks, including a direct operand sharing factor storage. All 146 package tests passed, including the three module commands.

**Independent check of the derivation:** the witness script also permutes the producer output dimensions `abc` and the consumer read dimensions `jkl` independently and tries both operand positions. At `(I,J,K,L)=(2,2,3,4)`, following `producer(word)` at all 48 consumer points in each of 72 declarations gave the composed factor addresses on all 3,456 points. The fixed weights cover 24 declarations (the common maker axis `c` maps to `l`) and miss 48. At all extents two, on the covered `x[b,c,a]`/`x[k,l,j]` variant, it checks both projection inequalities on all 65,535 nonempty sets of consumer points, first with distinct factors and again with shared storage and coefficient 16. These finite checks support, but do not replace, the [phase argument](../../specs/07-recomputation.md#product-projections-across-statements).
