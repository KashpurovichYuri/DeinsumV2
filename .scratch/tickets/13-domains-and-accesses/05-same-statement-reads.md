# 05: Same-statement reads

**What to build:** Let a statement read values its own earlier updates produced, as a stencil in
time or an in-place factorization does: each read names the producing update, which the declared
loop order puts before its reader, and replay refuses a trace that runs a reader first. The
paper's first example and the update statements of its LU and Cholesky rows declare and replay
through the same `Program` as a GEMM.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the decisions on a read's version and on a same-statement read's producer.

**Reading first:** the pin's SSA dimensions and versions (`_get_SSA_dim`, `AccessParams.ssa_dim`), reviewed with `code-review`'s two axes against the paper's §3 before implementation, as the [plan directs](../../plans/soap-engine.md#reviewing-the-pin-before-an-interface-is-settled); its adopt, adapt or replace lines are cited in the decisions.

**Blocked by:** [04 — Domain rules](04-domain-rules.md), which needs [02 — Sources as versions and the update in place](02-sources-as-versions.md).

**Status:** ready-for-agent

- [ ] A read whose address this statement also writes names the update that produced the version at the reader's canonical position. The producer must precede its reader in the declared loop order, which the difference of their coordinates at the first axis where they differ settles on the affine structure, without visiting updates; a read whose producer follows it is refused, naming the two. Control of the refusal: a stencil reading `A[i,t+2]` while it writes `A[i,t+1]`.
- [ ] Control, Example 1: `A[i,t+1] = (A[i−1,t] + A[i,t] + A[i+1,t])/3 + B[i]` for `t ≥ 1` and `t ≤ i < N − t`, in exact rationals. `sources` names the update `(t−1, i±1)` and `(t−1, i)` for each read and the input word for `t = 1`; at `N = 5`, `T = 3` the points are `(1,1),(1,2),(1,3),(2,2)`, compared with the paper's nest. Statement order replays with values against a plain-loop reference, counts stated in the test. A trace with `t` innermost, `(1,1),(1,2),(2,2),(1,3)`, is refused at `(2, 2)`, whose read `A[3,2]` is produced by `(1, 3)`.
- [ ] Control, in place: the LU row's update `A[i,j] -= A[i,k]·A[k,j]` for `k < i` and `k < j`, in place with `A` an input, thirty points at `N = 5`; the read of `A[i,k]` at `(k,i,j)` names the update `(k−1,i,k)` for `k ≥ 1` and the input word for `k = 0`; and the Cholesky row's, `k < j ≤ i`, twenty points at `N = 5`. Each replays in statement order against a plain-loop reference of exactly that computation, counts stated in the test. A trace that visits `k` from `N−1` down is refused at its first update, whose sources are not yet produced; a trace with `k` innermost within each `(i, j)` is legal, since it keeps every chain in order and every read's producer before it.
- [ ] `analyze_io` on each returns the compulsory floor and a reason naming the same-statement dependence for the capacity term.
- [ ] The ticket records that the paper's LU and Cholesky rows are their update statements: the factorizations with their divisions interleaved between steps need a joint order of two statements and are the multi-statement milestone's controls.
- [ ] An output access with offsets may leave addresses no point writes, as Example 1's boundary does: for an array updated in place they keep their input value and remain outputs, never stored; for a fresh array decide between refusing the declaration and counting such an address as written once, and test it. (Left by 03, which accepts the declaration and whose replay refuses at the end.)
- [ ] A statement that reads its own in-place array through another access, LU's shape, is accepted today and charged version 0 only at its unwritten addresses, its other reads being taken as completed versions. Settle with the reads what such a statement reads at version 0 and re-check `compulsory` on LU's and Cholesky's declarations against replay. On such a declaration `analyze_io` raises today (`fallback` and `candidate()` with an out-of-order read) where the spec says never an exception; make it answer the floor with a reason until the reads make the statement order legal.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.
