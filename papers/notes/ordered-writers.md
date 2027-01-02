# A9: ordered writers, version finality and full factorization controls

**Status (2027-01-02):** finite reference graph, strict physical replay,
exact symbolic stage work and a sufficient symbolic multiwriter role
proof. This is not yet arbitrary-vertex recomputation, a general SOAP
Theorem 1 implementation, the complete PolyBench source census, or a
parallel I/O proof.

## Shared representation, distinct contracts

An OrderedProgram maps independent statement IDs to existing
Statement objects. It reuses the exact affine domain parser, Access,
Point and Word. Word is a physical address, whereas Version(word,
writer) identifies the actual logical value (writer=None for input).
An accumulator's uninitialized free zero has no input Version. An
explicit reference loop order, optionally with a common outer prefix,
identifies the last producer of each read; it is not a global
execution barrier. Repeated labels in accesses give diagonal images,
not independent axes. In the unique-writer adapter, the ID is still
the result name, so existing Program sources agree exactly.

The pinned DaCe `dace/transformation/estimator/soap/sdg.py:923–956`
(_get_SSA_dim) detects a common input/output base access and selects
missing iteration variables from innermost ranges (falling back to
loop ranges). In `soap.py:603–646` it conditionally adds SSA dimensions
to projection roles. Adopt distinct logical versions and temporal
roles; do not identify an SSA coordinate with a second physical
address or infer last-writer order from a heuristic choice of range.
Here the explicit reference timestamp (outer coordinates, stage,
remaining loop coordinates) lets us prove last-writer implications.

`compile_versions` is the finite correctness oracle, with exact RAW
source edges and physical predecessors for WAW/WAR. VersionGroup
records imported/exported produced values, initial reads and original
final versions. An exported version of final storage need not be
stored simply because it crosses a group. The finite compulsory floor
is the set cardinality of actual initial reads plus changed requested
final words, not the sum of separate statements' floors.

`replay_ordered` checks a trace of Point and Move at a stated capacity:
each point runs once, source versions must be resident, previous
physical writer must-have run, a still-read version cannot be
overwritten (except its own read slots in that update), live values
cannot be discarded without a saved copy, and changed final words
must be stored. One version per physical slot in each tier; a memory
write invalidates the old slow copy. The separate `trace_ordered`
is a conservative retention/eviction lowering, not a tile optimizer.
It can consume alternate legal orders, and replay is independent.

The existing Program, replay, analyze_certified and sweep contracts
stay unchanged. OrderedProgram adapts their unique-writer source
model but does not inherit their proof rules. Later consolidate
physical replay internals with sweep replay once both interfaces
agree, rather than changing the existing stencil contract now.
No new third-party solver dependency is needed.

## Full controls and exact symbolic work

For each common outer k, unpivoted right-looking LU (2020 §6)
divides A[i,k] by A[k,k] for i>k, then updates the full trailing
square A[i,j]-=A[i,k]*A[k,j] for i,j>k. Cholesky normalizes A[k,k],
divides A[i,k], then updates A[i,j]-=A[i,k]*A[j,k] over k<j<=i,
using the lower factor, **not** the untouched upper triangle.
The exact volumes, derived by the shared ordered-domain polynomial
counter (no fitting or scalar source enumeration), are

| Control | Stage | Polynomial |
|---|---|---|
| Scaling + GEMM | scale | IJ |
| Scaling + GEMM | product | IJK |
| LU | divide | N(N-1)/2 |
| LU | update | N(N-1)(2N-1)/6 |
| Cholesky | sqrt | N |
| Cholesky | divide | N(N-1)/2 |
| Cholesky | update | (N³-N)/6 |

Both factorizations prescribe 20 scalar operations at N=4. These
are the specified right-looking algorithms, not a claim that every
loop and version of the pinned PolyBench dot-product implementations
has been matched. Numeric LU uses exact rational division; Cholesky's
exact numeric control requires positive rational-square pivots. The
dependency-only replay accepts shapes regardless of numerical data.

For N>=2 the finite LU compulsory ledger reads N² addresses and
stores N(N-1) (first row already final); for Cholesky it reads and
stores the N(N+1)/2 lower-triangular addresses. At N=4 respectively
28 and 20 transfers. Verified by independent reference loops and
known factors, including diagonal writes and unchanged upper storage.
The complete symbolic compulsory-image union is still open; these
formulas are derived here for the controls, not hard-coded into the
engine. For N=1 LU has no updates and no mandatory transfers.

## Cross-writer finality proof

The new `analyze_ordered_projections(program, statement)` derives a
sufficient certificate for a selected three-coordinate accumulating
product. Every role storage is initially available; every writer
of that storage must read its own prior value. That ensures a word's
first physical touch in a phase is paid by a load or phase entry,
even if its first touch is in an uncounted statement.

For each factor, and every writer of its array, take two copies of
their iteration variables. Identify output and factor address
coordinates (including repeated diagonal labels). Close the
strict/weak domain order relations. A strict cycle proves that the
writer and factor have disjoint images. Otherwise prove the writer's
timestamp lexicographically earlier than the reader:
1. common outer prefix;
2. statement stage;
3. same-statement local loop order.

When an axis comparison is weak, continue only with the equality
case; a strict earlier inequality finishes the proof. If neither
disjointness nor earlier order is derivable, refuse. This proves
the read sees the globally terminal version of the addressed word,
even against writers outside the counted subgraph. Unlike the finite
reference graph, this proof does not enumerate updates. It accepts
ordered-domain comparisons and unshifted coordinate writer images;
arbitrary affine maps and offsets need a more general solver.

For LU the certificate checks A[i,k] against the divide (earlier
stage) and update (earlier k: writer k'<column=k). A[k,j] is outside
the division's strict lower region, and its update writer has
k'<row=k. Consequently, the lower and upper factor images are
disjoint over the **whole** phase, not merely for one k.
For Cholesky, both factors come from the lower region: sqrt writes
are diagonal and disjoint; division precedes update at this k;
other updates to those addresses have earlier k. Their images
overlap and must share the factor budget.

## Phase marks, bounds and comparison

In a strict physical trace mark loads, stores and the terminal
writer of each address of the destination storage when a same-array
factor exists. This terminal writer may be a division or another
uncounted stage, not the last counted update. At most B=the
physical size of the destination artificial marks occur. The
initial/factor roles need no artificial creation marks: every
writer reads its previous value. Distinct physical addresses
touched in the phase are charged by its entry and loads; if an
address is both a counted accumulator and terminal factor within
a phase, its terminal writer separates those roles and pays a
single additional mark. The two factor roles have either disjoint
images or one shared union, so no additional split is needed.
Thus the sum of group image sizes is at most X in an X-S-mark
phase.

The existing Loomis–Whitney/AM–GM caps then apply to the arbitrary
set of counted product updates. For distinct LU roles:

    chi(X) = (X/3)^(3/2)
    X0 = 3S
    rho = sqrt(S)/2.

For Cholesky's shared roles use the union; reflect the strict lower
off-diagonal subset and apply the stronger cap

    chi_strict(X) = sqrt(2)*(X/3)^(3/2)
    rho_strict = sqrt(S/2).

The strict counted volume is N(N-1)(N-2)/6, excluding diagonal
updates. Thus the full ordered LU lower-bound leading term is
2N³/(3 sqrt(S)), while the full right-looking Cholesky certificate
still gives N³/(3 sqrt(2S)). The coarser cap counts the full lower
triangle but is weaker in the bulk regime. The finite bound
specializes the exact integer cap and uses

    Q >= max(Q_comp, (X-S)*max(0,ceil(W/floor(chi(X)))-1) - B).

The default finite API uses Q_comp=0 to avoid materializing the
graph at large N; exact_compulsory=True uses the reference ledger
on small instances. These counts hold under the certificate's
**strict physical ordered versions** contract. The Scope field
records the correction's compute-once requirement; it is not a
claim about other CDAG/memory contracts. For the leading cubic
terms require S growing, sqrt(S)/N -> 0 (last-phase and O(N²)
root corrections lower order) and the fixed declared domains.

The 2020 LU §6 analysis separately argues that S1 has intensity at
most one (Lemma 6) and its output reuse does not change S2's access
size (equation 7). Here every division has a distinct terminal
lower-panel output requiring its final store; W1 such stores are
compulsory. **Do not add W1 to the phase count** without proving
disjoint charging. The established result is a native strict
physical proof of the same leading sequential S2 coefficient on
the paper's complete two-stage declaration, not a reproduction of
the paper's unrestricted recomputation/parallel reuse argument.
See [2020 reference details](recomputation-contracts.md).
The full Cholesky result confirms that adding division and sqrt
does not itself remove the factor-role gap in this proof. It does
not disprove a stronger global/asymptotic Cholesky bound.

## Reproducible checks

    from deinsum import (ordered_lu, compile_versions, analyze_ordered_projections,
                         trace_ordered, replay_ordered)
    p = ordered_lu(16)
    certificate = analyze_ordered_projections(p, "update")
    assert str(certificate.candidates[0].term.leading) == "(2/3*N^3)*S^(-1/2)"
    assert compile_versions(p).compulsory == 496
    assert certificate.finite_bound(8, exact_compulsory=True).value == 654
    assert replay_ordered(p, None, 8, trace_ordered(p, 8)).traffic == 4065

Tests compare independent loops and source identities, known exact
factor matrices, anti-dependencies, repeated operand slots, finite
phase budget/image checks on complete traces, and refusal of
non-final factors or unpaid creations. The no-enumeration test
derives LU at N=10000 with point enumeration disabled.
`table2_symbolic.py` adds full multiwriter supplemental comparisons
of GEMM, LU and Cholesky without increasing the row count.

## Next seam

The next task is the version-vertex CDAG contract: explicit red and
blue pebbles on Version (not Word), repeated vertex executions,
final-output ancestry selection and independently replayable small
witnesses. In that model multiple versions of the same physical
address can be resident simultaneously and consume distinct words;
the current physical overwrite and terminal-mark argument cannot
simply be reused. Reproduce the 2020 LU generated-data/reuse lemma
with checked selected occurrences, then investigate Cholesky and
SYRK. Extend symbolic compulsory union, support general affine
last writers, and integrate with proof selection and tiling only
after naming those contracts. The finite version ledger is an
oracle for these symbolic rules, not a required materialization
step of the scalable engine.
