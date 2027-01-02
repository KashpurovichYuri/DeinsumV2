# In-place projection roles (A5, SOAP §5.1–5.2)

The phase proof for a fresh contraction cannot directly be applied to
a factorization that writes the same matrix it reads. This note gives
a sufficient, checkable version-split rule for a single statement.
The rule is based on the declaration, not a recognized kernel name.

## Static premises

Require a final in-place accumulating statement with two unshifted
factor accesses; the ordered-domain work must be symbolically derived.
The accumulator always consumes its previous value, so no first
access to an address can be a free creation. All chains of this final
output follow their prescribed steps exactly once.

For a factor access reading the output storage, prove that all its
potential producing points precede its consumer in the canonical
lexicographic loop order. Map each producer free axis to the consumer
coordinate that indexes the same address. Use weak and strict domain
inequalities and their transitive closure. If a producer reduction axis
is constrained below a mapped free axis which is no greater than the
consumer reduction axis, with at least one strict inequality, it is
earlier as well. Stop as soon as an earlier lexicographic position is
proved. A failure of this sufficient test is not proof of a dependence;
the certificate refuses rather than assumes finality. An unwritten
address is an original input, not a completed update.

For LU, the declaration says k<i and k<j. Every producer of A[i,k]
has reduction index k'<j'=k, and every producer of A[k,j] has k'<i'=k.
In the source control k is outermost, so both factors are completed
(or never written). For the dot-product Cholesky control, the producer
of A[i,k] has the same i and j'=k<j; the producer of A[j,k] has
i'=j<i. Its i,j,k order also proves completion.

Project the axis inequalities onto each factor's storage dimensions.
Different arrays are disjoint. For two accesses to the same array,
conjoin the projected relations on address positions; a strict
cycle proves disjoint images. Otherwise retain a single group and
charge its union. For LU these are respectively row>column and
row<column; for Cholesky both are row>column, so there is no split.
A per-k disjointness argument alone would not justify a phase with
many k values.

## Phase marking and the version split

The role of a written physical word changes monotonically from
accumulator to completed factor, and can change at most once. Charge
one artificial mark on the last update of each written chain when
same-storage factor reads exist. The number A of these marks is
exactly the output image cardinality, derived by the domain model;
some marks may be unnecessary, which only weakens the lower bound.

Cut the trace after each X-S marks (a load, store, or marked final
update; each operation contributes at most one). At entry there are
at most S resident words. A new physical word needs a load before its
first touch, because the statement accumulates in place. A word
counted in two groups in this phase must have had its last
accumulator update within the phase, paying the finalization mark.
There is no additional factor-to-factor transition: the factor
groups are either disjoint images or merged. Hence the sum of the
distinct role-group image sizes is at most X.

Apply the certified fractional cover to these grouped projection
sizes. Let c(X) be the exact floor of its cap and W the counted work.
Then

    Q >= max(Q_comp, (X-S) max(0,ceil(W/c(X))-1) - A).

This uses the existing finite budget maximizer. A is a global
correction, not an extra transfer or a charge per phase. It vanishes
relative to the leading N^3/sqrt(S) term when sqrt(S)/N -> 0,
as do the last-phase and lower-degree work corrections. The rule
does not assume the output is copied to a distinct physical array.
It is for the protected final-output chain, not arbitrary
recomputation of incomplete accumulators. For the narrower
shared immutable-factor SYRK case, [a selected-output-lineage argument](recomputation-contracts.md)
extends the mathematical bound to repeated vertices of the fixed CDAG;
this is not yet generalized version-level replay.

## Derived coefficients

For three compatible half-weight projections with disjoint factor
roles, weighted AM–GM gives chi(X)=(X/3)^(3/2). The usual stationary
budget is 3S, so rho=sqrt(S)/2. LU's work polynomial is
N(N-1)(2N-1)/6. The leading term is 2N^3/(3 sqrt(S)), matching both
SOAP 2021 Table 2 and the corresponding trailing-update term in
Kwasniewski et al. 2020 §6. The actual full PolyBench LU and pivoted
algorithms still require their additional operators and dependencies.

For two shared factors, grouping their half weights gives chi(X)=
2(X/3)^(3/2) and rho=sqrt(S). If the output is ordered i>j or j>i
(or a weak half), a stronger independent cap counts only strict
off-diagonal updates. Reflect this set by swapping i and j. Its
size doubles, both factor projections are contained in the same
factor union F, and the output projection has size twice C because
the reflected strict output pairs are disjoint. Loomis–Whitney
yields 2|H|<=sqrt(|F| |F| 2|C|), hence |H|<=|F| sqrt(|C|/2).
The resulting cap is sqrt(2)(X/3)^(3/2) and rho=sqrt(S/2).
Count the strict domain by adding the strict inequality to the
existing ordered symbolic constraints. This works also when the full
declaration includes diagonal updates, without charging those
updates to a proof that excludes them.

| Control | Derived strict leading lower-bound term | Table 2 |
|---|---|---|
| LU trailing update | 2N^3/(3 sqrt(S)) | same (different full source model) |
| Cholesky dot-product update | N^3/(3 sqrt(2S)) | N^3/(3 sqrt(S)) |
| Triangular in-place SYRK | MN^2/sqrt(2S) | MN^2/sqrt(S) |
| Right-looking bordered Cholesky control | N^3/(3 sqrt(S)) | not the original source |

The differing Cholesky and SYRK terms are certified weaker lower bounds.
The [separate discrepancy study](shared-factor-gap.md) distinguishes a local
Cholesky panel-cap witness from an asymptotically attaining **whole SYRK
schedule in the reduced ordered model**. It does not assert source or
contract equivalence with the paper.

## Why we may not simply split the Cholesky factors

For eight spatial rows i,j in 9..16, j<i, and eight reduction levels
k in 0..7, there are 224 prescribed updates. The two factor images
have union 64, and the output image contains 28 addresses. The
92-word role budget is enough for this subset, but (92/3)^(3/2)
is strictly below 224. The test builds an entire legal trace:
first complete the columns j<9, then load all 92 panel words,
execute the 224 updates without a transfer or a finalization mark,
store and release them, and finish the other updates. Thus even at
X=93 with S=92 a legitimate counting phase violates the conjectured
three-disjoint-role cap. This rules out that per-phase argument,
not another whole-program proof with additional premises. The parameterized
family and its asymptotic ratio are in the [discrepancy study](shared-factor-gap.md).

## Evidence and next cases

The tests compare algebraic coefficients without substituting sampled
dimensions; check each declared same-storage source against the last
producer on small instances; reject a genuine intermediate-version
read; enumerate arbitrary small subsets and check role caps by
integer powers; compare finite bounds and marked phases to independent
native replay. The exact budget optimizer retains the finalization
correction and compulsory floor. There is no claim of an optimal tile
or schedule. The [ordered-writer extension](ordered-writers.md) now checks
terminal factor versions against all writers in the full right-looking
LU/Cholesky declarations, under strict physical replay. General affine
dependencies, arbitrary vertex repeats and non-injective §5.3 convolution
projections remain separate tasks.
