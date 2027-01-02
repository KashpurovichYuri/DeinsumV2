# Fixed-CDAG recomputation: address unions and selected final lineages

**2027-01-02.** See SOAP 2021 §3–4 (red/blue pebbling and X-partitions)
and Kwasniewski et al. 2020 §6 (separate LU panel/reuse argument).
This note derives a sufficient projection bound for our explicit
version-vertex replay, not the latter paper's tighter reuse argument.

## Execution contracts

`OrderedProgram` defines the exact predecessor of every operand slot
in a reference loop ordering. `replay_vertices` allows the same point
to execute repeatedly, but not to change its prescribed predecessors.
Different versions of the same physical address occupy different red
slots. A computed vertex needs a free output slot in addition to its
resident predecessors. Blue versions persist independently; a load
remembers the particular occurrence previously stored. All declared
vertices must execute at least once, and changed requested final
versions must be stored. Arithmetic reassociation, eliding vertices and
algebraic replacement are outside this contract. The strict physical
replay instead overwrites an address, tracks WAR/WAW and forbids repeats.
A legal strict trace lifts to vertices with the same traffic and at
most one extra slot; this is not an equivalence at fixed S.

A trace occurrence's parents are its actual resident producers, not
the last execution of their logical points. Two final stores may use
different occurrences of one logical panel division. Consequently it
is incorrect to treat the union of all final ancestries as compute-once.

## Phase cap

Select a statement with unshifted coordinate roles (factors and its
accumulator). Require that every factor array is initially backed and
all of its writers consume their previous same-address value. Apply
the same requirement to an initially backed destination.

Partition the trace by X-S load/store marks per full phase. Count one
occurrence, for example the first, of every declared point of the
statement. For each addressed word of a counted occurrence, follow its
actual previous same-address version backwards. At each computed
version this is a predecessor by the above premise. The backwards
chain must hit a red version at the phase start or a load in the phase.
Thus every distinct physical word in the union of roles for one array
can be charged to at least one distinct red slot or load. Across arrays
the unions sum to at most X even if many versions of a word are resident.
This reasoning also applies directly to a strict physical trace.

Alternatively, the destination can be a fresh sole-writer final array.
Choose for each changed final address the actual accumulator chain of
one final stored occurrence, backwards via its same-address predecessors.
The selected chain includes each prescribed update to that address
exactly once. The root has free zero, so mark that one selected root
as artificial. All other roots from discarded or redundant executions
are irrelevant. The same charging argument now holds for selected
points and the enlarged phase budget; subtract at most the output
storage size artificial marks in the finite count. No compute-once
restriction is imposed on any logical vertex in this proof.

For coordinate incidence E and certified fractional cover w, the
discrete cover inequality bounds counted points by the product of role
image sizes raised to w. Let U_t be the union for tensor t and
g_t = sum of the weights of its roles. With sum U_t <= X, weighted
AM–GM gives F(X) = product (g_t / alpha)^g_t * X^alpha, where
alpha = sum g_t. For two disjoint factors of equal weight 1/2 in the
same array, sqrt(|A| |B|) <= U_t/2, giving the extra factor 1/2.
This does not separate those factors from the accumulator. For
reflected strict matrix products, union of the counted points and their
reflection doubles work, the factor-role union is unchanged and the
output image at most doubles; the three half-cover gives the extra
1/sqrt(2) cap factor on the strict subset.

Exact integer phase theorem, including the initial capacity and the
last incomplete phase:

    Q >= max(compulsory_floor, (X-S)*(ceil(W/floor(F(X)))-1) - artificial).

The user-facing continuous leading term is only an unsaturated
asymptote, before finite corrections. The independent exact budget
optimizer certifies the finite candidate. A single cap is not a
universal optimal cap. `compulsory_floor()` counts the maximum exact
individual projected image per initial-backed array and per requested
final array, not the sum of overlapping images. If projection counting
is refused, omit that image. The opt-in finite version ledger gives the
exact floor on valid finite declarations.

## Consequences

For the full two-stage LU trailing update, W = N(N-1)(2N-1)/6,
all three roles use A, with strictly disjoint factor images. The
vertex cap is X^(3/2)/2, not (X/3)^(3/2). For N >> sqrt(S),
the corresponding leading lower bound is
4 N^3/(9 sqrt(3S)), versus the strict role-separated 2 N^3/(3 sqrt(S)).
The missing factor needs a new reuse proof, not a different optimizer.

For full right-looking Cholesky, W = (N^3-N)/6; the strict reflected
subset has leading N^3/6. The vertex cap on that subset is
X^(3/2)/sqrt(2), yielding sqrt(2) N^3/(9 sqrt(3S)).
The strict physical role proof yields N^3/(3 sqrt(2S)), still weaker
than the printed SOAP term N^3/(3 sqrt(S)). Neither the weaker cap
nor a small repeated-vertex trace disproves a stronger asymptotic
bound. The earlier SYRK affine-line witness has its own reduced
declaration and growth conditions; do not transfer it to Cholesky.
For fresh GEMM, three distinct role unions give 2 I J K/sqrt(S)
with a final-lineage root correction O(IJ) in the finite bound.

## Verification and limits

Run `PYTHONPATH=src python -m unittest tests.test_vertex_replay
tests.test_vertex_projections tests.test_ordered_projections tests.test_proofs`.
Tests repeat each update of lifted legal traces while its predecessors
remain resident, select actual final-chain occurrences, independently
audit the phase physical-address unions and cap floors, compare all
finite counts to observed transfers, and derive N=10000 caps without
graph enumeration. They are finite tests of implementation, not a
substitute for the argument above.

`analyze_certified(program, S, contract="vertex")` selects only proofs
valid for repeated vertices. `contract="physical"` additionally tries
strict ordered role separation. Unknown domains and non-initial-backed
factor intermediates are explicit refusals; no multiwriter group supply
proof yet. The next mathematical obligation is the 2020 LU S1
generated-data/reuse lemma under selected actual occurrences and
per-processor accounting; then general mixed supply and the
Cholesky/SYRK discrepancy can be revisited without mixing contracts.
