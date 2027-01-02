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

## Address-union consequences (fallback)

For the full two-stage LU trailing update, W = N(N-1)(2N-1)/6,
all three roles use A, with strictly disjoint factor images. The
vertex cap is X^(3/2)/2, not (X/3)^(3/2). For N >> sqrt(S),
the corresponding leading lower bound is
4 N^3/(9 sqrt(3S)), versus the strict role-separated 2 N^3/(3 sqrt(S)).
The separate first-terminal proof below recovers the missing factor.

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

## First-terminal marks: stronger cap under repeated vertices

For initially backed coordinate roles with all writers consuming
their prior same-address version, reuse the whole-writer symbolic
finality checks in [ordered writers](ordered-writers.md).
Count each mandatory logical update at its first execution.
Mark each load/store and **the first execution of the terminal
logical writer at each destination address**, at most B marks for
B physical destination words.

For address w that is both a counted destination and a factor in a
phase, let t be the first counted update at w in that phase.
By symbolic finality, the factor read uses the terminal logical
version of w; by prior-consuming writers this terminal version
depends on the logical update executed at t. Consequently, its
first execution is no earlier than t and no later than the actual
terminal-factor use in that phase. The first terminal execution
is in the phase and pays for the extra charged role. Recomputed
terminal copies cannot invalidate that ordering. All touched
physical addresses have a paid prior ancestry as in the union
proof; disjoint factor images or one merged factor union complete
the charge. Thus the same role-separated cap applies under arbitrary
fixed-vertex repeats, using first-terminal marks rather than a
compute-once assumption. Every declared point must execute (our
fixed-CDAG contract); this does not extend to reassociated graphs or
unpaid assigning writers. If finality fails, keep the union fallback.

The separate `analyze_vertex_terminal_roles` certificate retains
the verified geometry, with scope not restricting repeat permissions
and with `PhaseBound.terminal_marks` naming the marked storage.
It gives LU 2N³/(3 sqrt(S)) and Cholesky N³/(3 sqrt(2S))
in the same long-size regime as the strict geometry. At N=100,
S=16 the union-only finite counts 63540 and 22072 become 154174
and 47720 respectively. These agree with the strict finite counts,
not necessarily with optimal transfer costs. The Cholesky factor
alias gap persists even with this stronger repeated-version proof.
The separate [complete panel-pair schedule](cholesky-panel-pairs.md)
now attains that weaker native leading term in a growing family,
including under the lifted vertex contract.

This is a direct whole-CDAG sequential argument, not a claim to
have proved the general producer-consumer Lemma 6/Equation 7 from
the 2020 paper for arbitrary subgraphs. The LU normalized panel
entry is terminal at its own address; its prior-consuming chain
provides the address charge, and a first-terminal mark accounts for
role overlap. No S1 traffic is added to the S2 estimate: division
stores are already compulsory. The parallel per-rank bound and
general generated-data reuse remain separate.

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
valid for repeated vertices, including the first-terminal-role rule.
`contract="physical"` retains the strict role proof. Unknown domains and non-initial-backed
factor intermediates are explicit refusals; no multiwriter group supply
proof yet. The next mathematical obligations are general multi-statement generated-data
reuse, per-rank accounting and Cholesky attaining schedules. The
first-terminal proof test recreates direct predecessors from older
saved versions, independently audits first-terminal phase marks, and
checks role-cardinality sums as well as cap floors and total traffic.
