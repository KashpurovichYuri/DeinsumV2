# A6/A8: one joint phase cap for short matrix-product paths

**Follow-up:** [recursive supply](recursive-supply.md) generalizes the shared cap to incidence forests and removes the native compute-once premise with extra local classes. The original short-path argument is retained below.

Unlike adding per-statement lower bounds, or giving every member the
full phase budget, the following uses the union of all charged tensor
addresses. It is a specialized joint proof in the native ordered
compute-once contract, not a proof of SOAP Lemma 5 under arbitrary
recomputation. It does not use the merged nest as the work domain.

Each product has three distinct coordinate-pair projections, with
Loomis–Whitney cap sqrt(abc) on its update set. Use the union of all
addresses of each tensor across the whole phase as its cardinality.
Input words enter by a load or are resident at entry. A newly created
accumulator charges its first creation; a final output's creation is
paid by its obligatory store over the whole trace. An intermediate
creation is an artificial mark; under compute-once there is at most
one per written intermediate address. This is the native counting
contract in bounds.py; each phase contains at most X distinct charged
addresses, starting with at most S resident words.

**Two triples.** If x is the shared intermediate, and a,b,d,c are the
four distinct other faces, then

$$
|H|\le\sqrt{x}(\sqrt{ab}+\sqrt{dc})
\le\tfrac12\sqrt{x}(a+b+d+c)\le(X/3)^{3/2}.
$$

The final inequality is AM–GM on the three nonnegative numbers
x, (X-x)/2, (X-x)/2. No assumption about the split of X or about
which intermediate elements are loaded versus created is needed.

**Three triples.** The two leaf triples have faces (a,b,x), (d,e,y).
The middle triple has faces (x,y,c). The argument is symmetric;
take x >= y. Then

$$
|H|\le\sqrt{abx}+\sqrt{dey}+\sqrt{xyc}
\le\tfrac12\sqrt{x}(a+b+d+e+y+c)
\le(X/3)^{3/2}.
$$

The first bound uses the sum of actual member update counts; the
second uses pairwise AM–GM. This applies to the source fork and to
the left chain, since their undirected projection-triple paths are
the same even though their dependence directions and domains differ.
It applies also to phases that contain only some members.

Thus X0=3S, rho=sqrt(S)/2, and with W the *sum* of declared member
volumes, the unsaturated leading lower-bound term is 2W/sqrt(S).
At equal dimensions this gives 4N^3/sqrt(S) and 6N^3/sqrt(S).
Finite counts retain the last-phase correction, intermediate creation
marks (at most N^2 or 2N^2 at equal sizes), and the compulsory floor.
The asymptotic comparison assumes 1 << S << N^2; omitted scalar
scaling of source 2MM remains outside the reduced declaration.

`analyze_joint_products` checks all structural premises from access
triples, not from kernel names. The proof differs from the pinned
DaCe subgraph fusion (see [restatement](soap-restatement-s6.md) §3):
it counts each prescribed update, not a fused consumer or merged
Cartesian loop. It derives no attaining tile, and its finite
certificate may not be selected under a rule permitting intermediate
recomputation. Existing analyze_io group selection is unchanged. For a shallow 2MM or
3MM fork, [the mixed-supply extension](joint-mixed-supply.md) removes
the compute-once premise using selected lineages and depth-dependent caps;
it does not by itself extend that proof to the left-associated chain; the recursive follow-up does.

Tests enumerate arbitrary small phase subsets, check the projected
word unions in independently replayed legal traces, check finite
counts, refusals and exact equal-dimension coefficients. Next:
verify more interleavings and extend accounting to recomputation,
larger incidence graphs and mixed-rank contractions using explicit
joint caps, before integrating a graph-wide selection rule.
