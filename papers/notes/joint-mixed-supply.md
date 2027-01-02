# A6/A8: joint caps with repeated intermediate lineages

**Status:** a certified extension of the short-path joint cap to every
native recomputation rule for shallow coordinate matrix products
(2MM and PolyBench's 3MM fork). Not general SOAP Theorem 1, not a
lower bound for arbitrary programs, not an attaining schedule.
**Follow-up:** [recursive supply](recursive-supply.md) extends these caps to incidence forests, including deeper chains. This note retains the original shallow proof and API.

The native rule still protects final outputs and fixes each reduction
order. See [strict predecessor](joint-products.md) and
[recomputation contracts and LU](recomputation-contracts.md).

## Choose work, not executions

For a valid native trace, follow the actual value ancestry of one
completed copy of each intermediate address back to its first
update. A load restores the lineage of the saved checkpoint, not
necessarily the most recent execution. At step k>0 the update's
ancestor is the actual preceding accumulator version. Thus there's
a selected chain of exactly J prescribed steps for each producer
address of depth J. Other executions need not be counted. Choose
one such chain per address: replay requires every prescribed chain
to finish at least once. Every consumer update is protected and
executed once. The counted volume W is the sum of the member
iteration volumes, exactly as in the compute-once proof.

Mark every load, the first creation of each final output (paid by
a mandatory final store), and the first creation of each **selected**
producer lineage (an artificial mark). Each intermediate address
has exactly one selected root, even if it is created repeatedly.
The global artificial correction A is therefore the sum of
intermediate address counts, not the number of executed first steps.
Cut immediately before the next mark after X-S marks. Each phase
has entry occupancy at most S. Selected producer output addresses
used in a phase have an ancestor resident at entry, a load or
their selected root in the phase. Immutable input addresses must
similarly be resident or loaded; final accumulator first creations
have their own marks.

Classify a consumer factor by the root of the **actual** completed
lineage it consumes. It is local if the root occurs within the
consumer's phase, arriving otherwise. An arriving factor has an
ancestor resident at entry or loaded during the phase, even if it
was finished in the phase. Thus selected producers and consumers
with no local factors charge their actual projection unions against
one budget X. Apply the shared-triple path proof to these counted
points, giving the base cap (X/3)^(3/2). Do not charge unselected
producer executions in that class.

## Local supply inequalities

For phase-local intermediate T[i,k] with reduction depth J, the
entire causal chain from its free zero to its final value is within
the phase. For each such address, all J entries of immutable input
row A[i,:] and all J entries of immutable input column B[:,k] must
have been resident or loaded. Let a,b be their respective whole
phase address counts. The set L of fully local T addresses therefore
satisfies |L| <= (a/J)(b/J). This does not assume contiguous indices
or a rectangular phase. It uses the whole prescribed reduction,
not an arbitrary fragment or the amount of repetition.

For the two-product graph, with consumer's direct input and output
face sizes d,c, Loomis–Whitney bounds its local-supply updates by

    |H_local| <= sqrt(|L| d c)
              <= sqrt(a b d c)/J <= X²/(16J).

Here a,b,d,c are distinct storage names charged by the same budget,
and the last inequality is AM–GM. Sum the base and extra class caps
(each independently valid for the **same** X, not independent I/O
counts). This yields the sound, possibly slack envelope

    chi_2(X) = (X/3)^(3/2) + X²/(16J).

For the fork, the two reducing producers have depths J and L.
With a,b and d,e the respective immutable factor faces, c the
consumer output, the single-local classes are bounded by X²/(16J)
and X²/(16L). In the class with both local, Loomis–Whitney gives

    |H_both| <= sqrt(a b d e c)/(J L)
             <= (X/5)^(5/2)/(J L).

Consequently

    chi_3(X) = (X/3)^(3/2) + X²/(16J) + X²/(16L)
             + (X/5)^(5/2)/(J L).

All classes are exhaustive and disjoint for counted updates.
The structural check requires a single final consumer, one or two
rectangular matrix producers reading only immutable inputs, and
the existing joint projection-triple path premises. A left-associated
3MM chain violates that immutable-input premise: its second
producer may itself read an uncharged locally produced factor.
It is refused instead of applying the fork proof to it.

## Finite certificate and asymptotic comparison

Given S and X>S, sum the exact integer floors of the class caps.
The usual finite count is

    Q >= max(Q_comp, (X-S) max(0, ceil(W/floor_chi(X))-1) - A).

The exact finite integer optimizer searches the summed envelope.
The selected-lineage correction is explicit in PhaseBound.lineage_marks;
Scope.made_once is empty. No artificial marks of other executions
are subtracted. This is valid for each native permission rule.

At the trial budget X=3S, each single-local extra term is
O(S²/J), versus O(S^(3/2)) for the base, and the double-local
term is O(S^(5/2)/(J L)). If J,L dominate sqrt(S), and
W/S^(3/2) grows, the extras, selected-root correction
A=O(W/min(J,L)), and last-phase correction are lower order.
This establishes a leading lower-bound term 2W/sqrt(S), not an
attaining schedule or the finite sum's exact continuous minimizer.
At equal dimensions and 1 << S << N² this is the Table 2 term
4N³/sqrt(S) or 6N³/sqrt(S) even with native intermediate
recomputation. If reduction depths are small, the finite
correction matters and the strict coefficient is not interchangeable
with the mixed-supply bound.

Run `python papers/notes/table2_symbolic.py` to compare both
strict and mixed-supply bulk coefficients algebraically.
`python -m unittest tests.test_joint_products` independently
checks actual causal lineages, roots, phase unions, class floors,
finite bounds and numerical output against the ordinary trace. The
recomputing test deliberately saves a partial sum, executes another
root, discards it, and reloads the old checkpoint. Choosing "last
created" instead of the actual ancestor would be incorrect.

The argument can be formulated at the vertex level for the same
fixed coordinate DAG (including selected final-output lineages);
different simultaneously resident versions only consume more
slots. This is a mathematical route toward a wider pebbling contract,
not authorization to label the current replay API as such. Arbitrary
factor/version dependencies, multi-writer chains, general SDG
enumeration and automatic proof selection remain open.
