# A6/A8: recursive supply on product forests

**Status:** certified under all native recomputation permissions for
fresh, rectangular, ordered coordinate matrix products. Extends the
[short path proof](joint-products.md) and [shallow supply proof](joint-mixed-supply.md).
This is a native shared-phase route to the multi-statement question in
SOAP §6 (including the Table 2 2MM/3MM coefficients), not a proof of
its general Theorem 1, an unrestricted red-blue pebble replay, or
a schedule or tightness proof.

## The common phase budget

Construct the bipartite incidence graph with a node for each statement
and each storage tensor, and an edge for every distinct projection.
Each product has three edges. Recognize an undirected forest by
checking that adding a statement connects three previously distinct
tensor components. This condition is on storage incidence, not just
the directed dependence graph: reading both A and B in two different
products makes an incidence cycle even if the SDG is acyclic.

For a phase, let a_v count charged addresses of tensor v; their sum is
at most X. Write m=max_v a_v. Root the component containing a tensor
of size m at that tensor, and every other component at any tensor.
Each product then has one parent face p and two child faces b,c.
Child faces occur at most once across all products and never include
the global root of size m. Loomis–Whitney and AM–GM give

    sum_updates <= sum_products sqrt(p*b*c)
                <= sqrt(m)/2 * sum_products (b+c)
                <= sqrt(m)*(X-m)/2 <= (X/3)^(3/2).

This applies also to uncharged/empty faces (cardinality zero) and
disconnected components. No assumption about the direction of SDG
edges or the division of the budget across statements is needed.
The same single cap covers an arbitrary number of products, fan-out
and shared immutable inputs, provided the incidence graph is a forest.

Under recomputation select one actual completed causal lineage per
intermediate address, exactly as in the shallow proof. A stored
prefix's ancestry must follow the saved execution, not the most
recent root. Count only these selected intermediate updates and all
protected output updates. Their total is the declared W. Mark
loads, selected intermediate roots and first creations of final
outputs. The last marks are paid by mandatory final stores. The
intermediate root correction A is the sum of intermediate sizes.

Every counted destination has a charged address, because it enters
with its actual ancestor, is loaded, or has its marked root in the
phase. Every immutable input and protected output read is charged
for the same reason. An intermediate operand whose **actual** root
is before the phase is arriving and charged. Otherwise its complete
root-to-use chain lies in the phase and is local. The common forest
cap covers the counted updates of all statements with no local
operands — including reducing intermediate producers.

## Recursive supply and exact coefficients

For each intermediate T define L_T as the set of distinct addresses
whose actual fully completed lineage starts within the phase. Let
a_T be the charged addresses of T and E_T an upper bound on
sqrt(|L_T|). For immutable inputs and protected final outputs E=0,
since all their uses have charges. For a producer T=AB with full
reduction depth J_T, every fully local T address needs a complete
row of A and column of B. The possible A and B addresses lie in
their charged sets union their available local sets, so

    |L_T| <= (a_A + |L_A|)*(a_B + |L_B|)/J_T^2
    E_T = (sqrt(a_A)+E_A)*(sqrt(a_B)+E_B)/J_T.

The second expression bounds the square root of the first, using
sqrt(a+b) <= sqrt(a)+sqrt(b). It may be slack for mixed rows; it does
not count only pure arriving or pure local rows, and does not assume
local copies have disjoint physical address sets. It uses a complete
ordered reduction regardless of the term being selected, restarted,
loaded from a checkpoint or used in another producer.

For each counted statement and each nonempty subset of its
intermediate operands, apply Loomis–Whitney: the cap is the product
of sqrt(a) for charged roles (including its destination), and E for
local factors. Expand E recursively. A term starts at that statement
and replaces a local factor by its producer's two factors, with
multiplier 1/J_T. At each expansion the traversed product and
storage nodes lie on unique paths from the starting statement.
A repeated node on two branches would create an incidence cycle,
which the structural test rejects. Thus each monomial's charged
leaf faces are distinct. For d leaf faces their sum is at most X;
AM–GM bounds their product of square roots by (X/d)^(d/2).

Collect coefficients by d, specialized to the declared integer
depths, and retain the recurrence (array, factors, symbolic depth,
collected expansion) in LocalAvailability. No kernel name
determines a coefficient. Local classes are disjoint and exhaustive
together with the common no-local class. Every term has d>=4.
For a fixed forest the polynomial degree is at most the number of
statements plus two: replacing a leaf by two adds one face.
Collection by degree avoids enumerating every expansion tree for
finite specialization.

For instance the left-associated three-product chain has intermediate
depths J and K. Its additional classes are

    Y uses local X: X_budget^2 / (16 J)
    C uses local Y: X_budget^2 / (16 K) + (X_budget/5)^(5/2)/(J K).

Here X_budget is the phase budget, not the intermediate named X.
For 2MM and the PolyBench fork the recursive classes reduce exactly
to the previous shallow caps, including the two-local factor term.
For chains with further levels, the new terms are derived by the
same recurrence, not by inserting a known Table 2 result.

## Finite evaluation and regime

A polynomial bound on **one** integer work class must be floored
as a whole. Flooring each summand separately is unsound. The
FaceSumWorkCap groups terms with rational multipliers of
(X/d)^(d/2). At an integer X each such value is a square root of
a rational; sum the rational values exactly and refine integer-root
intervals for the remaining positive irrational square roots.
Distinct square-free radicals are linearly independent over Q,
so the positive irrational sum cannot be rational; refinement
terminates. The finite optimizer uses the sum of class floors,
and the continuous envelope uses the underlying monomials and
the number of classes (not the number of monomials). No floating
optimization or external nonlinear solver is required here.

At X=3S the nonempty local terms have at least one factor
sqrt(S)/J_T relative to S^(3/2). For a **fixed incidence forest**
with all intermediate reduction depths J_T/sqrt(S) tending to
infinity and W/S^(3/2) tending to infinity, they are lower order.
Also A/W <= 1/min J_T, so the artificial correction and the
last-phase correction are lower order. The leading lower-bound
term is 2W/sqrt(S). Equal-N products in the regime 1 << S << N^2
give 2r N^3/sqrt(S) for r products. This is a lower bound, not
a claim that every forest can attain that coefficient.

At finite sizes the class sum can be much larger than the actual
maximum work; use the finite API and compare it with other
applicable proofs. At N=S=8 the left-associated 3MM finite
bound is 722 words under all native rules (strict-only: 994),
not the unsaturated continuous expression. A graph with incidence
cycles needs a different shared cap or a certified subgraph rule,
not this forest proof. The current API analyzes the whole declared
forest; subgraph extraction, mixed-rank products, offsets, in-place
multiwriter versions and general vertex-level recomputation remain
separate tasks.

## Reproduce

    from deinsum import analyze_recursive_supply, three_mm
    p = three_mm(8, 8, 8, 8, 8)
    proof = analyze_recursive_supply(p, dimensions=dict.fromkeys(p.extents, "N"))
    assert str(proof.bulk_term) == "(6*N^3)*S^(-1/2)"
    assert proof.finite_bound(8).value == 722

Tests compare arbitrary subsets of a shared-input star, shallow
specializations, unequal-depth terms, nested checkpoint and restart
traces, deep forks, chains and fan-out. A separate phase audit
reconstructs actual lineage occurrences, charged address unions,
available complete rows/columns, and each local class count from
the trace; numerical replay checks the same outputs as ordinary
compute-once execution.
