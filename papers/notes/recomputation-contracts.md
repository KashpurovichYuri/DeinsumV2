# Recomputation contracts, shared factors and the 2020 LU paper

## The contract distinction

The supplied SOAP paper (SPAA 2021), §2 red-blue game, permits
placing a red pebble on a vertex whose predecessors are resident;
the game permits revisiting an intermediate vertex, even when it
is an intermediate **version of a final array address**. Section 6.1
explicitly includes recomputed vertices in the SDG phase analysis.

Native `resolve_rule` is narrower: True permits a produced
intermediate tensor to restart a chain (including restoring saved
prefixes), but protects final-output tensor chains. A permission
for a final output is rejected. Native physical storage holds a
single version per address per memory; a vertex-level pebbling
can hold several different versions concurrently. The choice of
fixed arithmetic dependency graph versus reassociation is another
separate issue. In this repo a permission is not a claim that
recomputation is useful or that it occurred. Lower bounds for a
larger legal-trace set cannot be larger solely because that set
was enlarged; an existing legal upper-bound witness remains valid
whenever its graph, costs and schedule are included in that set.

| Declaration | Where can recomputation matter? |
|---|---|
| Triangular SYRK, reduced | A and original C are inputs; C is a protected output. No intermediate tensor exists. Native permission does not change legal traces. Even with arbitrary repeated vertices of the **same fixed ordered CDAG**, selected final-output lineages give the same leading bound (below). |
| Reduced LU and Cholesky | The single in-place array A is protected, so native permission cannot change legal traces. In a version-level pebbling the partly updated entries and completed factors can be recomputed if their predecessors are available. Mark the **first** terminal execution per address and count first executions of required updates: the new terminal-role proof preserves the strict role cap without prohibiting repeats. General nonterminal roles still use the weaker union rule. |
| 2MM / 3MM fork | Native permits fresh reducing intermediates to restart. The [selected-lineage mixed proof](joint-mixed-supply.md) accounts for it without subtracting unlimited roots. |
| Full source factorizations | Divisions, diagonal reductions and sqrt introduce further value vertices/roles, currently absent from the reduced declaration. No general version-level recomputation or source-equivalence claim. |

## SYRK: the gap is not caused merely by a no-recomputation premise

For the **reduced in-place SYRK fixed CDAG**, choose the actual
ancestry of one final stored vertex of each lower-triangular output
address. Its accumulator predecessors form the specified k chain;
select exactly one occurrence of each required update. No need to
count other executions or to charge any first creation of a fresh
output: the chain starts at that address's input C. In a phase
partitioned by X-S loads, for every selected C address with an update
in the phase, the earliest selected predecessor outside the phase
(or its initial input) must have been present at entry or loaded.
This associates each distinct C projection address with an entry
or load; immutable A also enters only by entry/load. The disjoint
physical A-union and C-address sets are therefore at most X even
when several versions of an address occupy memory (each version
still consumes a word). The reflected strict-half projection
inequality from [version-projections.md](version-projections.md)
applies to the selected update set. The selected strict work is
MN(N-1)/2, and no artificial mark is needed. This establishes the
same leading lower bound MN²/sqrt(2S) for that fixed CDAG and the
native affine-line schedule is still an upper bound, assuming the
same word-count and memory convention (an extra O(1) scratch word
for a non-overwriting vertex move does not change the growing-q
limit). The matching asymptotic family is in [shared-factor-gap.md](shared-factor-gap.md).

This extension is now backed by implemented fixed-CDAG vertex replay and symbolic address-union proof. It does not settle full source/DaCe, alternative
CDAGs for algebraically reassociated reductions, or Cholesky.
For the latter the factor and destination roles can overlap at
distinct versions, and a local phase counterexample is not a
whole-factorization schedule. Keep its coefficient gap open.

## Separate LU reference, not merely the 2021 table

Kwasniewski et al., *On the Parallel I/O Optimality of Linear
Algebra Kernels: Near-Optimal LU Factorization*,
[arXiv:2010.05975v1](https://arxiv.org/abs/2010.05975v1) (the
supplied 2020 version), Figure 1 and §6. It treats a **two-statement**
unpivoted LU: for each k, divide the lower panel entries
S1: A[i,k]/=A[k,k], then trailing-square updates
S2: A[i,j]-=A[i,k] A[k,j].
The DAAP version split is explicit in the text following Figure 1;
the two accesses to a physical address can name different CDAG
vertices. §4.2 / Corollary 1 treats reuse of generated data;
§6 uses Lemma 6 to obtain rho_S1 <= 1, substitutes that into the
S1-to-S2 reuse expression (7), and obtains rho_S2 <= sqrt(M)/2.
The paper argues recomputing the normalized panel entry gives
no better access intensity in this case. This is a **reference
argument to reproduce**, not a license to assume recomputation is
never beneficial for all factorization versions.

For a sequential memory of M words the paper's principal S2 term
is 2N³/(3 sqrt(M)), with an O(N²) S1 term; §5's parallel argument
gives a leading per-processor bound 2N³/(3P sqrt(M)). The paper
models one private fast memory per processor and remote accesses
with uniform cost, not the native model's aggregate slow-memory
traffic; do not identify these metrics or replace S by P*M.
Its §7 COnfLUX schedules/pivoting are a later parallel control.

Exact domain ledger for the displayed full trailing square:
per k there are (N-k-1) divisions in zero-based indices and
(N-k-1)^2 updates, so the exact counts are

    W1 = N(N-1)/2,
    W2 = N(N-1)(2N-1)/6.

The v1 §6 printed S2 polynomial N³/3 - N² + 2N/3 equals
the number of *off-diagonal* trailing-square updates (subtract
W1 from the full square); the displayed square nest includes
its diagonal. The difference is lower order; do not use that
printed polynomial as the exact count of our full-square
declaration. Retain it for reference, and determine whether
the intended proof selected only off-diagonal updates. The
printed S1 summation indices in §6 likewise should be distinguished
from its stated triangular count. The native reduced LU currently
derives the full-square W2 exactly, with role disjointness
and protected chains; it has no S1 division or pivoting. Do not
claim full LU reproduction from the matched cubic term.

**Update (2027-01-02):** [ordered writers and full LU/Cholesky](ordered-writers.md)
now provide the complete interleaved S1/S2 right-looking LU declaration,
exact stage volumes, strict physical replay and a symbolic cross-writer
terminal-factor proof reproducing the sequential leading S2 coefficient.
The full right-looking Cholesky declaration retains the weaker constant.
The previous reduced declarations above remain controls. **First-terminal update:** the [vertex-level proof](vertex-projections.md#first-terminal-marks-stronger-cap-under-repeated-vertices)
now recovers the same sequential LU coefficient under arbitrary
fixed-CDAG vertex repeats. Instead of importing Lemma 6 as a rule for
the complete CDAG, count first occurrences and one first terminal
mark per address; the previous-value chain supplies the normalized
panel address even if that vertex is recomputed. Lemma 6 applies
to subgraphs with the stated out-degree-one input premise; an S1
operand in the whole factorization is produced by prior trailing
updates and is not automatically a graph input. The direct proof
avoids that substitution. No extra S1 term is added; the compulsory
stores already include the panel. A general statement-composition
and per-processor proof remains open.


**Further update (2027-01-02):** the [fixed-CDAG vertex replay and
address-union proof](vertex-projections.md) now permit repeated vertex
executions, retain actual parent occurrences, and give a weaker
recomputation-safe LU/Cholesky bound. The 2020 stronger S1/reuse argument
remains a separate mathematical target.
