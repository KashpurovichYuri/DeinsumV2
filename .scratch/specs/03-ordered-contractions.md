# From an ordered contraction scheme to a sequential I/O witness

**Tickets:** [Hand derivation](../tickets/03-ordered-contractions/01-derivation.md) · [GEMM declaration](../tickets/03-ordered-contractions/02-gemm.md) ·
[Intermediate and fusion](../tickets/03-ordered-contractions/03-fusion.md) · [Exact threshold](../tickets/03-ordered-contractions/04-threshold.md)

## Problem statement

A researcher can transpose a GEMM operand, but cannot use the same program
description to ask when an intermediate becomes available, whether it must be
stored, or how much fast memory fusion needs. Re-entering dependencies in a
graph builder or simulator makes it too easy to study a different computation.

## Solution

**Project goal:** for supported dense, fixed, ordered contraction schemes, add
a declaration and independent reference examples. Derive iteration domains,
addresses, projections, value dependencies and the compulsory traffic from the
declaration. Check proposed schedules through one public replay interface.
An applicable analytical bound may require a separate proof.

The first multi-statement example computes
$h_{ij}=\sum_k T_{ijk}v_k$, then $y_i=\sum_j h_{ij}w_j$, with $h$ internal.
“Then” is a value dependency, not a whole-tensor barrier.

## User stories

1. As a kernel author, I can name axes and extents, declare ordered accesses and reductions, and designate final outputs.
2. As a researcher, I can inspect the different domains of producer and consumer without constructing their scalar graph.
3. As a researcher, I can ask which addresses a set of iteration points touches, preserving tensor identity and coordinate order.
4. As a schedule author, I can identify the last producer of a required value without supplying a separate edge list.
5. As a GEMM user, I can replay existing standard and supplied-transposed examples without changing callers.
6. As a schedule author, I can materialize an intermediate or keep it in fast memory until its last consumer.
7. As a reviewer, I can reject a schedule that uses a partial value, loses a live value, exceeds capacity, skips work, or omits a final store.
8. As a reader, I can reproduce a tiny optimum from a lower bound, an exhaustive search and an independently replayable witness.

## Implementation decisions

- Positive dense rectangular domains. One fresh, zero-initialized result tensor per binary multiply–accumulate statement. Its free axes index its elements; the declared reduction axes advance lexicographically for each element. Reads of earlier results require their completed values. Preserve in-place accumulator storage and forbid reassociation and recomputation.
- The declaration determines shapes and statement-local domains; final outputs are explicit, read-only tensors are inputs, other produced tensors are intermediates. The machine capacity and trace are separate inputs to replay.
- Derive access-annotated array dependencies and scalar producer–consumer dependencies from the same maps. A query on a tiny scalar domain may enumerate points; a tensor shape, a full-domain projection size or an array edge must not require this.
- Count scalar transfers between slow and initially empty fast memory. All operands and the distinct accumulator coexist during each update. A completed, unsaved internal value can be released after its last use.

## Testing decisions

Test the researcher-facing declaration and replay, using explicit addresses on unequal extents and numerical references that do not use the declared projections. Retain the GEMM baseline and its addressed witnesses. For the new example, check the hand derivation: at extents two the materializing witness costs 16 reads and six writes at peak four, and the vector-resident fused witness costs 12 reads and two writes at peak seven. Search for the *least* capacity attaining 14, with a completeness argument; replay the retained winning order separately from the search.

## Out of scope

An optimizer for contraction paths, arbitrary index expressions, an automatic tight bound for every declaration, exact traffic below the threshold, parallel distribution, MTTKRP and chemistry kernels.

## Further notes

Follow SOAP Fig. 2 and §§3–6 for statements, projections, versions and grouping; follow Deinsum §IV-E and Fig. 4 for the presentation, with sequential scalar I/O and fixed reductions. See the [glossary](../../GLOSSARY.md).

**Result:** [Research note 2](../../papers/notes/fusion.pdf) derives the floor, illustrates the groupings and proves the tiny six-word threshold. Run `python -m deinsum fusion` for both hand schedules and the retained optimal witness; `python3 -m unittest` also checks the independent count. To rebuild the note, run `python3 -m papers.notes.fusion_figure` and compile `papers/notes/fusion.tex` with `pdflatex` from the repository root.
