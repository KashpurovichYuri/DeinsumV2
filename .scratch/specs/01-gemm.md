# GEMM: exact memory threshold and first SOAP derivation

For the classical product of two dense 2-by-2 matrices, what is the least
fast-memory capacity at which eight input reads and four output writes suffice?
Can a single-statement SOAP analysis explain the same result?

## Model and interface

Use the sequential scalar-word model in [AGENTS.md](../../AGENTS.md). Each
output starts at zero and its two in-place multiply-accumulates are ordered by
increasing reduction index. Independent outputs may interleave arbitrarily.
A clean copy may be discarded for free. Only the final matrix is an output.

Keep three notions separate: an update's iteration point `(i,j,k)`, a logical
word such as `A[i,k]`, and its residence in fast or slow memory. Describe the
program by its domain, accesses and reduction order. A schedule names moves
and updates explicitly enough for an independent replayer to reconstruct
numerical outputs, reads, writes, and peak capacity. Use plain operations and
integer indices so that a future C implementation can replay the same examples.

## Evidence required

1. A hand proof of the minimum capacity and an attaining order.
2. An exhaustive Python check of all 2,520 legal orders and independent replay
   of its witness. Use a length-two dot product as the smaller model test.
3. A GEMM derivation in COSMA/SOAP notation: iteration domain, projections,
   subcomputation work, computational intensity, I/O bound, and schedule.
   Distinguish physical capacity from the partition budget and free initial
   zeros from incoming partial sums. Test projections on unequal extents.
4. A short illustrated paper note comparing the bound with executable schedules
   and the exact result. State the regime and any relaxation behind each claim.

Computing optimal traffic at every capacity, a general SOAP solver, MTTKRP,
RI-TJ, process distributions and a C implementation are later work. Preserve
the iteration coordinates so future Deinsum-style block/offset and process
maps can refer to them.

## Tickets

- [Replay a length-two dot product](../tickets/01-gemm/01-dot-replay.md)
- [Establish the exact GEMM threshold](../tickets/01-gemm/02-exact-threshold.md)
- [Derive the single-statement SOAP bound](../tickets/01-gemm/03-soap-bound.md)
- [Compare the bound with an executable schedule](../tickets/01-gemm/04-comparison.md)
