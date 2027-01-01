# A4 next: certify the Jacobi space-time phase

Status: started, 2027-01-01. Ordered source versions and 1D shifted
input images implemented. Symbolic compulsory/retained memory profile implemented; capacity-dependent space-time coefficient open.

Pin: DaCe revision 7688e07e522aaeeae91d216bd856d3fcfa2b9a97,
tests/polybench/jacobi-1d.py. Two sweeps per T: B from A, A from B,
each over the N-2 interior points; fixed A and B boundary words are
distinct and only A is required at the end. Source arithmetic uses
0.33333, represented as the exact decimal rational for replay (not a
claim of bitwise binary64 agreement).

The new repeated-assignment declaration contains two ordinary Programs,
each with the same physical buffer names, the interior extent M=N-2,
shifted input accesses and an interior output. Its ordered source graph
identifies an input's latest writer across sweeps or the original input
word. Its symbolic work is derived as 2MT, not fitted from samples.
Tests compare an independent nested-loop reference and a last-writer
ledger with this graph. Per-sweep replay validates values only, not a
combined memory trace.

For a nonempty coordinate set P and distinct integer offsets D, the
translated image has cardinality at least |P|+|D|-1: an increasing chain
of sums first advances through sorted P at min(D), then through sorted
D at max(P). Consecutive P and D attain the inequality. The source
declares D={0,1,2}; an interior sweep over m distinct points thus reads
at least m+2 distinct input addresses. Tests enumerate arbitrary
subsets and also cover nonconsecutive offsets, where offset span is
not a valid lower bound.

## All-retained branch

The interval ledger splits each physical buffer at its affine access
endpoints and records the endpoint order as inequalities. In a cell, the
earliest read before any writer is an initial read; any written cell of a
requested output requires a final store; all touched cells give a
sufficient retained capacity. Repeating the same period cannot add an
initial read or a new address and only the last output version is stored.
This avoids materializing T sweeps, and no expected Table 2 coefficient
is used. For the source declarations it derives reads M+4, writes M,
retained capacity 2M+4. Thus Q_comp=2M+4=2N, attained by retaining all
touched words whenever S>=2N, independent of T. Independent small
word/version enumeration and a retained-buffer value check verify the
counts. The retained capacity is sufficient, not claimed minimal.

Next acceptance:

- Derive the phase entry/exit argument on the versioned space-time graph
  with both sweeps and physical boundary reuse. A projection of all
  addresses touched is not automatically a projection of externally
  supplied values. In particular many space-time boundary vertices can
  alias one fixed input word; charging each as a load is unsound.
- State the strict/recomputation rules, finite boundary corrections and
  growth regime. If all live buffers fit, traffic cannot grow with T.
- Verify the cap on tiny arbitrary legal phase subsets and a global
  replay with read/write/anti-dependence checks for two-buffer reuse.
- Derive or explicitly distinguish SOAP's Table 2 target 2NT/S. Do not
  infer its coefficient from the work count 2MT or from a single sweep.
- Keep the same mathematical projection/solver seam for A5's triangular
  SYRK, LU and Cholesky. Defer Jacobi-2D, Heat-3D and the rest of the
  source census until a new proof class requires them.
