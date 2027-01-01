# A4 next: certify the Jacobi space-time phase

Status: implemented for the checked 1D stencil class. See the [entry proof and finite/effective scope](../../../papers/notes/jacobi-space-time.md). The Table 2 leading coefficient is derived with a boundary correction; optimal tiling and recomputation replay remain open.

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

## Boundary-corrected entry proof and replay scope

The extension recognizes rectangular 1D periodic assignments with a fixed
set D of predecessor displacements including the centre, each using the
immediately preceding output buffer, and the last output requested.
Let r=max|D| and d=|D|-1>0. For a counting phase with at most X externally
supplied versions, centre chains imply at most X distinct spatial columns.
Discard components of those columns (join gaps at most r) which approach
a physical boundary within r columns. Each discarded component lies
within rX of that boundary; the remaining phase's incoming versions are
a subset of the original incoming versions and none are fixed boundary
words. The translated-image inequality on successive time rows yields
a cap sum_{k>=1} max(0,X-dk) <= X^2/(2d) for all its remaining updates.
Count only the globally fixed bulk of width max(0,M-2rX) in each sweep.

Provide the exact finite phase count at a declared budget (default 2S),
compulsory floor and unsaturated continuous term with boundary and
last-phase conditions. Test arbitrary nonrectangular phase sets,
including phases touching and reusing boundaries, and compare with a
strict global physical-buffer replay that checks both data and overwrite
dependencies. The lower bound also covers vertex recomputation in the
relaxed version CDAG (use distinct updates per phase); replay initially
supports only compute-once, not arbitrary recomputation or version copies.
