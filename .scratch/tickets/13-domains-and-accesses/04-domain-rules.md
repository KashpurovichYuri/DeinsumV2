# 04: Domain rules

**What to build:** Let each loop of a statement run between bounds that may depend on the
loops around it and on the extents, so a triangle, a trailing square, an uneven split and a
window are declared and not enumerated; and let points, work, an address's chain of versions
and the producer of a version be answered without visiting updates.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the domain rule row and the decisions on work and chains.

**Blocked by:** [03 — Components with offsets and several operands](03-components-and-operands.md).

**Status:** ready-for-agent

- [ ] A domain rule gives each axis a lower and an upper bound, each an integer, an extent, an outer axis, or a sum of such terms with an integer constant; without a rule an axis runs from zero to its extent. A bound naming its own axis or an inner one is refused as not a loop nest, naming the axis. The spelling is this ticket's to settle and record.
- [ ] Control, TRMM: `C[i,j] = Σ_{k≤i} A[i,k]·B[k,j]`; the chain of `C[i,j]` has `i+1` steps, `producer(word, step)` inverts it, and work is `|j|·N(N+1)/2`, all compared with plain loops at small extents.
- [ ] Controls of the boundary: the triangular sum `s[i] = Σ_{j≤i} a[i,j]·b[j]`, work `N(N+1)/2`; the uneven split `j < i + w` with `w` an extent, work `Σᵢ min(i+w, N)`; an empty inner domain, `j < i − 2`, whose first addresses have a chain of no updates, keep version 0 and are still stored as outputs; and the convolution's window `i < N − P + 1`, declared from extents and equal, output for output, to 03's convolution with the window extent stated by the caller.
- [ ] Nothing above visits an update to answer: `work_of`, `reduction_step` and `producer` return at extents of a thousand as fast as at four, and `points` yields lazily; a test shows it.
- [ ] `analyze_io` on each control returns the compulsory floor and a reason naming the ruled domain for the capacity term.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.
