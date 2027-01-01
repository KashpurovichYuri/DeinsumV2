# Boundary-corrected space-time intensity (A4)

This is an independent entry-set proof of the Table 2 Jacobi-1D
coefficient from the pinned two-sweep declaration. It uses SOAP 2021
§4.5 (the X partition and intensity minimization), but does not assume
that an optimal phase is rectangular.

## Contract and projection

Each of L=2T sweeps writes M=N-2 interior values. The predecessor set of
an update (t,i) consists of (t-1,i+d) for d in D={-1,0,1}, except that
an address outside the interior denotes a fixed boundary input of the
preceding physical buffer. The first sweep reads original A. Every
prescribed vertex is needed by the last A sweep along the centre
chains. Each value version is a vertex, even when another version uses
the same physical scalar address. Arithmetic is the prescribed update
graph, not reassociation or substitution of a different recurrence.

The checked class is more general: a rectangular one-dimensional
periodic assignment with equal interior geometry on every sweep, reads
only translations of the immediate preceding buffer, a fixed offset
set D containing 0 and at least one other value, and the last sweep
requested. Let r=max|D| and d=|D|-1>0.

Cut any trace into phases of X-S transfers (the last may be shorter).
At most S distinct versions are resident at entry; at most X-S more
arrive through loads. For the set H of distinct update vertices computed
in a phase, all its predecessors outside H must be supplied externally,
so |entry(H)|<=X. This argument even permits recomputation in a relaxed
version CDAG. It does not charge a fixed boundary word per time step.

For every spatial column meeting H, the first update on its centre
chain in H has an external predecessor at the same column. Different
columns have different predecessors. Consequently the number of
columns meeting H is at most X.

Join consecutive occupied spatial columns into components when their
gap is at most r. Remove every component that comes within r columns
of either exterior. Each such component contains at most X columns,
so it cannot reach past the rX-wide strip at that boundary. Any
predecessor of a remaining vertex which was in H is still in the
remaining set H': no edge of displacement at most r joins different
components. All remaining rows are at least r columns from the
exterior. Thus entry(H') is a subset of entry(H) with no fixed
boundary predecessors. In particular H' contains all phase vertices
in the fixed bulk [rX,M-rX).

## An exact cap without a rectangularity assumption

Let P_t be the spatial set of H' at time t and h_t its cardinality.
Let e_t be the number of distinct external predecessors supplying this
row. The one-dimensional sumset inequality proved by the translated
input certificate gives |P_t+D| >= h_t+d when h_t>0. At most h_(t-1)
of these predecessors are in H'. Therefore
e_t >= h_t + d*[h_t>0] - h_(t-1).
Every predecessor here belongs to a unique previous time slice (initial
interior inputs belong to slice -1); the e_t do not double-charge a
single version. Telescoping up to the kth nonempty row gives
h_t+dk <= sum(e_s) <= X. In particular h_t <= X-dk.

The cap on bulk updates in any phase is hence

    chi_int(X) = sum_{k>=1} max(0,X-dk)
               = a X - d a(a+1)/2, a=floor((X-1)/d)
               <= X^2/(2d).

The integral bound follows by comparing the decreasing positive
linear function to its integral from 0 to X/d. No size sample or fitted
coefficient is used. For the three-point stencil d=2, this is X^2/4.

For budget X>S with positive chi_int, count the fixed bulk work

    W_bulk = L max(0,M-2rX)
    Q >= max(Q_comp, (X-S) max(0,ceil(W_bulk/chi_int(X))-1)).

This is a finite bound at any supplied admissible X. The implementation
defaults to the continuous choice, not an assertion of the exact finite
maximizing budget. If the whole live storage fits or there is no bulk,
the compulsory floor still applies. The former sweep-memory certificate
derives Q_comp=2N for Jacobi and shows the retained trace attains it at
S>=2N independent of T.

## Continuous comparison

Minimize X^2/(2d(X-S)) by the same monomial intensity routine as the
fresh-statement analyzer. The derivative changes sign at X=2S and
rho=2S/d, so the derived expression is (d/(2S)) W_total. For Jacobi W_total=2MT, d=2, hence 2MT/S.
Substituting M=N-2 gives the printed leading term 2NT/S.

At X=2S the excluded width is 4rS; to recover the leading coefficient
take S/M -> 0 and work L*M much larger than S^2, so phase
rounding and boundary losses are lower order. No assertion of a tight
schedule or equality to the lower bound follows. The finite formula is
safe also outside this regime. For asymptotic comparison where the
capacity term dominates the compulsory term one additionally takes
T/S large.

## Verification and limitations

- Exhaust arbitrary subsets of a small set of phase vertices embedded
  in a larger width, including boundary columns and spatial gaps.
  Count external versions from declared source dependencies.
- A full narrow strip with fixed boundary inputs is a counterexample
  to using the uncorrected X^2/4 cap for *all* updates: with N=4, T=10
  its 40 points have only six external versions. The bulk proof
  explicitly removes that case.
- The strict global physical-buffer replay records flow versions,
  reader-before-overwrite and writer order. Compare canonical and
  skewed interleavings to the independent per-sweep numerical replay;
  verify phase caps on the generated transfer trace at the same S.
- The relaxed recomputation guarantee is mathematical, not yet a
  replay option. The strict replay does not support copied versions,
  arbitrary reassociation, non-rectangular sweeps, multidimensional
  stencils or changing offsets. We do not yet derive an optimal
  temporally tiled schedule.
