# 12 · Construct schedules and attain a parallel MTTKRP bound

**Status:** planned; re-pointed 2026-12-26 to follow the [engine plan](../plans/soap-engine.md),
whose phases A and B come first. The constructions and counts below are targets for
proof, implementation and independent review. [Roadmap](../plans/09-20.md) ·
[native SOAP](10-native-soap.md) · [arithmetic](11-reductions.md).

## Problem and solution

An optimizer's continuous tile is neither a memory-feasible sequential trace
nor a distribution with a known communication cost. Produce both kinds of
witness for MTTKRP. First use the existing ordered schedule families, then
explicitly authorize any different reduction. For the parallel case derive
a rank footprint, convert it to a network bound, construct a matching
distribution and check it on virtual ranks before generalizing the planner.

1. As a numerical user I want strict and relaxed results side by side, so a change of arithmetic cannot be mistaken for an improvement to an ordered schedule.
2. As a planner I want integer tiles, edges, buffers and intermediate choices checked at the requested capacity, so a continuous optimum cannot conceal a spill.
3. As a researcher I want a bound for arbitrary balanced assignments, so its proof does not assume the rectangular construction it is meant to test.
4. As a verifier I want explicit ownership, sends, contributions and merges, so I can check communication without trusting the planner's counts.
5. As a reader of Deinsum I want the symbolic reference, proved network cost and actual construction labelled separately, so a coincidence of tile shapes cannot identify their metrics.

## Sequential construction

Extend the existing order, box, group, span and move machinery where a
specific trace needs it. Keep statement order with explicit materialization,
the best replayed ordered candidate and a compute-once control. Add a
split or a streamed intermediate only with a legal replay. For RI compare
stored and streamed H against [RI-04](../tickets/09-ri-sequences/04-replay-the-transformed-algorithms.md).
Check any structured large-case cost formula against scalar replay on small
inputs before using it, and identify which large runs are modeled.

**Relaxed MTTKRP proposal.** All extents `n≥1`, `S≥5` scalar words, fresh
zero output, local product `x` free to repeat, and permission to visit
reduction leaves in blocked order. Take `b=floor(((S−1)/4)^(1/3))`.
Use sides `(b,b,b,b²)` on `(i,j,k,l)` with clipped edges. Hold an `I×L`
output tile across every `J,K` block. Load `T[I,J,K]`, `V[J,L]`, `W[K,L]`
for a block. For each `j,k,l` form one `x` and use it across `I`. Release
the inputs before the next block and store each output once.

* Four arrays of at most `b³` words plus one `x` need at most `4b³+1`.
  Check all operands, the accumulator and transition peaks.
* T is reread per L block; each factor per I block and the other reduction
  block; U is written once. The proposed traffic is at most
  `n³ ceil(n/b²) + 2n² ceil(n/b)² + n² = O(n³ + n⁴/S^(2/3))`.
* This is an upper bound. Repeating products across I blocks and visiting
  a K block for several j before the next K block generally violates the
  compute-once and lexicographic controls respectively. Test both refusals.
  Tightness for the **ordered** problem remains a separate question.

## First parallel contract

Use the same `x[j,k,l]=v[j,l]w[k,l]` and `u[i,l]+=t[i,j,k]x[j,k,l]`.
Measure **transmitted scalar words**, counting each point-to-point send
once. Report aggregate sends `Q_net` and maximum sends by any rank `Q_max`
independently. Receives are checked separately, not added. No assumption
of a particular network topology, link cost or collective algorithm.

* All extents eight, eight ranks, exactly 512 distinct consumer points per
  rank. The 4,096 consumer points partition the domain. The lower bound
  admits arbitrary point sets, not just Cartesian blocks. Balance applies
  to prescribed consumer updates, not to all FLOPs.
* One initial owner per input word, no initially available products or
  partial results, one required final owner per output word. Report the
  concrete owner maps. Use independent dense input addresses and structural
  execution; no exploitation of particular data values.
* Products are formed on the consuming rank from the two actual factor
  words, with recomputation permitted. Each contribution enters its
  output exactly once. Permit exact associative-commutative addition or
  the explicitly relaxed policy of [11](11-reductions.md).
* Only uncoded copies of individual inputs and scalar partial sums for
  **one identified output** may move. No transfer of `x`, combined messages
  charged as one scalar, cross-output coding or free multicast. A message
  carrying multiple words costs its payload. Track forwarding.
* Allow sufficient local storage; declare and check a finite budget for
  the witness including scratch and communication buffers. This bound is
  independent of local memory. There is no assumption of a 64-word local
  peak or claim about local slow-memory traffic.

## Derivation to certify

For the complete set of consumer points of rank `r`, let `A,B,C,D` be the
sizes of its projections on `ijk,jl,kl,il`. The last is the set of output
addresses **contributed to**, not the set owned at exit. Use the existing
fractional-cover proof for arbitrary sets, composing through the locally
made product. It gives

```text
W_r ≤ A^(2/3) (B C D)^(1/3) ≤ (2X_r/5)^(2/3) X_r/5
X_r = A+B+C+D
floor(χ(159)) = 506 < 512 = floor(χ(160)).
```

Thus `X_r ≥ 160` by [cap inversion](10-native-soap.md#three-questions-about-the-same-data).
No phase locality assumption is needed: the set is the entire rank's work.
For each input required on `d` ranks, at least `d−1` sends are necessary
from one initial copy, even with forwarding. For each output with contributors
on `d` ranks, the communication for that address must connect them to the
final owner. A connected graph spanning those contributors needs at least
`d−1` edges, including when a reduction uses relays. Owners outside the
participating ranks can only strengthen these inequalities. Every sent word
belongs to just one such address under this contract, so summing is valid.
All logical addresses participate. Double-count rank–address incidences:

```text
Q_net ≥ Σ_r X_r − (8³ + 3·8²) ≥ 8·160 − 704 = 576
Q_max ≥ ceil(Q_net / 8) ≥ 72.
```

The subtraction is for the single input copies and first output
contributions; it is not a reduction of sequential traffic by fiat.
Revisit the proof if inputs are initially replicated, products may travel,
the output protocol changes or assignment is unbalanced. A changed
placement may keep a lower bound while preventing attainment.

## Witness to generate

At equality `A=64`, `B=C=D=32`. Recover `(I,J,K,L)=(4,4,4,8)` and
the grid `(2,2,2,1)` from work, shares and extents. Do not select the
grid by kernel name or require a general distribution optimizer. Use the
following explicit construction as an independent control.

For rank `(a,b,c)` in `{0,1}³` use four consecutive `i,j,k` values
starting at `4a,4b,4c` respectively, and all eight `l`. Own the local
`t` block. For zero-based `l`, set `(x,y)=divmod(l mod 4,2)` (two
owner bits, unrelated to the product tensor).

| Word | Owner | Communication |
|---|---|---|
| `v[j,l]` | `(x,b,y)` | Send to the other three ranks with the same b |
| `w[k,l]` | `(x,y,c)` | Send to the other three ranks with the same c |
| `u[i,l]` | `(a,x,y)` | Other three ranks with the same a send their complete local partial to this owner |

Each rank owns eight of its 32 required words of each factor and eight
of its 32 contributed outputs. Each row costs 24 sends and 24 receives
per rank, 192 aggregate sends. No `t` moves. The eight ranks therefore
send 576 words, 72 per rank. **160 projected addresses is not an
instantaneous storage estimate.** Track staged words and product scratch.

An exploratory signed-integer check with seed 42 found 64 matching outputs,
512 consumer points and 160 projected addresses per rank, with these
send/receive counts. It was not a retained trace. Claim the two optima only
after a checked derivation, a generated witness, independent replay and
review under precisely the same contract. This is a finite **memory-independent**
network result. [PAR-08](../tickets/16-distributed-bounds/03-memory-regime.md)
addresses the distinct memory-dependent question in Deinsum §IV-E.

## Work order and verification

| Ticket | Result |
|---|---|
| [12/01](../tickets/12-schedules/01-ordered.md) | Ordered and stored/streamed controls |
| [12/02](../tickets/12-schedules/02-relaxed.md) | Relaxed sequential construction and counting argument |
| [12/03](../tickets/12-schedules/03-upstream-grid.md) | U4: first decomposition and emitted-code comparison |
| [12/04 · PAR-01](../tickets/12-schedules/04-contract.md) | Balanced execution and metric |
| [12/05 · PAR-02](../tickets/12-schedules/05-footprint.md) | Necessary rank footprint |
| [12/06 · PAR-03](../tickets/12-schedules/06-network.md) | Network lower bound from ownership |
| [12/07 · PAR-04](../tickets/12-schedules/07-distribution.md) | Generated equality grid, owners and transfers |
| [12/08 · PAR-05](../tickets/12-schedules/08-rank-replay.md) | Independent virtual-rank replay |
| [12/09 · PAR-06](../tickets/12-schedules/09-attainment.md) | End-to-end matched result |

Use signed exact controls, unequal and clipped sequential edges, one rank,
a renamed declaration, deliberately broken messages, duplicate terms,
wrong owners and an insufficient buffer. Keep proof construction independent
of the generator and replay independent of both. U4 observations and the
open ordered asymptotic question do not gate PAR-06. General grid search,
topology, real MPI and additional memory levels are out of scope.
