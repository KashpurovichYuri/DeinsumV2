# Deinsum V2: plan from milestone 06 to automatic I/O analysis

Agreed on 2026-12-14; updated on 2026-12-19 after the pre-08 review, and on the same day in
section 7 (the 08/02 decisions) and [section 8](#8-after-the-baseline-analysis) (one question
for every contraction, the measured regimes and the stages after 08), and on 2026-12-20 in
section 8 (the order of the stages after 09). Sections 2–6
record the design and work leading up to 08. Milestones 06 and 07 are closed;
the [handoff](../HANDOFF.md#review-of-the-pre-08-corrections) records the verified revisions.

## 1. Where to resume

Planning stops before implementation. When work resumes, use the [four tickets in order](#7-milestone-08-analyze_io)
under the [approved 08 contract](../specs/08-analyze-io.md#public-interface).
The [handoff](../HANDOFF.md#queue) gives the first runnable comparison. The
[later proof and chemistry questions](#8-after-the-baseline-analysis) are separate from acceptance of 08.

## 2. Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Recomputation becomes an explicit, switchable rule **before** the automation of `analyze_io`. New milestone 07 holds it; the old 07 (`analyze_io`) is renumbered 08. | The rule changes what `replay` accepts, what can be proven, and what schedules are generated. Building automation first would bake "every update runs once" into three modules. Hand proofs and hand schedules first, automation after, as in milestones 01 to 05. |
| D2 | Pass `recomputation=` to `replay` and `analyze_io`. `True` (default): every intermediate may be recomputed. `False`: none. A mapping permits only explicitly enabled intermediates. | SOAP allows recomputation. Here permission is per intermediate, so the same ordered declaration can be compared under both rules. |
| D3 | Outputs are always computed once. Naming an output in the mapping is an error. | One mandatory store pays for its first creation. Allowing repeated output creation would require different accounting. |
| D4 | Replay checks the prescribed scalar dependencies using one addressed slot per word in each memory. `False` is compute-once execution. | A saved prefix may supply a permitted repeated suffix; this does not give a schedule access to all historical DAG vertices. |
| D5 | Bounds are relative to the rule. `report.lower_bound` bounds **every** schedule legal under the rule. Strategies are named families with their own bounds (section 3.2). | With recomputation allowed the provable bound is weaker (1,551 against 2,498 at MTTKRP 8^4, S = 8). A bound without its rule is not a claim. |
| D6 | Deliverables follow from the rule: `report.strategies` lists `reuse` always and `recompute` when some intermediate is recomputable. | Nothing is reported that the rule does not make available; nothing available is hidden. |
| D7 | The report carries two separated views: `lower_bound` (integer, proven, finite) and `soap_reference` (continuous: intensity, budget, tile, leading traffic term). | Apples-to-apples comparison with SOAP and Deinsum; the reference is also the starting shape for tiles. |
| D8 | The automatic generator uses one fixed move rule, reports "does not fit" structurally, and may run a producer's chain again when the rule allows it (section 3.3). | Searching for evictions inside a group stays out of scope (spec 07). Three outcomes must stay distinct: candidate, no fitting candidate from this generator, infeasible. |
| D9 | Rank fitting candidates by traffic, then peak, executed updates, and supplied order. | Equal traffic and peak can hide repeated work. An integer tile must fit when replayed; a continuous tile need not fit. |
| D10 | The tiny exact search covers `recomputation=False` only, and its docstrings say so. | Under recomputation the state space is far larger. |
| D11 | The bound module returns a plain-data proof certificate. Lean 4 comes after milestone 08 and checks only the combinatorial core of a certificate. | No Lean dependency in the package; scaling and `replay` confirm achievable costs, Lean would confirm the lower-bound side, which no measurement reaches. |
| D12 | Milestone 06 closes with the recorder fixed and the three records re-captured on the server (section 5). | The committed records should be produced by the committed code. The re-run takes seconds per example. |

## 3. Design

### 3.1 Rule and legality

```python
replay(program, inputs, capacity, trace, recomputation=True)    # default: the SOAP/Deinsum rule
replay(program, inputs, capacity, trace, recomputation=False)   # each update runs once (today's behaviour)
replay(program, inputs, capacity, trace, recomputation={"x": True, "h": False})
```

- Every produced word has a **version** in each memory: the number of steps of
  the current pass that are complete there, or none.
- Step 0 of a pass starts a fresh zero and needs no previous version. Step k
  needs version k-1 resident in fast memory. A consumer needs the completed
  version resident.
- A store records the held version in slow memory; a load restores it.
- Executing step 0 for a word that already had a pass is a **new pass**. It is
  legal only if the word's tensor is recomputable under the rule; otherwise it
  is today's error ("repeated update").
- Dropping a word is legal only if it is an input, or saved, or no longer
  needed, or recoverable by an allowed new pass.
- At the end every output word is complete and stored.
- `Replay` gains `updates`: executed updates, passes included. `program.work`
  stays the prescribed count. The difference is the compute cost of
  recomputation and is the hook for a future cost model.

Consequences: tests that assert a repeated-update error pass
`recomputation=False`; docstrings and tests that build or compare `Replay`
gain the field; notes 1 to 3 name their rule (`False`) in one sentence each.

### 3.2 Strategies and bounds

| Family | How a consumer obtains an intermediate | Proof | MTTKRP 8^4, S = 8 |
|---|---|---|---|
| `reuse` | the value computed once, kept or reloaded | every consumer uses its three value sources; product creations are marked once | 2,498 at X = 22 |
| Phase-local traces | each consumed product was made in its consumer's counting phase | four projections | 3,212 at X = 19 |
| all schedules under `True` | either | made here plus made earlier, each class given the whole budget | 1,551 at X = 19 |

- With `recomputation=False`, `report.strategies` is `(reuse,)` and
  `report.lower_bound` is its bound.
- With both available, `report.lower_bound` is the all-schedules number
  (1,551 for the baseline mixed proof): a schedule may mix the two.
- The 3,212 bound is conditional on phase-local production. `phase_local_holds`
  checks this on the complete trace at the bound's `S,X`; the strategy name alone establishes nothing about a phase cut.
- The all-schedules bound is crude (each class gets the whole budget). A joint
  budget would strengthen it; recorded as an open improvement.
- GEMM has no intermediate: every rule gives 374 at 8^3, S = 8 (X = 19).
- Fusion has cover exponent 1: use the compulsory floor `IJK + K + J + I`
  when the cover gives no stronger finite result. The exact tiny result stands
  (14 transfers if and only if S >= 6 at 2^3).

### 3.3 Generator (milestone 08)

1. **Fixed move rule, no search.** Load on first use, release on last use,
   release at statement boundaries, storing values needed later.
2. **Structured outcomes.** If the rule needs more than the capacity, the
   generator returns that with the update and words involved. The report
   separates: a candidate; no fitting candidate from this generator; infeasible
   (an update's own words cannot coexist).
3. **Recompute when allowed.** Under the `recompute` strategy the generator
   runs a producer's chain again inside the consumer's box instead of loading
   the value. A tile suggested by Deinsum still needs a legal sequential order.

Orders the generator tries, all replayed, least traffic first:

- statement order, each statement a group (the fallback);
- immediate consumption of a completed intermediate when it fits;
- clipped boxes over a statement's axes, reduction axes streamed inside the box;
  under `recompute`, intermediate operands are produced inside the box.

The report keeps three things apart: the reference tile, the integer box used,
and the measured traffic.

### 3.4 Module map after milestone 08

| Module | Role |
|---|---|
| `model.py` | declaration; gains clipped-box enumeration and projection sizes per box |
| `replay.py` | the authority on legality; version rule; `updates` |
| `covers.py` (new) | exact covers, work caps, exact integer floors, continuous budget, reference tile; the exact check of a proposed primal/dual pair |
| `solvers.py` (new, decided 2026-12-19) | the solver seam: the cover-proposer protocol, exact vertex enumeration by default, the optional HiGHS adapter behind the extra `solver`; the only module that may import a non-standard package, and only lazily |
| `graphs.py` | symbolic dependence graph from the declaration; candidate statement groups |
| `bounds.py` | phase proofs per rule and strategy; value, certificate, explanation |
| `schedules.py` | order to moves at a capacity; strategies; integer tile family; selection by replay |
| `analyze.py` (new) | `analyze_io(program, capacity, recomputation=True, solver=None)` returning the report |
| `exact.py` | unchanged; covers `recomputation=False` |

Seams: two external seams. The rule (`False`, `True`, mapping are its three
adapters), consumed by `replay`, the bounds and the generator. The cover
proposer, added by the [08/02 decisions](../tickets/08-analyze-io/02-projections-and-tile.md)
on 2026-12-19: a proposer suggests a primal/dual pair and the exact check alone
admits it; the default enumerates vertices and an adapter to SciPy's HiGHS sits
behind the optional extra `solver`. The reproduction keeps its own solver seam
(`capture.py --solver`), which answers upstream's request format.

Report: `lower_bound`, `groups` (statements, projections, explanation, tile),
`strategies`, `soap_reference`, `certificate`, `candidate_trace(strategy=None)`.

## 4. Mathematics to write down (research note 4)

Two parts. Part A is the derivation the user asked to have written down.

### 4.1 Part A: the cover problem is SOAP's solver problem

**Problem posed** (upstream's request `"<Dom>;<H>"`). Maximize the work
$H(v)=\prod_a v_a^{h_a}$ over tile lengths $v_a\ge 1$ subject to the required
data $\sum_m y_m \le X$, where $y_m=c_m\prod_a v_a^{E_{ma}}$ is the size of
the projection of the tile on its $m$-th access and $E_{ma}=1$ when access $m$
depends on axis $a$. For dense contractions $h_a=1$ and $c_m=1$.

**Cover.** A cover is a vector $w\ge 0$ with $\sum_m w_m E_{ma}\ge h_a$ for
every axis. Its weight is $\alpha=\sum_m w_m$. The cover problem minimizes
$\alpha$. It is a linear program with a 0/1 matrix and integer right-hand side,
so its optima are small rationals.

**Claim 1 (every cover bounds every tile).**
$H(v)\le\chi_w(X):=\prod_m\left(\frac{w_mX}{\alpha c_m}\right)^{w_m}$.
Proof: $\prod_m y_m^{w_m}=\prod_m c_m^{w_m}\prod_a v_a^{\sum_m w_mE_{ma}}
\ge \prod_m c_m^{w_m}H(v)$, so $H(v)\le\prod_m(y_m/c_m)^{w_m}$. Weighted AM-GM
on $y_m$ with weights $w_m/\alpha$ gives $\prod_m y_m^{w_m}\le\prod_m(w_mX/\alpha)^{w_m}$
because $\sum_m y_m\le X$. Combine.

**Claim 2 (the cover's tile attains it).** If lengths $v_a\ge 1$ solve
$y_m=w_mX/\alpha$ and every axis with $v_a>1$ is covered exactly, the tile is
feasible and both inequalities are equalities. So the maximum work is exactly
$\chi_w(X)=C X^{\alpha}$ with $C=\prod_m(w_m/(\alpha c_m))^{w_m}$.

**Claim 3 (a tile satisfying the equality conditions).** At a maximizer with the budget tight and
$v_a>1$, stationarity gives $h_a=\lambda\sum_m y_mE_{ma}$. So
$w_m:=\lambda y_m$ is a tight cover, $\lambda=\alpha/X$, and
$y_m=w_mX/\alpha$. This describes stationarity for that box problem. It does
not identify a minimum-exponent cover or establish what MATLAB returned.

**Budget.** $\rho(X)=CX^{\alpha}/(X-S)$. For $\alpha>1$ its minimum over $X>S$
is at $X=\alpha S/(\alpha-1)$. For $\alpha=1$ it decreases to $C$ as $X\to\infty$:
this is upstream's `constant_intensity` shortcut.

**Exact floors.** With rational $\alpha=p/q$ the floor of $CX^{\alpha}$ is
found by integer arithmetic. Examples: $f(X)^3=4X^5/3125$ for the four
projections of MTTKRP, $g(X)^2=X^3/27$ for three. In floating point
$\lfloor f(20)\rfloor$ comes out as 15; the exact value is 16.

**Every upstream answer follows by hand** (checked against the server records
in `repro/upstream-soap/observed/`):

| Request | Cover | alpha | Work cap | Budget X | Intensity |
|---|---|---|---|---|---|
| `i*j + i*k + j*k; i*j*k` (GEMM) | (1/2, 1/2, 1/2) | 3/2 | $(X/3)^{3/2}$ | 3S | $\sqrt{S}/2$ |
| `i*j*k + i*j; i*j*k` (fusion, h) | (1, 0) | 1 | $X$ | none | 1 |
| `i*j + i + j; i*j` (fusion, y) | (1, 0, 0) | 1 | $X$ | none | 1 |
| `j*l + k*l; j*k*l` (MTTKRP, x) | (1, 1) | 2 | $(X/2)^2$ | 2S | $S$ |
| `i*j*k + j*k*l + i*l; i*j*k*l` (MTTKRP, u) | (1/2, 1/2, 1/2) | 3/2 | $(X/3)^{3/2}$ | 3S | $\sqrt{S}/2$ |
| `i*j*k + i*l + j*l + k*l; i*j*k*l` (fused) | (2/3, 1/3, 1/3, 1/3) | 5/3 | $(2X/5)^{2/3}(X/5)$ | 5S/2 | $S^{2/3}/3$ |

Replayable with `repro/upstream-soap/open_solver.py` (exact cover plus a SciPy
solve of the same problem at three budgets; the server records show relative
gaps of 1e-10 or smaller) and, after milestone 08, with `covers.py`.

### 4.2 Part B: which schedules a bound covers

Setting: MTTKRP with all extents $N$; $P=N^3$ product updates, $W=N^4$
consumer updates, $Q_0=N^3+3N^2$. Marks are every load and the first update of
each $u$ address (covered by its final store). Phases are cut every $X-S$
marks. Write $f$ and $g$ for the two work caps above.

| Rule or strategy | Consumers in a phase | Bound on traffic | Best at $N=S=8$ |
|---|---|---|---|
| `False`, or `reuse` | at most $\lfloor g(X)\rfloor$; each $x$ creation marked once | $(X-S)(\lceil W/\lfloor g\rfloor\rceil-1)-P$ | 2,498 at X = 22 |
| `True`, all schedules | at most $\lfloor f(X)\rfloor+\lfloor g(X)\rfloor$ | $(X-S)(\lceil W/(\lfloor f\rfloor+\lfloor g\rfloor)\rceil-1)$ | 1,551 at X = 19 |
| Phase-local at this $X$ | at most $\lfloor f(X)\rfloor$ | $(X-S)(\lceil W/\lfloor f\rfloor\rceil-1)$ | 3,212 at X = 19 |

Each with the compulsory floor as a minimum. At $X=20$ the first two rows are
note 3's 2,368 and 1,488.

**Where compute wins.** Leading terms: `reuse` costs $\Theta(N^4/\sqrt S)$,
`recompute` costs $3N^4/S^{2/3}$ and repeats $N^3(N/I-1)$ products with
$I=S^{1/3}$. The ratio is $S^{1/6}$: 1.41 at S = 8, 2 at S = 64, 4 at S = 4096.
At $N=S=8$ tile quantisation dominates; an unreplayed estimate puts both
schedules near 5,440. Milestone 07 measures this (ticket 07/02).

**What the papers say.** SOAP (2021), Lemma 5: "we allow a vertex
recomputation". Deinsum (2022) never mentions recomputation; its fused tile
recomputes $x$ in every row block, and its printed constraint omits the output
term $IL$ that its code sends to the solver.

### 4.3 Findings about upstream (for spec 06)

- All three clean-clone runs on `host01` succeeded with the open solver.
  GEMM is identical to the local preflight except for environment fields.
- Fusion needed steering of the sample extents; the first attempt recorded the
  outer-product program. No group asked a solver: `soap.py` returns on the
  constant-intensity branch before any solver is contacted, with or without
  MATLAB. $\rho=1$ because `T[i,j,k]` carries all three axes.
- Upstream selected the two fusion statements separately. `compare_st`
  compares $Q(y)$ with $Q(h;y)$, not complete partitions. By upstream's own
  numbers the fused group ($IJK$) is below the separate total ($IJK+IJ$).
- MTTKRP: four exchanges for three distinct requests; the fused group was selected; the output
  projection `i*l` is in the request.
- Reuse: the symbolic dependence graph with access-annotated edges and
  accumulator self-edges; the cover problem. Do not reuse: `simplify_dom_size`,
  `Q = V` as a traffic number, `compare_st`, symbolic tiles as schedules.
- Open: upstream's own MATLAB replies were never observed. Open-solver replies
  are labelled references.

## 5. Closing milestone 06

Agent, in the build agent:

1. `repro/upstream-soap/recorder.py`: add `variables` to `RESULT`; test that
   the first solve of a request lists the variables.
2. Spec 06: add "Findings and what we reuse" (section 4.3); update status.
3. Tickets 06/01 to 06/03: observations, mapping to our model, what is reused;
   tick the boxes that hold.
4. Commit `observed/{gemm,fusion,mttkrp}-open/`; delete `observed/local-gemm-open/`
   and point its three links (ticket 06/01, reproduction README, HANDOFF) at
   the remote records.
5. Push.

User, on the server:

```sh
cd DeinsumV2 && git pull && cd repro/upstream-soap
./run.sh --example gemm   --solver open --out observed/gemm-open
./run.sh --example fusion --solver open --out observed/fusion-open
./run.sh --example mttkrp --solver open --out observed/mttkrp-open
```

Agent: commit the refreshed records, close the first box of 06/01, push.
Milestone 06 is closed with one caveat recorded: upstream's own solver was not
observed.

## 6. Milestone 07 (new): the recomputation rule

Spec `.scratch/specs/07-recomputation.md`; tickets in
`.scratch/tickets/07-recomputation/`, in this order.

1. **Version rule in `replay`.** Section 3.1: the keyword, version tracking,
   `updates`, the mapping validated against produced tensors, outputs never
   recomputable. Tests: a recomputed intermediate gives the same outputs and
   counts the extra updates; outputs cannot be recomputed; order inside a pass
   is enforced; existing rejection tests pass `False`.
2. **Hand schedules that recompute.** MTTKRP in Deinsum's style: a box over the
   consumer's axes $(i,k,l)$ with $j$ streamed and products made inside the box.
   Replay at 2^4 and 8^4 beside the existing schedules (store x, retain x,
   rank slabs, materialise then consume). Fusion: recomputing `h` re-reads
   `T`; show the numbers. One table: traffic, peak, executed updates.
3. **Bounds per rule.** `bounds.py` gains the two recomputation proofs for a
   consumer statement with one intermediate operand, with the strongest
   integer budget found in exact arithmetic; `three_projection_bound` is
   documented as the `reuse` bound. Research note 4 with parts A and B above.
   Tests recover 2,498, 1,551 and 3,212 at 8^4, S = 8, and the exact floor
   of $f(20)$ is 16.
4. **Documents.** `GLOSSARY.md`: Recomputation, Pass, Recomputation rule,
   Executed updates, Strategy, SOAP reference, Cover. README: the rule and the
   table. `AGENTS.md`: the rules are options, the default is SOAP/Deinsum's.
   Reproduction README: SOAP permits recomputation. The handoff records the
   closure evidence and points to the next ticket.

## 7. Milestone 08: `analyze_io`

Keep the headline lower bound relative to the **declared arithmetic, capacity and caller's recomputation rule**.
A proof for a larger execution set also bounds every subset; a compute-once proof needs its premise
checked before it can apply under a permissive rule. Report a phase-local result with its extra premise.
The continuous SOAP reference, the cost of the best supplied candidate and a tiny exhaustive optimum
are separate results. Keep the installed package installable and runnable on the
standard library alone, with the solver seam of the [08/02 decisions](../tickets/08-analyze-io/02-projections-and-tile.md),
and the existing single-letter axes.

1. **[08/01 — Compulsory floor and fallback](../tickets/08-analyze-io/01-report-and-fallback.md).**
   Build the symbolic report from declared accesses, including accumulator self-edges. No scalar
   enumeration, tensors of values or candidate construction on a report-only query. On request,
   count a candidate using the same version, residency and transfer rules as numerical replay.
   Both must reject a trace item that is neither `Point` nor `Move` with `ValueError`; retain
   supported numerical input containers. Use the [weighted-sum witness](../HANDOFF.md#queue)
   at `S=5`: floor 12, fallback 16, peak 5, `score=15`.
   Prove an update cannot fit by naming its **distinct addresses**. Scalar `x=a*a` fits two
   words; in matrix square of side at least two, `C[0,0] += A[0,1]*A[1,0]` needs three.
   Merely exceeding capacity on the fallback proves only that candidate missed.
2. **[08/02 — Single-statement proof and tile](../tickets/08-analyze-io/02-projections-and-tile.md).**
   Check a proposed cover on **accesses** before summing weights on the same tensor's union of
   charged addresses. For matrix square the three half weights become `(1, 1/2)` on `(A,C)`;
   the cap is $2(X/3)^{3/2}$. Charging both reads as disjoint would give a false smaller cap.
   If a repeated operand is a produced intermediate, correct artificial marks once per marked
   creation, with a compute-once premise if the correction uses the tensor size.

   For an optimal-exponent claim with incidence matrix $E$ (accesses × axes) and work powers $h$,
   check rational $w,e\ge0$, $E^T w\ge h$, $Ee\le\mathbf 1$ and $\sum w=h^Te$.
   That certifies the exponent, not the finite constant, equality tile or legal order.
   A useful cover-only case is `ab + cd + ac + bd ≤ X` for work `abcd`: optimal vertices can
   have zero weights: `(1,1,0,0)` and `(0,0,1,1)` are both optimal, as is their all-positive midpoint. Since `Dom=(a+d)(b+c)`,
   `abcd ≤ X²/16`, attained by `a=b=c=d=√X/2` for continuous lengths and `X≥4`.
   The [open solver](../../repro/upstream-soap/open_solver.py) rejects this request when it looks for an
   all-positive optimal vertex. Use it as a control for the cover calculation; it neither requires
   a four-operand statement nor invalidates the captured runs. A feasible cover still bounds work
   when no equality tile exists. Use exact floors and justify the stopping rule for the actual
   cap, including each floor of a sum; handle exponent one separately.

   When adding per-tensor spans to candidate selection, avoid scanning the full use list for
   each touch of a word. Decide the empty-span behaviour: on `gemm(1,2,1)`, `hold={"A": ""}`
   currently fails looking up a use. Exercise split and in-group releases at a read versus a
   fresh definition; a later fresh definition of a protected word is still an illegal repeat.
   Keep the size-eight GEMM controls at `S=8`: bound 374 at `X=19`, replayed schedule 576.
3. **[08/03 — Statement groups](../tickets/08-analyze-io/03-statement-groups.md).**
   SOAP SPAA’21 §6.1, Def. 6 and the proof of Lemma 5 use array membership. A phase can
   make one word of `x` and load another word of `x`; membership alone cannot justify charging
   either word's factors. For each supply class prove which addresses were resident at entry,
   loaded, or first created with a mark paid by a final store (or explicitly corrected).
   Fusion's `h` may finish from a reloaded prefix; that does not bring all its inputs into
   this phase. Retain the compulsory floor if no stronger charge argument applies. Combine
   whole-program bounds by maximum; summing needs a proof that no transfer is charged twice.
   Compare with the **14-transfer witness at six words**. The [fusion record and explanation](../tickets/06-upstream-soap/02-fusion.md)
   already identify leading-degree simplification as the reason for the fused `i*j*k`. All five
   calls returned directly without a solver exchange; keep the omitted operands in finite accounting.
4. **[08/04 — Shared products](../tickets/08-analyze-io/04-shared-products.md).**
   Recover the [three 07 counts and their scopes](../specs/07-recomputation.md#schedules-and-proofs-to-compare).
   Use the factor proof when a final-output consumer reads a direct input and a product made
   from two external inputs without a reduction. Map the producer dimensions into consumer
   coordinates and check the cover there. At `8⁴,S=8`, retain 2,498
   (compute-once `x`), 1,551 (mixed supply), and 3,212 (phase-local at `X=19`).
   Preserve the published traversal. An integer subtile may stream a reduction in contiguous
   order; visiting steps `0,2,1,3` is illegal even if recomputation is permitted.
   At `2⁴`, compare 21 transfers at ten words and 20 at eleven. Exhaustion establishes
   that eleven is necessary for compulsory traffic at that size even under permission.

   In Deinsum SC’22 §IV-B, Lemma 1 prints the reciprocal units for intensity: use work per
   transfer in `Q ≥ work/ρ`. §IV-E's constraint omits `IL`, present as `i*l` in the
   [recorded MTTKRP request](../specs/06-upstream-soap.md#findings-and-what-we-reuse).
   The §II-E `t0`, `tensordot`, `Allreduce` example is distributed code, not a sequential
   witness for §IV-E. Attribute solver replies to the open solver; MATLAB was not observed.

## 8. After the baseline analysis

**One question, one answer shape.** Every declared program, from linear algebra or from
chemistry, is asked how much traffic every schedule must pay at a capacity: $Q_{\min}(S)$.
The report certifies the larger of the compulsory floor $Q_0$ and the capacity term, and a
replayed schedule bounds the minimum from above. For every finite program there is a
compulsory-traffic threshold $S_0$ from which $Q_0$ is attainable, and an excess
$\Delta(S)>0$ below it. Programs differ only in which ingredient is informative. Measured on
2026-12-19 with the half-weight cover through `phase_bounds`:

| Program | $Q_0$ | Least exponent | Capacity term above $Q_0$ | $S_0$ | Replayed cost |
|---|---|---|---|---|---|
| GEMM $8^3$ | 192 | $3/2$ | from 3 to 27 words; 374 at $S=8$ | tiny search only | 576 at $S=8$ |
| MTTKRP $8^4$ | 704 | $3/2$ or $5/3$ for the consumer, $1$ for the product | yes: 1,551, 2,498 and 3,212 by scope | 11 at $2^4$, by exhaustion | the hand families |
| Weighted sum (fusion) | 12 | $1$ | only at 3 words | 6 words at the tiny size, by exhaustion | 16 at $S=5$; 14 at six |
| Dense RI-TJ | $PM+2M$ | $1$ in both statements | only at 3 words | $2M+2$ for $P=2$ and $3M+1$ for $P\ge3$, attained | the p-slab order at $S_0$ |

The stages that follow share this shape. The RI paper's other five sequences are measured in [spec 09](../specs/09-ri-sequences.md): every Coulomb statement has exponent one and every exchange statement $3/2$.

- **Stage 1, milestone 08: one automatic answer for any declared sequence.**
  [02](../tickets/08-analyze-io/02-projections-and-tile.md) for a single statement,
  [03](../tickets/08-analyze-io/03-statement-groups.md) for statement groups and
  [04](../tickets/08-analyze-io/04-shared-products.md) for shared products, each checked
  against the pinned DaCe records where they exist.
- **Stage 2, [09 — the RI contraction sequences](../specs/09-ri-sequences.md), its transformed tickets:** the six sequences of the RI paper, raw and transformed, for Coulomb, for exchange and for both, declared on the paper's paths and analyzed through the same call; the thresholds of `TJ`, `TK` and `TJK`, the excess below them and the earlier examples' thresholds, so that $S_0$ and $\Delta(S)$ become one reported ingredient with a certificate. The two raw tickets, 05 and 07, move behind Stage 3 by the user's ordering of 2026-12-20.
- **Stage 3, distributed execution on the transformed sequences:** specified with `to-spec` while Stage 2 is implemented. The paper splits the auxiliary index across processes, so a rank's program is the declared sequence at local extents and the new quantity is communication. Abstractions are settled first: the pinned DaCe code's process grids and local domains are reviewed as [08/02](../tickets/08-analyze-io/02-projections-and-tile.md) reviewed the rest, each concept taken, taken with change or refused. The shared Fock accumulator belongs here: the paper reduces $J$ and $K$ in two all-reduces, and one accumulator would need one.
- **Stage 4, after the raw tickets of 09:** the transform (Eq. 8, Algorithm 3) as a program of its own, a GEMM-like stage; permutational symmetry and triangular domains; the SCF loop that repeats the builds. The RI paper's algorithms are the schedules to replay; no SOAP record exists for them.
- **Stage 5, deferred:** Lean certificate checking, a combined work and traffic cost model
  and a MATLAB comparison.

**Joint MTTKRP budget (a strengthening after 08/04, independent of milestone 09).** For the canonical declaration with
distinct tensors, let $n_t,n_u$ count the charged address unions across both supply classes,
$n_v,n_w$ the local factors, and $n_x$ the incoming products. The five counts share one budget
$\sum n\le X$. The local and incoming classes can use the **same** `t` and `u` words. Bound
their combined work by maximizing
$\lfloor(n_t^2 n_u n_v n_w)^{1/3}\rfloor+\lfloor(n_t n_u n_x)^{1/2}\rfloor$
over nonnegative integer counts. Each term is monotone, so at `X=19` it suffices to enumerate
the 8,855 tuples with sum 19 using exact roots. The maximum is 19: `(8,4,2,2,3)` gives
`10+9`. At `8⁴,S=8` this yields `Q ≥ 11 × (ceil(4096/19) − 1) = 2,365` transfers for all legal
traces, at this budget. The baseline separately allows `14+15` and gives 1,551. Retain both
as controls. Before generalizing, prove the shared budget for each supported tensor identity
and bound the cost of its maximization. The integer maximum is for a work cap; it proves
neither an attaining schedule nor that `X=19` is best. A wider hand-schedule sweep can wait.

**First chemistry milestone: the six RI sequences, transformed first ([spec 09](../specs/09-ri-sequences.md)).** They follow Algorithms 4 and 5 of the RI paper; dense RI-TJ is the first. With transformed
`E[p,i,j]` supplied, declare `V[p] = Σᵢⱼ E[p,i,j] D[i,j]` followed by
`J[i,j] = Σₚ E[p,i,j] V[p]`, with `J` the only final output. Keep both AO indices explicit.
Writing $M=N_{\rm AO}^2$, $P=N_{\rm aux}$, the compulsory floor is $Q_0=PM+2M$, exactly as
the package counts it. Each statement has a projection covering every axis ($\alpha=1$), so
the capacity term exceeds the floor only at three words; the rest of $Q_{\min}(S)$ below
$S_0$ needs a residence argument. `min_capacity_at_compulsory_traffic` on the two
statements, with moves emitted for its order and replayed under `False`, gives **10** at
`N_AO=2` for `P=2` (`Q₀=16`), **13** for `P=3` (`Q₀=20`) and **13** for `P=4`. The
p-slab order, one emitter group that for each $p$ finishes $V[p]$ from all $(i,j)$ and then
updates every $J[i,j]$, attains the floor with the right numbers and peaks at **2M+2** for
$P=2$ and **3M+1** for $P\ge3$: 13, 28, 49 and 193 words at $(N_{\rm AO},P)$ of $(2,3)$,
$(3,3)$, $(4,5)$ and $(8,8)$. Necessity beyond two AOs is the cut bound still to prove; in
general `V[p]` has multiple readers, so a strict witness alone cannot establish necessity
under recomputation. Compare `p`-streaming with separated `V[p]` blocks by replay at equal
`S`; the proposed small-memory costs `5PM` and `(2+3/S)PM`, respectively, are leading
estimates to check with actual block widths, edge blocks and final stores.

**Raw RI-J (Eq. 6), in [09/05](../tickets/09-ri-sequences/05-thresholds-of-the-raw-sequences.md).** In the path $R_c=\sum_{ij} E_{cij}D_{ij}$,
$W_b=\sum_c (V^{-1})_{bc}R_c$, $J_{ij}=\sum_b E_{bij}W_b$, a metric contraction
intervenes, and it is what separates the raw and transformed sequences: every $R_c$ must be
complete before any $W_b$, so the integrals stay resident. The exact strict thresholds at
two AOs and one occupied orbital are 12, 17 and 22 for $P=2,3,4$, and 22 at three AOs and
$P=2$, against $2M+2$ or $3M+1$ for the transformed sequence; they fit $PM+P+2$, which
[09/05](../tickets/09-ri-sequences/05-thresholds-of-the-raw-sequences.md) is to prove. At `N_AO=P=2`, strict statement order **without a release between statements**
replays at `S=13` with 16 reads and four writes: all raw `E` words are read just once.
This is a question about physical residence, not the exponent of a cover.

The joint-budget study is independent of milestone 09. After it, the transform (Eq. 8) is a candidate for a separate
spec: identify the GEMM-like stage and its cover on the chosen path. The Irbis `N=1` wall times in Tables 2–5
(14,703 s transform, 6,553 s RI-K, 3,213 s RI-TK, 34 s RI-J/TJ) motivate later targets;
they measure the paper's implementation, not transfers in the dense sequential model.
Reassociation or split reductions would need their own arithmetic semantics and accounting
for partial-sum storage and combine operations. Lean certificate checking, a combined
work/traffic objective and a MATLAB comparison also remain deferred; distributed execution
does not, by the ordering of 2026-12-20 in the stages above.
