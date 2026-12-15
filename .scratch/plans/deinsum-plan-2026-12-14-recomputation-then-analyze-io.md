# Deinsum V2: plan from milestone 06 to automatic I/O analysis

State of 2026-12-14. Agreed with the user in conversation (four rounds of
questions). This file is the single copy of the agreed plan. It lives outside
the repository; its content moves into the repository through `/to-spec` and
`/to-tickets` (specs, tickets) and through a research note.

Read `.scratch/HANDOFF.md` for the state before this plan, then `git status`
and `git log --oneline -8`. Rules: `AGENTS.md`. Vocabulary: `GLOSSARY.md`.

## 1. What the user does next

1. Read this file and object to anything wrong.
2. Switch to the build agent and tell it to read this file.
3. There, in order:
   - close milestone 06 (section 5);
   - `/to-spec`, then `/to-tickets`, for the new milestone 07 (section 6);
   - implement 07, review it with `/code-review`;
   - `/to-spec` amendment and `/to-tickets` for milestone 08 (section 7).

## 2. Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Recomputation becomes an explicit, switchable rule **before** the automation of `analyze_io`. New milestone 07 holds it; the old 07 (`analyze_io`) is renumbered 08. | The rule changes what `replay` accepts, what can be proven, and what schedules are generated. Building automation first would bake "every update runs once" into three modules. Hand proofs and hand schedules first, automation after, as in milestones 01 to 05. |
| D2 | The rule is one Boolean per produced tensor, passed as `recomputation=` to `replay` and `analyze_io`. `True` (default): every intermediate may be recomputed. `False`: none. A mapping such as `{"x": True, "h": False}`: per tensor. | `True` is what SOAP and Deinsum do. The property belongs to the tensor, not to the declaration, so one declaration can be analyzed under both rules and compared. |
| D3 | Outputs are always computed once. Naming an output in the mapping is an error. | An output starts at a free zero, so restarting its chain is a free creation that no store covers; there is no phase proof for it. Deinsum never recomputes outputs. This is an assumption of the mode, not a permanent restriction. |
| D4 | Legality is the red-blue pebble game on the scalar DAG, expressed as a version rule (section 3.1). Nothing new is invented. `False` is exactly today's `replay`. | One authority on legality; both rules reduce to known models. |
| D5 | Bounds are relative to the rule. `report.lower_bound` bounds **every** schedule legal under the rule. Strategies are named families with their own bounds (section 3.2). | With recomputation allowed the provable bound is weaker (1,551 against 2,498 at MTTKRP 8^4, S = 8). A bound without its rule is not a claim. |
| D6 | Deliverables follow from the rule: `report.strategies` lists `reuse` always and `recompute` when some intermediate is recomputable. | Nothing is reported that the rule does not make available; nothing available is hidden. |
| D7 | The report carries two separated views: `lower_bound` (integer, proven, finite) and `soap_reference` (continuous: intensity, budget, tile, leading traffic term). | Apples-to-apples comparison with SOAP and Deinsum; the reference is also the starting shape for tiles. |
| D8 | The automatic generator uses one fixed move rule, reports "does not fit" structurally, and may run a producer's chain again when the rule allows it (section 3.3). | Searching for evictions inside a group stays out of scope (spec 07). Three outcomes must stay distinct: candidate, no fitting candidate from this generator, infeasible. |
| D9 | The candidate is chosen by replay among a small family of integer tiles near the reference tile that fit the capacity: least traffic, then lowest peak. | Integer rounding matters at small capacity (GEMM 8^3 at S = 8: side 2.83, box 2x2 wins with 576) and fades as S grows. This is the existing `best_feasible_candidate_by_replay` with a family derived from the declaration. |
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
| `recompute` | made again in the consumer's phase | four projections | 3,212 at X = 19 |
| all schedules under `True` | either | made here plus made earlier, each class given the whole budget | 1,551 at X = 19 |

- With `recomputation=False`, `report.strategies` is `(reuse,)` and
  `report.lower_bound` is its bound.
- With both available, `report.lower_bound` is the all-schedules number
  (1,551): a schedule may mix the two. Each candidate's replayed traffic is at
  least its strategy's bound.
- The `recompute` bound is conditional on phase-local production. A trace
  cannot be checked for it locally, so it is a strategy, not a rule.
- The all-schedules bound is crude (each class gets the whole budget). A joint
  budget would strengthen it; recorded as an open improvement.
- GEMM has no intermediate: every rule gives 374 at 8^3, S = 8 (X = 19).
- Fusion has cover exponent 1: only the compulsory floor
  `IJK + K + J + I` is provable under every rule; the exact tiny result stands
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
   the value. This generates Deinsum's MTTKRP tile instead of hand-writing it.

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
| `covers.py` (new) | exact covers, work caps, exact integer floors, continuous budget, reference tile |
| `graphs.py` | symbolic dependence graph from the declaration; candidate statement groups |
| `bounds.py` | phase proofs per rule and strategy; value, certificate, explanation |
| `schedules.py` | order to moves at a capacity; strategies; integer tile family; selection by replay |
| `analyze.py` (new) | `analyze_io(program, capacity, recomputation=True)` returning the report |
| `exact.py` | unchanged; covers `recomputation=False` |

Seams: one external seam, the rule (`False`, `True`, mapping are its three
adapters), consumed by `replay`, the bounds and the generator. No solver seam
inside the package; the reproduction keeps its own (`capture.py --solver`).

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

**Claim 3 (KKT is the cover).** At a maximizer with the budget tight and
$v_a>1$, stationarity gives $h_a=\lambda\sum_m y_mE_{ma}$. So
$w_m:=\lambda y_m$ is a tight cover, $\lambda=\alpha/X$, and
$y_m=w_mX/\alpha$. The multipliers MATLAB's `MaxRho.m` solves for are the cover
weights scaled by $\alpha/X$.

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
| `recompute` | at most $\lfloor f(X)\rfloor$ | $(X-S)(\lceil W/\lfloor f\rfloor\rceil-1)$ | 3,212 at X = 19 |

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
- MTTKRP: three solver requests; the fused group was selected; the output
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
   Reproduction README: SOAP assumes recomputation. Retire `HANDOFF.md` once
   the spec exists.

## 7. Milestone 08 (old 07): `analyze_io`

`git mv` the spec to `08-analyze-io.md`, move the tickets, update the README
milestone table and every "blocked by" link. Amend the spec with: the rule
keyword, strategies, `soap_reference`, the generator contract (section 3.3),
the certificate. Tickets keep their order and content, amended:

1. Report and fallback. Add: the three structured outcomes; the fallback under
   either rule. Weighted-sum example at S = 5: `score = 15`, peak at most 5,
   `12 <= lower_bound <= traffic`.
2. Single statement. Cover from incidence in exact arithmetic; strongest
   integer budget; GEMM 374 at X = 19; relabelled and transposed inputs;
   integer tile family chosen by replay; cover exponent 1; overlapping operand
   addresses.
3. Statement groups. Candidate groups from the graph; bounds combine by
   maximum; strategies and their bounds; fusion and the weighted sum through
   one call; the six-word 14-transfer witness.
4. Shared products. MTTKRP: the three bounds of section 3.2 from the
   declaration; Deinsum's tile generated under `recompute`; the two proofs at
   X = 20; the 2^4 witnesses (21 at ten words, 20 at eleven).

## 8. Later, not now

- Lean 4 in a separate `formal/` directory: check a certificate's cover, its
  inequality instance, exact floors and phase arithmetic; the phase-cutting
  lemma stays a cited hypothesis.
- Distributed execution; contraction path choice; reassociation; a cost model
  combining executed updates and traffic; a joint budget for the all-schedules
  bound; upstream's MATLAB replies if a cache becomes available.
- Dense RI-TJ, after the fundamentals are discussed.
