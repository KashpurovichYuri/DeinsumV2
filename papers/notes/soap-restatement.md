# SOAP §§2–5 restated in our terms

**Ticket A2, research. 2026-12-26.** A reading of Kwasniewski et al., *Pebbles,
Graphs, and a Pinch of Combinatorics: Towards Tight I/O Lower Bounds for
Statically Analyzable Programs* (SPAA '21), §§2–5, against research notes 1–5
and the package at `701879e`. Everything here is by reading unless it is
marked **executed**; the executed checks are small enumerations run outside the
repository and are specified in [11](#11-the-executed-checks) so that they
can be remade. No test, package command or notes program was run; only the
programs and sessions of 11 printed the numbers quoted here. The plan's table "What the engine needs"
and its three facts are checked in [10](#10-what-this-changes-in-the-plan).

Page numbers `p. n` are the PDF's. `[27]` is the paper's reference 27, the LU
paper under `papers/io/2020 …`, from which Lemmas 1–2 and the method for (8)
are imported; `[16]` is the SC'19 paper under `papers/io/2019 …`. Formulas that
`mutool` garbles were read from the rendered page; this was needed for (1),
(4)–(9), Table 1 and Figure 2's callouts. Deinsum's notation is read from its
§IV (PDF pp. 6–7). A section number with § is the paper's; a bare number such as 5.4 or (7.1) is a
section of this note; "note n §x" is research note n under `papers/notes/`.

---

## 1. Scope and reading conventions

**Version.** SPAA '21, July 6–8 2021, ACM ISBN 978-1-4503-8070-6, DOI
10.1145/3409964.3461796, 13 pages, `papers/io/2021 Kwasniewski et al - …pdf`.
§6 (multi-statement SOAP, Definitions 5–6, Lemma 5, Theorem 1) is A6's and is
cited only where §§2–5 lean on it.

**Symbols.**

| Paper (§, Table 1 p. 4) | Ours (`GLOSSARY.md`) | Deinsum 2022 §IV | Note |
|---|---|---|---|
| CDAG $G=(V,E)$: vertices are data, edges dependences (§2.1 p. 2) | scalar computational DAG | — | "one vertex corresponds to one version of a single array element" (p. 9) |
| non-input vertex $\leftrightarrow$ iteration vector $\psi$ (§3 p. 4) | a `Point` (one update); its result is a **value version** | iteration vector $\psi=[i,j,k,l,a]$ (§IV p. 6) | our `Program.sources` gives the value sources of a point (`src/deinsum/model.py:356-361`) |
| program inputs: in-degree 0; program outputs: out-degree 0 (§2.1) | inputs (`model.py:170`); **designated** final outputs (`model.py:139-141`) | input arrays $A_1,\dots,A_n$ | a never-read intermediate is an output for the paper, not for us |
| $S$ red pebbles; unlimited blue pebbles | capacity $S$; slow memory | fast memory of size $S$ | `Ss` in the pin's records |
| moves load, store, compute, discard (§2.1) | `Move` load, store, drop; update | — | our drop refuses to lose a protected live value (`src/deinsum/replay.py:224-234`); the paper's discard has no check |
| I/O cost of $P$; I/O cost $Q$ of $G$ (§2.1) | traffic of a trace; minimum traffic $Q_{\min}(S)$ | $Q(\Psi)$, $Q$ | |
| $\psi^t$, $\mathcal D^t$, $\psi$, $\mathcal D$ (§3 (2)–(3)) | axis, extent, `Point.indices`, iteration domain | $I=\times_{\mathrm{idx}}\{0..N_{\mathrm{idx}}-1\}$ (§II p. 2) | ours rectangular: `Program.extents` (`model.py:129-171`) |
| subcomputation domain $D(H)=D^1\times\dots\times D^\ell$ (Def. 1) | the box bounding a set of points | $I,J,K,L$: numbers of values of $i,j,k,l$ during $\Psi$ (§IV-E p. 7) | |
| subcomputation $H\subseteq V$ | a finite set of points of one statement (note 4, Part B, Lemma 3) | execution set $\Psi$, $\lvert\Psi\rvert=X$ (§IV p. 6) | |
| rectangular subcomputation $H_{\rm rec}(D)$ (Def. 4) | box, tile (note 4, Part A) | tile $I(X),J(X),\dots$ | |
| $A_j[\phi_j(\psi)]$ | `Word`, a logical address; access map; `Access(name, axes)` | | ours: one axis per tensor dimension, no offset (`model.py:75-94`) |
| access function vector $\phi_j=[\phi_{j,1},\dots,\phi_{j,n_j}]$, translation $t_k$, offset set $\hat t^i$ (§3 (5)–(6), Def. 3) | — | — | lacking |
| access set $\mathcal A_j=\phi_j[H]$ (Def. 2) | projection | $\mathcal A_i(\Psi)$ (§IV-B p. 6) | |
| $\mathrm{Dom}(H)$, $\mathrm{Dom}_{\min}(H)$, $\mathrm{Min}(H)$ (§2.2) | entry words plus marks charged in a phase | — | see 3.2 for the literal definition |
| $X$: $X-S$ I/O moves per subsequence; $\lvert\mathrm{Dom}_{\min}(H)\rvert\le X$ | projection budget $X$ | $X$: **both** $\lvert\Psi\rvert$ and the bound $\sum_i\lvert\mathcal A_i\rvert\le X$ (§IV-A p. 6, §IV-E p. 7) | clash: the paper's $X$ is a budget, Deinsum's is a work |
| $X$-partition $\mathcal P(X)$, $h$, $\mathcal P_{\min}$, $\mathcal P_{opt}$ | counting phases; `PhaseBound.full_phases` | — | |
| $H_{X,\max}$, $\chi(X)$ | work cap $\chi(X)$; `WorkCap` | | |
| $\rho=\chi(X)/(X-S)$ (§2.2) | computational intensity | $\rho=\sqrt S/2$ for GEMM (§IV-A p. 6) | "for each loaded element, no more than $\rho$ new elements can be computed" |
| $X_0=\arg\min_X\rho$ (§2.2, §4.5) | `WorkCap.continuous_budget` | $X_0=5S/2$ for fused MTTKRP (§IV-E p. 7) | |
| $\lvert V\rvert$ in (1); $\lvert\mathcal D\rvert$ in (9) | work $W$ (`Program.work_of`, `model.py:219-232`) | $\lvert V\rvert$: iteration space size | computed vertices, not all of $V$ |
| statement $St$, function $f$, $A_0,\dots,A_m$ (§3) | `Statement`: `output += left * right` | | |
| SDG $G_S$ (§6) | symbolic dependence graph, `SymbolicGraph` (`src/deinsum/graphs.py:19-48`) | SDG (§IV-C p. 6) | |

**Changes of assumption, stated once.**

1. *Accumulator start.* The paper's CDAG gives the first version of an
   updated element an input vertex: Figure 2's $St_2$ has
   $\lvert\mathrm{Dom}(H)\rvert=\lvert D^i\rvert\lvert D^j\rvert+\lvert D^i\rvert\lvert D^k\rvert+\lvert D^k\rvert\lvert D^j\rvert$
   for $E[i,j]\mathrel{+}=C[i,k]D[k,j]$, the first term being $E$'s entry face
   through Corollary 1. Ours starts at zero without a read (`AGENTS.md`,
   Model and evidence). Note 1 §3 replaces that vertex by an *analytical
   read* at the first update of each output, paid by the final store
   (`papers/notes/gemm.tex:91-101`); note 4, Part B, Lemma 2 makes it the
   creation mark. The same budget results.
2. *Accumulator in place.* The paper's compute move places a new pebble, so an
   update holds the accumulator's two versions beside its operands; our
   update holds three words (`AGENTS.md`, Model and evidence;
   `replay.py:184-197`). This is a difference of one word of capacity at a
   first update, by reading; no count in the notes uses it.
3. *What the budget sums.* The paper's (8) sums the **input** arrays
   (§4.2 p. 5, (8) p. 7); an output enters only when it is also read
   (§3 (7), §4.3, §5.2). Figure 2 gives $St_1$, a pure output,
   $\rho_{St_1}=S-2$ and $Q_{St_1}=MN/(S-2)$, which (8) returns exactly when
   the budget is $(i+1)+(j+1)$, the two inputs alone (5.7). We charge
   every touched output word of the statement (`src/deinsum/bounds.py:361-364`,
   `391-427`), which a final store pays for. For an accumulator the two
   coincide.
4. *Reduction order.* Fixed in both, by the version chain (§5.2 Example 5;
   `replay.py:179-183`). See 2.3.
5. *Recomputation and slow memory.* The paper recomputes any vertex and may
   keep every version in slow memory (2.3). Ours permits named intermediates
   a second pass and keeps one slow slot per address (`replay.py:84-107`,
   `206-222`; note 4, The rule, `papers/notes/recomputation.tex:11-25`).
6. *Accesses.* Ours are coordinate selections with no offsets and one access
   per operand (`model.py:75-114`).

---

## 2. §2.1 Execution model

**2.1 The paper.** Three definitions on p. 2:

- *Program model: CDAG.* $G=(V,E)$, "vertices represent data (either inputs
  or results of computations) and edges represent data dependencies … for
  $u,v\in V$, a directed edge $(u,v)\in E$ signifies that $u$ is required to
  compute $v$." Parents, children, and "vertices with in-degree (out-degree)
  zero are denoted program inputs (program outputs)."
- *Memory model: red-blue pebble game.* A sequential machine, "a fast memory
  of limited size and unlimited slow memory"; $S$ red pebbles for fast
  memory, blue pebbles without limit for slow.
- *Execution model: graph pebbling.* Four moves: "1) placing a red pebble on
  a vertex which has a blue pebble (load), 2) placing a blue pebble on a
  vertex which has a red pebble (store), 3) placing a red pebble on a vertex
  whose parents have red pebbles (compute) 4) removing any pebble from a
  vertex (discard). At the program start, all input vertices have blue
  pebbles placed on them. Execution finishes when all output vertices have
  blue pebbles on them. A sequence of moves leading from the start to the
  end is called a graph pebbling $P$. The number of load and store moves in
  $P$ is called the I/O cost of $P$. The I/O cost $Q$ of a program $G$ is the
  minimum cost among all valid pebbling configurations."

**2.2 In our terms.** A trace is a sequence of moves and updates; replay
executes it, counts reads and writes, tracks the peak and stops at the first
illegality (`GLOSSARY.md`, Replay, Trace, Move, Resident, Peak). The paper's
compute is our update, with two differences: it creates a new vertex (a new
version) where ours overwrites the accumulator's slot, and it carries no
"not computed before" condition. The paper's finish condition is on
out-degree-zero vertices; ours on designated outputs stored at their final
version (`replay.py:237-255`). "Valid" is not defined beyond the moves'
preconditions and $S$.

**2.3 What the paper assumes about reduction order, recomputation and
arithmetic.** The plan's "Not yet specified" asks for lines.

| Question | The paper's lines | Consequence for the contract |
|---|---|---|
| May a reduction's steps arrive in any order? | No line says so, and the construction forbids it. §3 p. 4: "$E=\{(u,v): u=A_j[\phi_{j,k}(\psi)], v=\psi,\psi\in\mathcal D\}$"; §2.1 move 3 needs **all** parents red; §5.2 Example 5 makes each step of $k$ a version, $A_1[i,j,k+1]=f(A_1[i,j,k],\dots)$. | A pebbling is a topological order of a fixed CDAG. SOAP's class keeps every reduction in its stated order as much as our ordered contract does. |
| Reassociation? | Silent. Excluded by construction: a vertex's parents are fixed. | Same as ours (`AGENTS.md`: "without reassociation"). |
| Recomputation? | Allowed, at will, at no I/O. Move 3 has no once-only condition; move 4 removes any pebble, so a computed vertex may be discarded and computed again. §1 p. 1 criticizes methods that "do not capture pebbling motifs such as recomputation"; Figure 2 (p. 3): "Elements of $C$ are recomputed, decreasing the I/O cost!"; §6.1 p. 9: "Note that we allow a vertex recomputation"; §8 p. 11 contrasts IOLB, which "explicitly disallows recomputation". | Any vertex, including a final output's intermediate versions, any number of times. Our default rule permits intermediates only and computes a final output once (`replay.py:84-107`); our strict rule permits none. Both are subclasses. |
| Slow memory | No constraint on how many vertices are blue. | Every version may be stored and reloaded; ours keeps one slot per address. |
| Arithmetic cost | None. Figure 1 (p. 2): "Ignoring compute cost". §3: $f$ is "a constant time computable function". | Only I/O is counted, as here; the internal arithmetic of $f$ is never modelled. |
| Initial values | Input vertices of the CDAG, blue at the start. | Our free zero is not in the paper's CDAG (1, change 1). |
| Capacity during an update | The result takes a pebble beside its parents. | Three words for us, four for the paper at an accumulation (1, change 2). |

So the class the plan names "any order, recomputation free" is, by the paper:
*the fixed CDAG; any topological order; any vertex recomputable; every
version storable; compute free*. It does **not** contain a schedule that
reorders a reduction's steps. The tile of §4.5 is a loop nest whose legality
the paper itself leaves open (5.5), which is a different thing.

A consequence for the plan's decision 2, by reading: a bound proved for
SOAP's class is a bound for every trace of our ordered contract, because each
such trace is a pebbling of the same CDAG, modulo change 1 (the accumulator
words) and change 2 (one word of capacity). The converse fails: a count of
ours bounds SOAP's class only if its proof uses no ordering, which the
handoff says is so for every phase proof. `Scope.covers` is where the package
records that (`bounds.py:59-63`).

---

## 3. §2.2 The X-partition framework

**3.1 The paper (pp. 2–3).**

- *The cut.* "Assume that the optimal pebbling $P_{opt}$ is given. For any
  constant $X>S$ we can partition this sequence of moves into subsequences,
  such that in each subsequence except of the last one, exactly $X-S$
  load/store moves are performed (the last subsequence contains at most $X-S$
  load/store moves). Denote the number of these subsequences as $h$. Then
  observe that $(X-S)(h-1)\le Q\le(X-S)h$."
- *Dominator and minimum sets.* "Given $H\subseteq G$, a dominator set
  $\mathrm{Dom}(H)$ is a set of vertices such that every path from an input to
  any vertex in $H$ must contain at least one vertex in $\mathrm{Dom}(H)$.
  The minimum set $\mathrm{Min}(H)$ is a set of all vertices in $H$ that do
  not have any child in $H$." $\mathrm{Dom}_{\min}(H)$ is a smallest
  dominator set.
- *X-partition.* "a collection of $s$ mutually disjoint subsets $H_i\subseteq
  V$ (referred to as subcomputations) $\mathcal P(X)=\{H_1,\dots,H_s\}$:
  $\forall_{i\ne j}H_i\cap H_j=\emptyset\wedge\cup_iH_i=V$" with two
  properties: no cyclic dependencies between subcomputations
  ($\forall\mathcal H_i\ne\mathcal H_j:(\exists(u_1,v_1)\in E$ s.t.
  $u_1\in H_i\wedge v_1\in H_j)\Rightarrow(\nexists(v_2,u_2)\in E$ s.t.
  $u_2\in H_i\wedge v_2\in H_j)$), and $\forall H\in\mathcal
  P(X),\lvert\mathrm{Dom}_{\min}(H)\rvert\le X$ and $\lvert\mathrm{Min}(H)\rvert\le X$
  (printed "$\mathrm{Min}(H_h)$"). "The authors prove that for any $X>S$,
  the optimal pebbling $P_{opt}$ has an associated $X$-partition
  $\mathcal P_{opt}(X)$ s.t. $\lvert\mathcal P_{opt}(X)\rvert=h$" [16].
- *Intensity.* "(a) $Q$ is lower bounded by the number of subsequences $h$
  …; (b) $h$ is lower bounded by the size of the smallest $X$-partition
  $\lvert\mathcal P_{\min}(X)\rvert$ for any value of $X>S$ [16]; (c)
  $\lvert\mathcal P_{\min}(X)\rvert$ is bounded by the maximum size of a
  single subcomputation $\lvert H_{X,\max}\rvert$ in any valid $X$-partition:
  $\lvert\mathcal P_{\min}(X)\rvert\ge\lvert V\rvert/\lvert H_{X,\max}\rvert$
  [16]; and (d) if … $\chi(X)\equiv\lvert H_{X,\max}\rvert$, then $Q$ is
  bounded by

  $$Q\ \ge\ \lvert V\rvert\frac{X_0-S}{\chi(X_0)},\tag{1}$$

  where $X_0=\arg\min_X\frac{\chi(X)}{X-S}$ (Lemma 2 in [27]). The expression
  $\rho=\frac{\chi(X)}{X-S}$ is called the computational intensity."

**3.2 In our terms.** Fix integers $S$ and $X>S$. Cut any trace before each
$(X-S+1)$st mark, a mark being a load or a store. Every phase but the last
holds exactly $X-S$ marks, so a trace of traffic $Q$ has $(X-S)(h-1)\le Q$.
This is the package's counting phase with stores in place of first creations
(`GLOSSARY.md`, Phase, Mark; `bounds.py:191-194`). Three things the text
leaves implicit:

- *What $X$ bounds.* The vertices a subcomputation can draw on are those red
  at its entry (at most $S$) and those loaded in it (at most $X-S$). So it is
  the **union** of the entry set and the loads that is at most $X$, and an
  input vertex read by $H$ lies in it because no move computes an input. The
  paper's later sentence "by definition of $X$-Partitioning,
  $\lvert\mathrm{Dom}_{\min}(H_{\max}(D))\rvert\le X$" (§4.5) should be read
  with that union. Our form: note 4, Part B, Lemma 1, at most $X$ addresses
  are charged in a phase (`recomputation.tex:150-154`); `GLOSSARY.md`, Entry
  words, Projection budget.
- *The dominator definition is defective as printed.* Read literally, $H$
  itself is a dominator set of $H$ (a path to $v\in H$ contains $v$), so
  $\lvert\mathrm{Dom}_{\min}(H)\rvert\le\lvert H\rvert$ and the condition on
  $\mathcal P(X)$ would say nothing. The argument needs the input vertices
  that feed $H$, which in the pebbling-derived partition are those red at the
  phase's entry; a vertex both red at entry and computed in the phase can be
  dropped from the entry set without cost. Our charged addresses are that
  set, with creations in place of initial values (note 1 §3; note 4, Part B,
  Lemma 2).
- *$\mathrm{Min}(H)$ is not used.* The minimum set is what is red at a
  phase's end, at most $S$; §4 never uses it. Our counts do not need it
  either. The acyclicity property serves only to build a pebbling from a
  partition; a lower bound never needs it.

From $(X-S)(h-1)\le Q$ and $h\ge\lvert V\rvert/\chi(X)$ the exact statement is
$Q\ge(X-S)\bigl(\lvert V\rvert/\chi(X)-1\bigr)$; (1) drops the $-(X-S)$ and
the ceiling. The package keeps both: `PhaseBound.term` $=(X-S)(\lceil
W/c(X)\rceil-1)-A$ (`bounds.py:191-194`; note 4, Part B, the three counts).
Here $\lvert V\rvert$ must be the computed vertices, which (9) writes
$\lvert\mathcal D\rvert$; our $W$. A vertex computed in two subsequences,
which the class allows, is counted in both and only strengthens
$h\ge\lvert V\rvert/\chi(X)$.

Deinsum's restatement of this section (2022, §IV-B, p. 6) prints
$\rho\le\max_{\Psi}((\sum_i\lvert\mathcal A_i(\Psi)\rvert)-S)/\lvert\Psi\rvert$,
the inverse of an intensity under its own definition ("for each loaded
element, no more than $\rho$ new elements can be computed", with
$\rho=\sqrt S/2$ and $Q(\Psi)\ge2X/\sqrt S$ for GEMM on the same page). It is
titled "Intuition behind Lemmas 1-4"; R2 reads which form the pin implements.

---

## 4. §3 The SOAP definition

**4.1 The paper (pp. 3–4).** After Example 1, a 3-point stencil
`A[i,t+1]=(A[i-1,t]+A[i,t]+A[i+1,t])/3+B[i]` under `for t in range(1,T): for
i in range(t,N-t):`, whose four accesses to $A$ "are offset by a constant
stride $[0,1],[-1,0],[0,0],[1,0]$. We denote such access pattern as a
*simple overlap*".

*Why SOAP?* "We use the restriction on the access pattern to precisely count
the number of vertices in $\mathrm{Dom}(H)$. If we allow arbitrary overlap of
array accesses, we need to conservatively assume a maximum possible overlap of
accessed vertices. This reduces the lower bound on $\lvert\mathrm{Dom}(H)\rvert$,
which, in turn, increases the upper bound on $\lvert H\rvert$, providing
less-tight I/O lower bound for a program. This is not a fundamental
limitation of our method. However, it allows a fully automatic derivation of
tight I/O lower bounds for input programs. If the restriction is violated,
additional assumptions on the access overlap are needed (Section 5)."

*SOAP definition.* "A program is a sequence of statements $St_1,\dots,St_k$.
Each such statement $St$ is a constant time computable function $f$ enclosed
in a loop nest":

```
for ψ¹ ∈ 𝒟¹ : … for ψℓ ∈ 𝒟ℓ(ψ¹, …, ψℓ−1) :
    St : A₀[φ₀(ψ)] ← f(A₁[φ₁(ψ)], A₂[φ₂(ψ)], …, Aₘ[φₘ(ψ)])
```

1. $St$ is nested in a loop nest of depth $\ell$.
2. Each loop at level $t$ has iteration variable $\psi^t$ over its domain
   $\mathcal D^t\subset\mathbb N$. "Domain $\mathcal D^t$ may depend on
   iteration variables from outer loops" (written
   $\mathcal D^t(\psi^1,\dots,\psi^{t-1})$).
3. $\psi=[\psi^1,\dots,\psi^\ell]$; the iteration domain $\mathcal D\subset
   \mathbb N^\ell$ is all values $\psi$ takes.
4. $\dim(A_j)$ is the array's dimension.
5. "Elements of $A_j$ are referenced by an *access function vector* $\phi_j$
   which maps $\dim(A_j)$ iteration variables $\psi_j=[\psi_j^1,\dots,\psi_j^{\dim(A_j)}]$
   to a set of $n_j$ elements from $A_j$", $\phi_j=[\phi_{j,1},\dots,\phi_{j,n_j}]$
   with $\phi_{j,k}:\mathcal D_j^1\times\dots\times\mathcal D_j^{\dim(A_j)}\to\mathbb N^{\dim(A_j)}$.
   "Furthermore, all access function components $\phi_{j,k}(\psi_j)$ are
   injective."
6. "All $n_j$ access function vector's components are equal up to a constant
   translation vector": $\phi_{j,k}(\psi)=\phi_{j,1}(\psi)+t_k$, $t_k\in\mathbb N^{\dim(A_j)}$.
   "We call $\phi_j$ the *simple overlap access*."
7. "Arrays $A_1,\dots,A_m$ are disjoint. If the output array $A_0$ is also
   used as an input, that is, $A_0\equiv A_j$, $j\ge1$, then $\phi_0\cup\phi_j$
   is also the simple overlap access."
8. "Each execution of statement $St$ is an evaluation of $f$ for a given value
   of iteration vector $\psi$."

*Vertices as iteration vectors* (p. 4): "every non-input vertex in $G$ is
uniquely associated with an iteration vector $\psi$. Input vertices are
referred to by their access function vectors $u=A_j[\phi_{j,k}(\psi)]$. We
further define CDAG edges as follows: for every value of iteration vector
$\psi$, we add an edge from all accessed elements to the vertex associated
with $\psi$", i.e. $E=\{(u,v):u=A_j[\phi_{j,k}(\psi)],v=\psi,\psi\in\mathcal D\}$.

**4.2 What the definition does not say, and what the proofs use.**

- *Accesses are coordinate selections plus constants.* Property (5) admits
  any injective $\phi_{j,k}$, for example $(i,j)\mapsto(i+j,\,i-j)$. The
  proofs of Lemmas 3 and 4 use more: "all $\phi_k[H_{\rm rec}]$ are Cartesian
  products of iteration variables' ranges $\phi_k[D^1]\times,\dots,\times\phi_k[D^d]$"
  (p. 6) and Observation 1's "$\phi_j[D^i]=\phi_1[D^i]+t_j$" (p. 5). Both hold
  when each component is $\psi_j\mapsto\psi_j+t_k$ after one fixed permutation
  of coordinates. Our `Access` is exactly that class, without the $t_k$
  (`model.py:75-94`). A3 should state the class it proves for, which is this
  one.
- *Offsets are integers.* Property (6) and Definition 3 put $t_k$ in
  $\mathbb N^{\dim(A_j)}$; Example 1 uses $-1$. Read $\mathbb Z$.
- *One output word per point.* Property (5) is stated for $A_0$ too, and
  "every non-input vertex … is uniquely associated with an iteration vector"
  forbids $n_0>1$. Every example has $n_0=1$.
- *Array extents are never stated.* Arrays are "static, disjoint,
  multi-dimensional" (p. 3). Translated accesses are counted as vertices even
  where they leave an array; 5.6 shows where that matters.
- *Typos to not inherit.* Example 3 (p. 5) prints $H=[i=2,j=2]$ for $t=2$,
  swaps the names $\phi_A$ and $\phi_B$ and their types, lists the fourth
  access as $[i-1,t]$ for $[i+1,t]$, prints the access set's fourth element as
  $[2,3]$ for $[3,2]$, and the access subdomain as $\{2,3\}\times\{1,2,3\}$
  for $\{1,2,3\}\times\{2,3\}$. Lemma 1 says "vertices of $S$" for $St$.

**4.3 In our terms.** A SOAP statement is an indexed statement whose
declaration is: the loop nest with its depth-$t$ domain rule; the output
access; a list of input accesses, each a list of components; and $f$, which
the I/O analysis never inspects. The package's `Statement` fixes $m=2$,
$n_j=1$, no offsets, $f=$ multiply–accumulate, a rectangular domain and a
lexicographic reduction (`model.py:97-114`, `129-171`, `264-275`). An
accumulate is the output's own row among the accesses: property (7) and 5.3
. The iteration domain may be triangular or parametric in the
paper; in the package it is a product of extents.

**4.4 "Any program".** Figure 1 (p. 2) labels the steps: "Ignoring compute
cost", "Ignoring loop carried depend.", "overapprox" at "max. subset →
rect. subcomp." and again at "rect. subcomp. → opt. subgraph". §1 (p. 2):
"For programs that do not directly adhere to SOAP, with nontrivial overlaps
and non-injective access functions, we show that under a set of assumptions,
we can construct SOAP 'projections' of those programs … Our method strictly
contains the polyhedral model." §5 (p. 8): "our analysis may go beyond this
constraint if additional assumptions are met." §7 (p. 10), on programs mixing
SOAP and data-dependent kernels: "we find a SOAP representation that bounds
the access sizes from below." So the plan's third fact holds, with two
additions from 4.2: the access class the proofs cover, and the paper's §4.5
relaxations (5.5).

---

## 5. §4 Single-statement theory

Notation (Table 1, p. 4): $\mathcal A=\phi[H]$ the access set; $\hat t^i$ the
access offset set; $\mathrm{Dom}(H)$; $\rho$. The boxed formula
$Q\ge\lvert\mathcal D\rvert\frac{\sum_{j=1}^m\lvert\mathcal A_j(X_0)\rvert-S}{\prod_{t=1}^\ell\lvert D^t(X_0)\rvert}$
is (9).

**5.1 §4.1 Definitions (pp. 4–5).**

- *Definition 1, subcomputation domain.* $D^t\subset\mathcal D^t$ is the set
  of values $\psi^t$ takes during $H$; $D(H)=D^1\times\dots\times D^\ell$ and
  $H\subseteq D(H)\subset\mathbb N^\ell$. Example 2: for Example 1 with
  $t\in\{1,2\}$, $i\in\{1,2\}$, the domain has four points and $H$ at most
  three, since $[2,1]\notin\mathcal D$.
- *Definition 2, access set and access subdomain.* $\mathcal A=\phi[H]=\{A[\phi(\psi)]:\psi\in H\}=\bigcup_{k=1}^n\phi_k[H]$;
  the access subdomain $D(\mathcal A)$ is the minimum bounding box of
  $\mathcal A$.
- *Definition 3, access offset set.* For $\phi=[\phi_1,\dots,\phi_n]$ with
  translations $t_k$, $\hat t^i=\{t_1^i,\dots,t_n^i\}\setminus\{0\}$, "the set
  of all unique non-zero $i$th coordinates among all $n$ translation vectors".
- *Definition 4, rectangular subcomputation.* $H$ is rectangular if $H=D$,
  written $H_{\rm rec}(D)$, of size $\prod_{t=1}^\ell\lvert D^t\rvert$.
- *Observation 1.* For a rectangular subcomputation,
  $\phi_j[D^i]=\phi_1[D^i]+t_j$, hence $\lvert\phi_j[D^i]\rvert=\lvert\phi_1[D^i]\rvert$.
- *Lemma 1 (Lemma 4 in [27]).* For statement $St$, given $D$,
  $\lvert H\rvert\le\prod_{t=1}^\ell\lvert D^t\rvert$. (2)
- *Lemma 2 (Lemma 5 in [27]).* For $\phi=[\phi_1,\dots,\phi_n]$ accessing
  $A$, $\lvert\phi_k[H]\rvert\le\prod_{i=1}^{\dim(\phi_A)}\lvert D^i\rvert$
  (3), the product over the access's iteration variables.

In our terms: $D(H)$ is the box bounding a set of points, Lemma 1 is
$\lvert H\rvert\le\prod_t\lvert\pi_t(H)\rvert$, Lemma 2 is injectivity of an
access on its coordinates. Both hold for any finite set, and both are cases
of note 4's projection inequality (`recomputation.tex:178-188`).

**5.2 §4.2 Bounding SOAP access size (pp. 5–6).** "Since arrays
$A_1,\dots,A_m$ are disjoint, the total number of input vertices is the sum of
their access set sizes: $\lvert\mathrm{Dom}_{\min}(H_{\rm rec})\rvert\ge\sum_{j=1}^m\lvert\mathcal A_j\rvert$."
For one array $A$ with $\dim(A)=d$ and $n$ components: each component needs
$\prod_{t=1}^d\lvert D^t\rvert$ vertices; the sets may overlap; so
$\prod_{t=1}^d\lvert D^t\rvert\le\lvert\mathcal A\rvert\le n\prod_{t=1}^d\lvert D^t\rvert$.

*Lemma 3.* For an input array $A$ with $\dim(A)=d$ accessed by a simple
overlap access $\phi=[\phi_1,\dots,\phi_n]$, during $H_{\rm rec}(D)$

$$\lvert\mathcal A\rvert=\lvert\phi[H_{\rm rec}(D)]\rvert\ \ge\ 2\prod_{i=1}^d\lvert D^i\rvert-\prod_{i=1}^d(\lvert D^i\rvert-\lvert\hat t^i\rvert).\tag{4}$$

*The paper's proof.* Each $\phi_k[H_{\rm rec}]$ is a $d$-dimensional
hyperrectangle $H_k$. "the union of all hyperrectangles 'stretches' at least
$\lvert D^i\rvert+\lvert\hat t^i\rvert$ elements in the $i$th dimension". The
arrangement minimizing the union has "(1) there exist two 'extreme' $H_p,H_q$,
such that $H_q=H_p+v$, … $\lvert v^i\rvert=\lvert\hat t^i\rvert$, (2) all the
remaining $H_k$ … perfectly overlap with the 'extreme' hyperrectangles", and
then

$$\Bigl\lvert\bigcup_{k=1}^n H_k\Bigr\rvert=\lvert H_p\cup H_q\rvert=2\prod_{i=1}^d\lvert D^i\rvert-\prod_{i=1}^d(\lvert D^i\rvert-\lvert\hat t^i\rvert).\tag{5}$$

Figure 3 (p. 6): the union "is minimized when the hyperrectangles are placed
in two antipodal locations of the subcomputation domain".

*In our terms.* $\mathcal A$ is the union of translates of one box of
addresses. Read $r=(\lvert\hat t^1\rvert,\dots,\lvert\hat t^d\rvert)$: the
right side of (4) is $\lvert B\cup(B+r)\rvert$ for the box $B$ of sides
$\lvert D^i\rvert$, since $\lvert B\cap(B+r)\rvert=\prod_i(\lvert D^i\rvert-r^i)$.
The lemma says: $n$ translates of a box occupy at least as much as the box and
one translate by the offset counts.

*Two gaps in the proof, both settled here.*

1. The "two extreme rectangles" need not exist. For translations
   $T=\{(0,0),(1,2),(2,1)\}$ no pair differs by at least $\lvert\hat
   t^i\rvert=2$ in both coordinates, yet the union at $D=(10,10)$ is $139\ge136$.
   **Executed** (11, check A): of 561 translation sets in two dimensions
   without such a pair, none violates (4).
2. (4) is false without a side condition. **Executed**: with
   $D=(2,2,1)$ and $T=\{(-4,3,-4),(-3,-3,1),(-3,-2,-3),(-1,1,-2),(0,0,0),(3,4,0)\}$
   the union has 24 cells and (4) claims 26. Every counterexample found has an
   odd number, three or more, of dimensions with $\lvert\hat t^i\rvert\ge\lvert D^i\rvert$,
   where the second product turns negative.

**Lemma 3′ (our form).** Let $B=\prod_i[0,D^i)\subset\mathbb Z^d$ and $T\subset\mathbb Z^d$
finite with $0\in T$; let $r^i$ be the number of distinct nonzero $i$th
coordinates of $T$. Then $\lvert B+T\rvert\ \ge\ 2\lvert B\rvert-\prod_i(D^i-r^i)^+$,
with $x^+=\max(x,0)$.

*Proof by induction on $d$.* Write $B=B'\times[0,D)$, $D=D^d$. For an integer
$z$ let $T_z=\{t':(t',t_d)\in T,\ z-D<t_d\le z\}$. The slice of $B+T$ at last
coordinate $z$ is $B'+T_z$, so $\lvert B+T\rvert=\sum_z\lvert B'+T_z\rvert$
over the values of $z$ with $T_z\ne\emptyset$, and there are at least $D+r^d$ of
them: a value $v$ of $t_d$ keeps $T_z$ nonempty for the $D$ values
$z=v,\dots,v+D-1$, so if the $r^d+1$ distinct values of $t_d$ fall into $c$ runs,
each broken from the next by a gap of $D$ or more, the $j$th of $m_j$ values
spanning $s_j\ge m_j-1$, the count $N$ is $\sum_j(D+s_j)\ge cD+(r^d+1-c)\ge D+r^d$.
*(Corrected on reading before commit, 2026-12-26: the first draft took $N$ to be
$D+(\max t_d-\min t_d)$, which counts values of $z$ between two runs.)* For a
nonempty finite $S$ let $\rho^i(S)$ be one less than its number of distinct
$i$th coordinates; $\rho^i(T_z)\le r^i$. For $d=1$, $\lvert[0,D)+S\rvert=D+(\max S-\min S)\ge D+\rho(S)$.
For $d>1$ and $r^i<D^i$ for $i<d$, the hypothesis applied to $T_z$, translated
to contain the origin, gives
$\lvert B'+T_z\rvert\ge2\lvert B'\rvert-\prod_{i<d}(D^i-\rho^i(T_z))\ge2\lvert B'\rvert-P'$
with $P'=\prod_{i<d}(D^i-r^i)\le\lvert B'\rvert$. Hence $\lvert B+T\rvert\ge N(2\lvert B'\rvert-P')\ge(D+r^d)(2\lvert B'\rvert-P')\ge2\lvert B\rvert-P'(D-r^d)$,
the last step by $2r^d(\lvert B'\rvert-P')\ge0$.
This covers every $T$ with at most one dimension $i$ having $r^i\ge D^i$,
by reordering coordinates. If at least two dimensions do, $T$ contains two
vectors differing by at least $D^i$ in a coordinate $i$ with $r^i\ge D^i$,
whose translates are disjoint, so $\lvert B+T\rvert\ge2\lvert B\rvert$, which
is the clipped bound. $\square$

So the unclipped (4) holds whenever at most one dimension has
$r^i\ge D^i$, and whenever an even number do, since then its right side is at
most $2\lvert B\rvert$; it can fail only with an odd number of at least
three, and the executed counterexamples are of that kind.

**Executed** (11, check A): no counterexample to Lemma 3′ in 60,000
random pairs in dimensions one to four; none to (4) among those with every
$r^i<D^i$; exhaustive small searches agree.

**5.3 §4.3 Input–output simple overlap (p. 6).** "If one of the input arrays
$A_i$, $i\ge1$, is also the output array $A_0$, then their access function
vectors $\phi_0$ and $\phi_i$ form together a simple overlap access. In such
cases, some vertices accessed by $\phi_i$ during $H_{\rm rec}$ may be computed
and do not need to be loaded."

*Corollary 1.* For $A[\phi_0(\psi)]=f(A[\phi_1(\psi)])$ with $\phi_0\cup\phi_1$
a simple overlap access,

$$\lvert\mathcal A\rvert\ \ge\ \prod_{i=1}^d\lvert D^i\rvert-\prod_{i=1}^d(\lvert D^i\rvert-\lvert\hat t^i\rvert),\tag{6}$$

$\hat t$ the offset set of $\phi_0\cup\phi_1$. *Proof:* at least (4) many
vertices are accessed, at most $\prod\lvert D^i\rvert$ are computed during
$H_{\rm rec}$ (Lemma 2), so their difference "have to be accessed from the
outside of $H_{\rm rec}$".

In our terms: the access set minus the words made inside is a lower bound on
what the phase brings in. The same subtraction serves any number of input
components, since exactly $\phi_0[H_{\rm rec}]$ is computed inside; the
corollary states the case of one. With Lemma 3′ the bound is
$\prod_iD^i-\prod_i(D^i-r^i)^+\ge0$. For GEMM after §5.2's version dimension,
$r=(0,0,1)$: $ijk-ij(k-1)=ij$, the accumulator's entry face. For an
accumulator with no offsets, $r=0$ and (6) gives zero: a version dimension is
what makes the face count.

**5.4 §4.4 Bounding the maximal subcomputation (pp. 6–7).** With
$\delta(H)=\lvert H\rvert/\sum_{j=1}^m\lvert\phi_j[H]\rvert$, "$H_{\max}$
maximizes $\delta$ among all valid $H\in\mathcal P$. … Note that an
$X$-partition derived from the optimal pebbling schedule $P_{opt}$ may not
include $H_{\rm rec}$. However, $\forall X:\chi_{\rm rec}(X)\ge\chi(X)$".

*Lemma 4.* "Given the subcomputation domain $D_0$, $H_{\rm rec}(D_0)$
maximizes $\delta(H)$ for all $H$ s.t. $D(H)=D_0$:
$\forall H:\delta(H)\le\delta(H_{\rm rec})$." (7)

*The paper's proof.* Minimize $\delta^{-1}=\sum_j\delta_j^{-1}$ with
$\delta_j^{-1}=\lvert\phi_j[H]\rvert/\lvert H\rvert$ one access at a time.
Let $\Psi_j\subseteq\{1,\dots,\ell\}$ be the indices of the iteration
variables $\phi_j$ reads and $\Psi'_j$ the rest; $\theta(\psi_j^*,H)$ is the
number of vertices of $H$ whose $\Psi_j$-coordinates equal $\psi_j^*$. Adding
to $H$ vertices that read an already-read $\psi_j^*$ "do[es] not increase the
access set size … However, it increases the size of $H$." So $\delta_j^{-1}$
is least when $\theta(\psi_j^*,H)=\prod_{i\in\Psi'_j}\lvert D^i\rvert$ for
every $\psi_j^*$: the "almost-rectangular" $H$ $=\phi_j[H]\times\prod_{i\in\Psi'_j}D^i$.
Then $\lvert H\rvert=\sum_{\psi_j^*\in\phi_j[H]}\prod_{i\in\Psi'_j}\lvert D^i\rvert$
makes $\delta_j^{-1}=1/\prod_{i\in\Psi'_j}\lvert D^i\rvert$, "constant
w.r.t., the size of the access set", so $\phi_j[H]$ may grow to the whole box
(Figure 4, p. 7).

*In our terms.* For a fixed bounding box, no set of points gets more work per
accessed input word than the box. Three things the proof presumes:

1. *The box lies in the iteration domain.* "Computes all vertices spanned by
   the access set … and all elements in the Cartesian product of 'free'
   iteration domains" needs every point of $D(H)$ to be a point of the
   program. With $\mathcal D^t(\psi^1,\dots,\psi^{t-1})$ that fails: for LU's
   $k<i,j$, $H=\{(0,5,1),(2,5,5)\}$ has $D(H)=\{0,2\}\times\{5\}\times\{1,5\}$,
   whose point $(2,5,1)$ is not in $\mathcal D$; its access sets have sizes
   $2,2,2$ where the box formulas give $2,2,4$. The per-access claim of the
   proof is false there. The summed claim survived every subset enumerated
   (**executed**, 11, check B).
2. *One access per component.* With offsets, $\lvert\phi_j[H]\rvert$ is a
   union of translates and $\delta_j^{-1}$ is not minimized by extending to
   the box point by point. The final inequality held on every subset of the
   unclipped stencil enumerated (**executed**), but no proof is in the paper.
3. *From (7) to (8).* (7) gives $\lvert H\rvert\le\delta_{\rm rec}(D(H))\cdot\sum_j\lvert\phi_j[H]\rvert$.
   To reach $\chi(X)$ one needs $\delta_{\rm rec}(D)\,X\le\chi(X)$, which the
   scaling argument gives only when the box formulas at $D$ sum to at most
   $X$; for a sparse $H$ in a large box the paper has no argument. Without
   offsets our cover inequality supplies the missing step for every set
   (7.1).

**5.5 §4.5 I/O lower bounds and optimal tiling (p. 7).** "by Lemma 4,
$\lvert\mathrm{Dom}_{\min}(H_{\max}(D))\rvert\ge\sum_{j=1}^m\bigl(2\prod_{i=1}^{\dim(A_j)}\lvert D^i_j\rvert-\prod_{i=1}^{\dim(A_j)}(\lvert D^i_j\rvert-\lvert\hat t^i_j\rvert)\bigr)$.
On the other hand, by definition of $X$-Partitioning,
$\lvert\mathrm{Dom}_{\min}(H_{\max}(D))\rvert\le X$. Combining these
inequalities, we solve for all $\lvert D^t\rvert$ as functions of $X$ by
formulating it as the optimization problem (see Section 3.2 in [27])":

$$\max\ \prod_{t=1}^{\ell}\lvert D^t\rvert\quad\text{s.t.}\quad\sum_{j=1}^{m}\lvert\mathcal A_j\rvert\le X,\qquad\forall\,1\le t\le\ell:\ \lvert D^t\rvert\ge1.\tag{8}$$

"Solving the above optimization problem yields $\chi(X)=\lvert H_{\max}(D)\rvert$.
Since Lemma 4 gives a valid upper bound on computational intensity for any
value of $X$, we seek to find the tightest (lowest) upper bound. One can
obtain $X_0=\arg\min_X\frac{\chi(X)}{X-S}$, since $\chi(X)$ is
differentiable. Finally, combining Lemma 3, inequality 1, and the
optimization problem 8":

$$Q\ \ge\ \lvert\mathcal D\rvert\,\frac{\sum_{j=1}^{m}\lvert\mathcal A_j(X_0)\rvert-S}{\prod_{t=1}^{\ell}\lvert D^t(X_0)\rvert},\tag{9}$$

"$\lvert\mathcal A_j(X_0)\rvert$ … the access set sizes obtained from Lemma 3
for the optimal value of $\lvert D^i\rvert$". "Substituting $X_0$ back to
$\lvert D^t\rvert(X)$ has a direct interpretation: they constitute optimal
loop tilings for the maximal subcomputation. Note that such tiling might be
invalid due to problem relaxations: e.g., we ignore loop-carried dependencies
and we solve optimization problem 8 over real numbers, relaxing the integer
constraint on $\lvert D^t\rvert$ set sizes. However, this result can serve as
a powerful guideline in code generation. Furthermore, if derived tiling sizes
generate a valid code, it is provably I/O optimal."

*Read exactly.*

- (8) is over the reals, with $\lvert D^t\rvert\ge1$ and **no upper bound**.
  No extent enters. The same relaxation is ours (`WorkCap` is $CX^\alpha$
  uncapped; note 4, Part A).
- (8) sums $j=1,\dots,m$: inputs, with the accumulator through Corollary 1
  (1, change 3).
- (9) is (1) with $\lvert V\rvert=\lvert\mathcal D\rvert$ and the constraint
  tight, so $\sum_j\lvert\mathcal A_j(X_0)\rvert=X_0$. The exact form is
  $Q\ge(X-S)\bigl(\lceil\lvert\mathcal D\rvert/\chi(X)\rceil-1\bigr)$ at
  every $X>S$, maximized over $X$.
- The chain as printed, "$\lvert\mathrm{Dom}_{\min}(H_{\max}(D))\rvert\ge$ (box
  formulas at $D$)", is false for a non-rectangular $H_{\max}$ (5.4, item
  1). The true chain is $\lvert H\rvert\le\delta_{\rm rec}(D(H))\cdot\sum_j\lvert\phi_j[H]\rvert\le\delta_{\rm rec}(D(H))\cdot X$,
  then 5.4 item 3.
- *Why the tile "might be invalid".* (i) Loop-carried dependencies: the
  nest's loops are tiled as if independent. For a stencil in time the tile
  cannot span time levels arbitrarily; §7 (p. 10) says of `adi`: "due to
  dependency chains incurred by alternating directions, such tiling may
  violate loop-carried dependency constraints, which our algorithm relaxs".
  For an accumulator, tiling the reduction axis reorders its chain, which
  the CDAG of §2.1 forbids as much as our replay does. (ii) Real sizes.
  Nothing is said of a third gap, $X_0>S$: the tile's words need not coexist
  (note 1 §3, last paragraph of "Intensity and choice of $X$"); note 3 p. 3:
  "Tile feasibility at capacity $S$ requires a separate schedule." The
  paper's claim of optimality is conditional: "if derived tiling sizes
  generate a valid code".

**5.6 Where (4) counts vertices the program does not have.** Lemma 3 and
Corollary 1 count every translated access of the box as a distinct vertex.
For the in-place 3-point stencil on $i\in[1,N-1)$, a tile spanning the whole
width reads $A[0,t]$ and $A[N-1,t]$ at every level $t$ of the tile: one word
each in the program, $2(b-1)$ vertices in the formula, where $b$ is the
tile's time extent. The full-width strip then needs its entry face and $B$
only, $2a+2$ addresses for any $b$, and no finite $\chi$ bounds it, while
(8) says $2a+2b-2\le X$.

A schedule shows the consequence, by arithmetic: $N=5$ (three updated
sites), $T$ steps, $S=10$. Load $A$ and $B$ (eight words), run every step in
place, store $A$: $Q=13$ for every $T$. (8) gives $\chi(X)=((X+2)/4)^2$,
$X_0=2S+2=22$, $\rho=(S+2)/4=3$, and (9) reads $Q\ge3T/\rho=T$, which
exceeds 13 from $T=14$. The exact form, maximized over $X$, exceeds it from
$T=16$, at $X=17$.

**Executed** (11, check B): on an $8\times8$ grid with accesses clipped to
the array, 461 of 5,000 random subsets have more points than the cap at their
true budget; the full-width strip of a $5\times5$ grid does 25 updates on 10
addresses where the cap at 10 is 9. Unclipped, no subset fails.

The formulas hold where every translated access names a vertex defined
separately: interior tiles, a boundary refreshed each step, or Example 1's
own domain `range(t,N-t)`, whose boundary moves inward one site per step so
that each lateral value is a version an earlier point produced. Example 1 is
consistent; the fixed-boundary stencil is not covered. Extent caps and this
are one question for A4: a side equal to the extent removes a lateral face.

**5.7 Closed forms the paper gives.** Figure 2 (p. 3) is its only worked
instance of (8) and (9). It prints $\mathrm{Dom}(H)$ for $St_2$ only; the
$St_1$ entry in that column is the budget that makes (8) return the figure's
$\rho$ and $Q$, and the $\chi$ and $X_0$ columns are algebra from the two:

| Statement | $\lvert\mathrm{Dom}(H)\rvert$ | $\chi(X)$ | $X_0$ | $\rho$ | $Q$ (the figure) |
|---|---|---|---|---|---|
| $St_1$: $C[i,j]=(A[i]+A[i+1])(B[j]+B[j+1])$, loops $N,M$ | $C$ not summed; $A$: $i+1$, $B$: $j+1$ (inferred) | $((X-2)/4)^2$ | $2S-2$ | $S-2$ | $MN/(S-2)$ |
| $St_2$: $E[i,j]\mathrel{+}=C[i,k]D[k,j]$, loops $N,K,M$ | $\lvert D^i\rvert\lvert D^j\rvert+\lvert D^i\rvert\lvert D^k\rvert+\lvert D^k\rvert\lvert D^j\rvert$ (printed) | $(X/3)^{3/2}$ | $3S$ | $\sqrt S/2$ | $2MNK/\sqrt S$ |

At $S=8$ and $64$ the $St_1$ row returns the figure's $6$ and $62$ **(executed**,
11, check C**)**. For a shifted monomial $\chi=C(X+c)^\alpha$ the budget is
$X_0=(\alpha S+c)/(\alpha-1)$, which gives $2S-2$ for $St_1$ and $2S+2$ for
the stencil. Table 2 (p. 10) lists "leading-order terms … for brevity"; with
$\rho=\sqrt S/2$ and $j=1,\dots,m$ the inputs and the accumulator it
reproduces `gemm` $2N^3/\sqrt S$, `2mm` $4N^3/\sqrt S$, `3mm` $6N^3/\sqrt S$,
`syrk` $MN^2/\sqrt S$, `symm` $2M^2N/\sqrt S$, `trmm` $M^2N/\sqrt S$,
`lu` $2N^3/(3\sqrt S)$ ($\lvert\mathcal D\rvert=\sum_k(N-1-k)^2\approx N^3/3$)
and `cholesky` $N^3/(3\sqrt S)$ ($\lvert\mathcal D\rvert\approx N^3/6$), by
arithmetic. It does not reproduce the stencil rows: a time-stepping stencil
on two arrays has no bound from §4 alone, since nothing limits the time
extent of a box (by reading). The direct convolution's $\rho_{\min}=\sqrt S/2$
follows from case (1) of Example 6 **(executed**, 11, check D**)**; its
$\rho_{\max}=S/2$ does not follow from the paper's stated bound (2), which
gives $X^2/9$ and $4S/9$.

---

## 6. §5 Projections

The section's premise (p. 8): "one input array may be accessed by different
access function vector components, only if they form the simple overlap
access … However, our analysis may go beyond this constraint if additional
assumptions are met."

**6.1 Non-overlapping access sets (§5.1).** *Rule.* "Given input array $A$
and its access function components $\phi(\psi)=[\phi_1(\psi_1),\dots,\phi_n(\psi_n)]$,
if all access sets are disjoint, that is: $\forall_{i\ne j}\phi_i[\mathcal D]\cap\phi_j[\mathcal D]=\emptyset$,
then we represent it as $n$ disjoint input arrays $A_i$ accessed by single
corresponding access function component $\phi_i(\psi_i)$."

*Example 4, LU.* `for k in range(N): for i in range(k+1,N): for j in range(k+1,N): A[i,j] = A[i,j] - A[i,k]*A[k,j]`.
"The analysis of iteration variables' domains … shows that for fixed value of
$k_0$, there are no two iteration vectors $\psi_1=[k_0,i_1,j_1]$ and
$\psi_2=[k_0,i_2,j_2]$ such that $[i_1,k_0]=[k_0,j_2]\vee[i_1,j_1]=[k_0,j_2]\vee[i_1,j_1]=[i_1,k_0]$,
therefore, their access sets are disjoint. Furthermore, for $k_0$, all
elements from $A$ in range $[(k_0,N),(k_0,N)]$ are updated. Therefore, all
accesses of form $[i_1,k_1]=[k_2,j_2]$ access different vertices. We model
this as a SOAP statement with three disjoint arrays: $St_2: A_1[i,j]=f(A_1[i,j],A_2[i,k],A_3[k,j])$."

*Premise, in our terms.* The three access maps have pairwise disjoint images
on the **whole** iteration domain, as sets of elements. For LU this uses the
triangular bounds: $[i,k]$ with $i>k$ and $[k,j]$ with $j>k$ can agree only
at one $k$, which the first clause excludes; $A[i,k]$ is read in its final
version because later steps $k'>k$ do not write $(i,k)$. The transformation
relabels elements; the CDAG is unchanged. It is checkable on a declaration
by an integer feasibility test per pair of components over $\mathcal D$, or
by enumeration at small extents. What the package has is the rule's
negation: when two reads of one tensor may overlap, charge the union of their
addresses (`tensor_weights`, `src/deinsum/covers.py:219-234`; note 5, Charge
by tensor). A5 needs the disjointness test and the split.

**6.2 Equivalent input–output accesses (§5.2).** *Rule.* "If array $A$ is
updated by statement $St$ — i.e., it is both input and output — then we
require that the output access function $\phi_0$ is different than the input
access function $\phi_i$. If the input program does not meet this
requirement, we can add additional 'version dimension' to access functions
that is offset by a constant between input and output accesses."

*Example 5.* For Example 4's $A_1$, "$\phi_0=\phi_1=[i,j]$. We can associate
a unique version (and therefore, a vertex) of each element of $A$ with a
corresponding iteration of the $k$ loop. We add the version dimension
associated with $k$ and offset it by constant 1 between input and output:
$St_3:A_1[i,j,k+1]=f(A_1[i,j,k],A_2[i,k],A_3[k,j])$."

*Premise.* Each element is updated exactly once per iteration of the outer
reduction loop, so that version $k$ is the result of iteration $k$ and the
operand of iteration $k+1$. With the version dimension $\dim(A_1)$ grows by
one and (6) gives $\prod\lvert D^i\rvert-\prod(\lvert D^i\rvert-\lvert\hat t^i\rvert)$
with $\hat t$ nonzero only in the new dimension, that is $ijk-ij(k-1)=ij$.
Without it, $\phi_0=\phi_1$ makes (6) zero. In our terms the accumulator's
entry face is the output's free-axes projection, and the package charges it
as the output row of the cover (7.1). A5 needs the check that the array is
updated once per outer iteration; the transformation itself is ours already.

**6.3 Non-injective access functions (§5.3).** *Rule.* "Given input array
$A$ and its access function vector $\phi$, we require that $\forall\psi_i\ne\psi_j:A[\phi(\psi_i)]\ne A[\phi(\psi_j)]$.
If this is not the case, then we seek to bound the size of such overlap, that
is, given subcomputation domain $D(H)$, how many different iteration vectors
$\psi_j$ map to the same array element … If one array dimension is accessed
by a function of multiple iteration variables $g(\phi^1,\dots,\phi^k)$ and
$g$ is linear w.r.t. all $\phi^i$, the number of different values $g$ takes
in $D(H)$ is bounded by $\max_{i=1,\dots,k}\{\lvert D^i\rvert\}\le\lvert g[H]\rvert\le\prod_{i=1}^k\lvert D^i\rvert$,
for $D^i\ne\{0\}$."

*Example 6, direct convolution.* $St:Out[k,h,w,b]\mathrel{+}=Image[r+\sigma_ww,s+\sigma_hh,c,b]\times Filter[k,r,s]$,
loops $b,c,k,w,h,r,s$. "$\phi=[r+\sigma_ww,s+\sigma_hh,c,b]$ may not be
injective. Yet, observe that: (1) $\sigma_w\ge\lvert D^r\rvert\wedge\sigma_h\ge\lvert D^s\rvert\Rightarrow\phi$
is injective $\Rightarrow\lvert\phi[H_{\max}]\rvert\ge\lvert D^r\rvert\cdot\lvert D^w\rvert\cdot\lvert D^s\rvert\cdot\lvert D^h\rvert\cdot\lvert D^c\rvert\cdot\lvert D^b\rvert$;
(2) $\sigma_w=1\wedge\sigma_h=1\Rightarrow\lvert\phi[H_{\max}]\rvert\ge\max(\lvert D^r\rvert,\lvert D_w\rvert)\cdot\max(\lvert D^s\rvert,\lvert D^h\rvert)\cdot\lvert D^c\rvert\cdot\lvert D^b\rvert$.
Our analysis provides a conditional computational intensity: $\rho_{\min}=\sqrt S/2$
in case (1) and $\rho_{\max}=S/2$ in case (2). Observe that case (2) yields
the maximum non-injective overlap … For any other values of $\sigma_w$ and
$\sigma_h$, we have $\rho_{\min}\le\rho\le\rho_{\max}$."

*Premise, in our terms.* The access is a linear function of several axes;
replace its image size in (8) by a lower bound on the number of values that
function takes. "Conditional" because the intensity depends on the stride:
the bound on traffic is $Q\ge\lvert\mathcal D\rvert/\rho$ for the program's
own $\rho$, and only $\lvert\mathcal D\rvert/\rho_{\max}$ holds without
knowing the stride. Case (1) is SOAP with a permuted access: three
projections of equal degree, $(X/3)^{3/2}$ and $\sqrt S/2$ **(executed**, 11,
check D**)**.
Case (2) under the paper's bound: the constraint is $\max(r,w)\max(s,h)cb+krs+khwb\le X$
for the work $khwbrs$; at $r=w$, $s=h$, $k=b=c=1$ it reads $3rs\le X$ with
work $(rs)^2$, so $\chi=X^2/9$, $\alpha=2$, $X_0=2S$ and $\rho=4S/9$; the
random search approaches $1/9$ from below **(executed)**. The printed
$\rho_{\max}=S/2$ needs $\chi=X^2/8$; no reading of the stated bound gives it. Table 2's direct
convolution $2C_{in}C_{out}H_{out}NW_{out}W_{ker}H_{ker}/\sqrt S$ is
$\lvert\mathcal D\rvert/\rho_{\min}$, case (1).

---

## 7. Where our inequality meets problem (8)

The plan's sentence has three clauses. Each is stated, then proved or
refuted.

**7.1 Clause 1: "It coincides with the paper's problem (8) wherever each
access is a projection with no offsets."** True as a statement about the two
optimization problems, with three qualifications; false as a statement about
the package's linear program without the second.

*Side by side.*

- SOAP (8), p. 7: $\max\prod_{t=1}^{\ell}\lvert D^t\rvert$ s.t.
  $\sum_{j=1}^{m}\lvert\mathcal A_j\rvert\le X$, $\lvert D^t\rvert\ge1$, over
  the reals; $\lvert\mathcal A_j\rvert$ from (4) or (6).
- Note 4, Part A (`recomputation.tex:31-37`): a tile of lengths $v_a\ge1$
  has work $H(v)=\prod_av_a^{h_a}$, access sizes
  $y_m=\prod_av_a^{E_{ma}}$ and a budget $\sum_my_m\le X$. This is "the
  optimization that upstream's `SoapStatement.solve` poses to its solver as
  the request `"<Dom>;<H>"`".
- Note 4, Theorem 1 (`:42-52`): for every cover $w$ and every tile within
  budget $X$, $H(v)\le\chi_w(X)=\prod_m(w_mX/\alpha)^{w_m}$, $\alpha=\sum_mw_m$.
- Note 4, Theorem 2 (`:62-68`): if lengths $\ge1$ solve $y_m=w_mX/\alpha$
  for every $m$ with $w_m>0$, they attain $\chi_w(X)=CX^\alpha$; otherwise
  "the maximum over lengths $\ge1$ is smaller than the cap".
- Note 5, Part A (`certified-covers.tex:52-80`): the cover problem $(P)$
  $\min\sum_mw_m$ s.t. $E^{\top}w\ge h$, $w\ge0$, its dual $(D)$
  $\max\sum_\beta h_\beta e_\beta$ s.t. $Ee\le\mathbf 1$, $e\ge0$, and
  Lemma 1: a pair with $\sum_mw_m=h^{\top}e$ certifies both optima.

*Proof of the coincidence.* Take a statement whose accesses are coordinate
projections without offsets, and let the access set be the inputs and, for
an accumulator, its free-axes projection. By Lemma 2 and Observation 1 a
single component without offset has $\lvert\mathcal A_j\rvert=\prod_{t\in\Psi_j}\lvert D^t\rvert$,
so SOAP's constraint is note 4's $\sum_my_m\le X$ and its objective is
$H(v)$, with $\lvert D^t\rvert$ for $v_a$. Both are over the reals with lower
bound one (§4.5 "over real numbers"; note 4, Part A). So (8)'s optimal value
$\chi(X)$ is at most $\chi_w(X)$ for every cover by Theorem 1, and equal to
$\chi_w(X)$ for a cover whose tile exists by Theorem 2. The dual $(D)$ is the
form of (8) in powers of $X$: it yields the exponent $\alpha$ exactly, and
the constant follows from the weights. $\square$

*Qualification 1: equality needs attainment.* Where Theorem 2's tile does not
exist the cap exceeds (8)'s optimum. Note 4's example (`:70-74`): for
$ij+i+j\le X$ the cover $(1,0,0)$ has cap $X$, and at $X=8$ the true maximum
is four. Note 5's four-term cycle (`:104-127`): two optimal covers of weight
two, caps $X^2/4$ and $X^2/16$, and (8)'s optimum is $X^2/16$. So "coincides"
means: same problem; the package's cap is (8)'s optimum exactly under
Theorem 2's conditions, otherwise an upper bound on it that still bounds the
work of any set. `tile_constants` returns `None` where no equality tile is
certified (`covers.py:337-375`).

*Qualification 2: the access sets differ for a reduction-free output.* SOAP
sums inputs (§1, change 3); the package's incidence has one row per access
including the output (`model.py:369-381`), and `optimal_cover` returns the
least-weight cover over those rows (`covers.py:475-503`). For MTTKRP's
$x[j,k,l]=v[j,l]w[k,l]$ the output is a full projection, so the cover
$(0,0,1)$ of weight one is optimal and `analyze_io(mttkrp(8,8,8,8),
64).soap_reference` reports intensity $[1.0,1.0]$, no budget, branch
`constant_intensity` **(executed**, 11, check E**)**. SOAP's (8) over the inputs $jl+kl\le X$
gives $(X/2)^2$, $\alpha=2$, $\rho=S$, which is the pin's recorded reply
(`repro/upstream-soap/observed/mttkrp-open/summary.md:16`:
`j*l + k*l`, `j*k*l`, `Ss`) and note 4's own row for that request
(`recomputation.tex:122`). To coincide with (8), the linear program must be
posed over inputs and the accumulator face; leaving the output row in does
not let the solver put weight zero on it, since a full projection is the
cheapest cover. `cover_counts` for such a statement also carries artificial
charges and the scope `made_once` (`bounds.py:361-364`) although no budget
need charge the intermediate's addresses; under SOAP's accounting that count
would need no premise (**executed**: `cover_counts(mttkrp(8,8,8,8), "x", 8)`
returns scope `made_once=('x',)`, artificial 512, under the cover that
charges $x$ alone).

*Qualification 3: for arbitrary sets the route differs.* SOAP reaches a
non-rectangular $H$ through Lemma 4 (5.4). The package reaches it directly:
note 4, Part B, Lemma 3 (`recomputation.tex:178-188`), for any finite set $D$
and coordinate maps $\pi_m$, $\lvert D\rvert\le\prod_m\lvert\pi_m(D)\rvert^{w_m}$
under a cover, by the entropy argument of note 3 p. 3 (`mttkrp.tex:201-208`);
`WorkCap`'s docstring says so (`covers.py:40-43`). `papers/notes/product_projections.py:138-165`
checks it on every subset of a tiny consumer under two covers. So for
projection accesses the package's inequality is the stronger statement: it
bounds every set, where the paper's proof of the passage to sets has the
gaps of 5.4.

**7.2 Clause 2: "it says nothing about stencil offsets."** True.

The package's incidence is Boolean: $E_{ma}=1$ when access $m$ depends on
axis $a$ (`model.py:369-381`); an access size is $y_m=\prod_av_a^{E_{ma}}$
(note 4, Part A) and Lemma 3's maps are "maps of its coordinates". An access
with $n$ components has an image that is a union of translates, which $E$
cannot express. Two ways of forcing it fail in opposite directions:

- *Charging each component as an access* makes the budget
  $\sum_k\lvert\phi_k[H]\rvert$, which exceeds the union and is not bounded
  by $X$: unsound.
- *Keeping one component* is sound, since the union contains it, and gives
  the offset-free problem. For the in-place stencil of Example 1 that
  problem has the cover $\{A[i,t]\}$ alone of weight one on both axes: work
  grows like the budget and the time extent is unbounded, where (4) and (6)
  give $2a+2b-2\le X$ and $\chi=((X+2)/4)^2$. The offsets are exactly what
  bounds the time extent: $A[i,t+1]$ against $A[i,t]$ is the loop-carried
  dependence, counted as the entry face.

So the package can neither state (4) nor gain from it. A4 needs Lemma 3′
for boxes and a passage to sets (5.4 item 2, open).

**7.3 Clause 3: "the paper's exact finite expressions say nothing about
arbitrary sets."** True of the expressions, with one correction.

Lemma 3, Corollary 1 and (8) are statements about $H_{\rm rec}(D)$
(Definition 4: "$H$ is called rectangular if $H=D$"). The only passage to a
general $H$ is Lemma 4, and §4.5 applies the box formulas at $D(H_{\max})$ to
$\mathrm{Dom}_{\min}(H_{\max})$ as if $H_{\max}$ were rectangular (5.5). The
correction: the paper does have a statement about arbitrary sets, (7); what
it lacks is a proof covering a non-rectangular iteration domain or offsets,
and a proof of the step from (7) to (8). For the package's statement model
(no offsets, rectangular domain) the cover inequality closes both.

---

## 8. Inputs for A3, A4 and A5

**8.1 A3, the statement model.** What a declaration must carry for §§3–5 to
apply, with the package's present form:

| SOAP needs | Package today | A3 |
|---|---|---|
| loop depth $\ell$; $\psi^1,\dots,\psi^\ell$; $\mathcal D^t$ possibly a function of outer variables ((1)–(3)) | `Program.extents`, rectangular; `Program.axes[name]` (`model.py:148-153`) | a domain rule per axis: an extent, or a bound in the outer variables (triangular, parametric) |
| arrays $A_0,\dots,A_m$, $\dim(A_j)$ ((4)) | shape from the extents of the access's axes (`model.py:161-164`) | shapes stated once; translated accesses may leave them |
| $\phi_j=[\phi_{j,1},\dots,\phi_{j,n_j}]$, each component injective and $\psi_j+t_k$ after a fixed permutation ((5)–(6); 4.2) | `Access(name, axes)`: a coordinate selection (`model.py:75-94`) | a list of components per array, each `Access` plus an integer offset vector; declare the class proved for |
| disjoint input arrays; output may be an input with $\phi_0\cup\phi_j$ simple overlap ((7)) | the output's name may recur among the accesses; shape agreement enforced (`model.py:157-164`) | keep; add the check for the paper's §5.2 premise |
| $f$ n-ary, constant time ((8)) | `output += left * right` (`model.py:97-114`) | a list of operands; $f$ not inspected |
| one vertex per point; edges from all accessed elements (p. 4) | `sources`: final version of a produced operand, previous step of the accumulator, free zero at step zero (`model.py:356-361`) | same with several operands; which version of an array a read names |
| reduction order: the version chain (the paper's §5.2) | `Statement.reduction`, `reduction_step`, `loop_order` (`model.py:337-347`, `264-275`) | keep; the ordered replay checks it |
| work $\lvert\mathcal D\rvert$ | `work_of` (`model.py:219-232`) | a count for a non-rectangular domain |
| the update's words must fit ((2.1) move 3) | `Infeasible`, `update_with_most_words` (`model.py:401-426`) | over all components |

Two conventions to settle in A3's spec because the paper does not: whether
an access translated outside its array names a vertex (5.6), and the
accumulator's start (1, change 1).

**8.2 A4, the single-statement solver.** What it must produce, and what the
paper supplies.

- *Problem.* (8) over the reals: maximize $\prod_tv_t$ subject to
  $\sum_{j\in\text{inputs}}\mathcal A_j(v)\le X$ and $v_t\ge1$, where
  $\mathcal A_j(v)$ is $\prod_{t\in\Psi_j}v_t$ for a projection without
  offsets, $2\prod_tv_t-\prod_t(v_t-r^t_j)^+$ by Lemma 3′ with offsets, and
  that minus $\prod_tv_t$ for an accumulator. Exclude a reduction-free
  output (7.1, qualification 2).
- *Closed forms.* $\chi=CX^\alpha$ for monomial constraints with the cover's
  tile attained: GEMM, every GEMM-like row of Table 2, convolution case (1).
  $C(X+c)^\alpha$ for one offset term: $St_1$, the in-place stencil. The
  budget is $\alpha S/(\alpha-1)$ in the first case (note 4, The budget;
  `covers.py:84-95`) and $(\alpha S+c)/(\alpha-1)$ in the second. Beyond
  these the paper refers to [27, §3.2]; the pin solves the KKT conditions
  symbolically (note 4, The multiplier is a cover, `recomputation.tex:76-84`).
  A KKT point is an interior optimum with a tight budget; the linear program
  also settles a zero weight and a side pinned at one.
- *Certified check.* A proposed pair $(w,e)$ is checked exactly by
  `Cover.certify` (`covers.py:286-334`; note 5, Lemma 1); the cap's floor is
  exact (`covers.py:76-82`). For non-monomial constraints there is no pair
  to check; a certified enclosure of $\chi$ at rational budgets exists
  (`covers.py:103-141`) for monomials only.
- *Extent caps.* Not in the paper. (8) has $v_t\ge1$ only, and without
  $v_t\le N_t$ a statement whose data fits fast memory still gets a stencil
  bound it violates (5.6). A4 must add the caps, which makes $\chi$ a capped
  monomial with no closed form in general, and must say what a side equal to
  the extent does to the offset terms.
- *Integrality.* The paper relaxes it and says so (§4.5). The package floors
  the cap and searches integer budgets to a certified stop (`bounds.py:267-297`;
  note 5, Part B). The integer maximum over boxes is below the floored real
  optimum at small budgets: for GEMM at $X=10$ the best integer box does four
  updates and $\lfloor(X/3)^{3/2}\rfloor$ is six **(executed**, 11, check
  B's first run**)**, so the package's number is the right one to compare
  with work.
- *Non-monomial data.* Offsets through Lemma 3′; boundary by 5.6's
  convention; non-injective accesses through 6.3. For each, the intensity is
  a statement about the box, and the passage to a counting phase needs Lemma
  4 in a form nobody has proved for that case (5.4). The executed evidence
  is that the final inequality holds.
- *Controls.* GEMM reproduces $2N^3/\sqrt S$ exactly (note 1 §3; Figure 2's
  $St_2$). A stencil reproduces Table 2 only after the time axis is bounded
  (5.7) and under 5.6's convention. LU reproduces $2N^3/(3\sqrt S)$ with
  the paper's §5.1 split and §5.2 version, by arithmetic.

**8.3 A5, the three projections as checkable transformations.**

| Rule | Check on the declaration | Transformation | Effect on the bound |
|---|---|---|---|
| §5.1 disjoint access sets | for every pair of components of one array and all $\psi,\psi'\in\mathcal D$: $\phi_i(\psi)\ne\phi_j(\psi')$ | one array per component, each with one component | removes the offsets; (4) is no longer needed for that array |
| §5.2 version dimension | the array is both read and written, $\phi_0=\phi_i$, and each element is updated once per iteration of the outer reduction loop | add an axis for that loop, offset by one between the read and the write | (6) becomes the output's free-axes projection |
| §5.3 non-injective access | an array dimension is a linear function of several axes | replace its image size in (8) by a lower bound on the function's range | a conditional intensity; the unconditional bound uses $\rho_{\max}$ |

Each check is decidable for affine accesses over a polyhedral domain, its
failure being an integer feasibility question, or by enumeration at small
extents. The third rule's bound
$\max_i\lvert D^i\rvert$ is loose against the function's true range
($r+w-1$ for $r+w$); A5 should decide which it certifies, since the two give
different constants (6.3). The package's union charge is the complementary
device for overlapping reads (`covers.py:219-234`), not a projection.

---

## 9. The closing table

"Has it": the package states and proves the item. "Stronger", "weaker": the
package's form implies, or is implied by, the paper's for the same program.
Contract: *ordered* for traces legal under the strict rule; *both rules* for
every legal trace of the package; *SOAP's class* where the item is a
statement about all pebblings of the fixed CDAG; *all* for every contract.

| Paper's item | Package | Where | Contract |
|---|---|---|---|
| §2.1 CDAG, one vertex per version | has it | `sources` (`model.py:356-361`); `GLOSSARY.md`, Scalar computational DAG, Value version | all |
| §2.1 four moves, $S$ pebbles | has a stricter replay | `replay.py:151-234` | both rules |
| §2.1 the class: any vertex recomputable, any version stored | lacks it | `resolve_rule` permits intermediates only (`replay.py:84-107`) | — |
| §2.1 $Q$ = minimum over valid pebblings | has it as $Q_{\min}(S)$, computed only by the tiny strict search | `GLOSSARY.md`, Minimum traffic; `src/deinsum/exact.py` | ordered |
| §2.2 the cut, $(X-S)(h-1)\le Q$ | stronger: keeps $-(X-S)$ and the ceiling, subtracts artificial charges, takes the compulsory floor | `PhaseBound.term` (`bounds.py:191-194`), `phase_bound` (`:197-281`); note 4, Part B | both rules, by scope |
| §2.2 dominator and minimum sets | lacks the definitions; has their phase form: at most $X$ charged addresses, and which | note 4, Part B, Lemmas 1–2 (`recomputation.tex:150-176`) | both rules |
| §2.2 $X$-partition, $\lvert\mathcal P_{opt}(X)\rvert=h$ | has the counting phase; lacks the partition object and acyclicity | `GLOSSARY.md`, Phase | both rules |
| (1) $Q\ge\lvert V\rvert(X_0-S)/\chi(X_0)$ | stronger | `phase_bound` (`bounds.py:246-251`) | as the count's scope |
| $\rho=\chi(X)/(X-S)$, $X_0$ | has it for $CX^\alpha$ | `continuous_budget`, `intensity` (`covers.py:84-95`, `128-141`); note 4, The budget | — |
| $X_0$ for $C(X+c)^\alpha$ | lacks it | — | — |
| §3 (1)–(3) loop nest, domains depending on outer loops | weaker: rectangular | `model.py:129-153` | — |
| §3 (4)–(6) access vectors, $n_j$ components, offsets | weaker: one component, no offset | `Access` (`model.py:75-94`) | — |
| §3 (7) disjoint inputs; output also input | has it | `model.py:157-164` | — |
| §3 (8) n-ary $f$ | weaker: binary multiply–accumulate | `Statement` (`model.py:97-114`) | — |
| §3 vertices as iteration vectors; edges | has it | `sources`, `array_edges` (`model.py:356-367`) | — |
| Def. 1 subcomputation domain | has it as the bounding box | note 4, Part A | — |
| Def. 2 access set; access subdomain | has the access set (projection); lacks the bounding box | `address_groups` (`model.py:393-399`) | — |
| Def. 3 access offset set | lacks it | — | — |
| Def. 4 rectangular subcomputation | has it as the box, tile | `GLOSSARY.md`, Box, Tile | — |
| Observation 1 | lacks it; vacuous without offsets | — | — |
| Lemma 1 $\lvert H\rvert\le\prod\lvert D^t\rvert$ | stronger, for any set under any cover | note 4, Part B, Lemma 3 | all |
| Lemma 2 $\lvert\phi_k[H]\rvert\le\prod\lvert D^i\rvert$ | has it for coordinate selections | `Access.coordinates` | all |
| Lemma 3 (4) | lacks it; Lemma 3′ above is a proof for the package to adopt | 5.2 | SOAP's class (boxes) |
| Corollary 1 (6) | has it for an accumulator without offsets, as the output row charged on creation | note 1 §3; note 4, Part B, Lemma 2 | as the count's scope |
| Corollary 1 with offsets | lacks it | — | — |
| Lemma 4 (7) | lacks the statement; has a stronger inequality for arbitrary sets without offsets | note 4, Part B, Lemma 3; `product_projections.py` | all |
| (8) | has the projection form as the cover and its dual; differs on a reduction-free output; no extent caps, as the paper; no offset formulas | note 4, Part A; note 5, Part A; `model.py:369-381` | all |
| (9) | stronger: the finite term maximized over integer $X$ | `PhaseBound.value` | as the count's scope |
| §4.5 tile $\lvert D^t(X_0)\rvert$, "might be invalid" | has the tile as an integer box replayed under the ordered contract | `tile_constants` (`covers.py:337-375`); `_tile` (`src/deinsum/analyze.py:850-870`); `GLOSSARY.md`, Tile | ordered |
| §5.1 disjoint access sets | lacks the transformation and its test; has the union charge for the overlapping case | `tensor_weights` (`covers.py:219-234`) | — |
| §5.2 version dimension | lacks the transformation; has its effect | 6.2 above | — |
| §5.3 non-injective bound, conditional intensity | lacks it | — | — |

---

## 10. What this changes in the plan

Against `.scratch/plans/soap-engine.md`:

1. **Row 1, "any order".** By the paper, SOAP's class is any *topological*
   order of a fixed CDAG; a reduction's steps keep their order (2.3). The
   (J,K)-tiled MTTKRP order is not a schedule of that class either. Fact 2
   stands as stated about the tile, and one more thing is true: SOAP's
   bounds, being for the larger class, bound the ordered contract's traces
   too, up to 1's changes 1 and 2. Decision 2's "neither is read as a bound
   on the other's traces" holds in one direction only.
2. **Row 4.** Extent caps and integrality are absent from the paper as well
   as from the package; the paper's (8) has no upper bound on a side and is
   solved over the reals (5.5). Caps are needed for a bound to be true of a
   program whose data fits (5.6). "Non-monomial data" has a formula in the
   paper, Lemma 3, which needed a side condition and a proof (5.2).
3. **Row 4 and the reference.** The package's cover program includes the
   output row; (8) and the pin's request exclude a reduction-free output.
   For MTTKRP's $x$ the package states intensity one where the pin recorded
   $S$ (7.1, qualification 2).
4. **Row 3.** The statement model the paper's proofs cover is coordinate
   selections plus integer offsets, not every injective access function that
   its definition (5) admits (4.2).
5. **Row 7.** The tile has a third admitted gap besides dependencies and real
   sizes: $X_0>S$, so the tile's words need not fit (5.5).
6. **Row 5.** §5.3's printed $\rho_{\max}=S/2$ is not reproduced from its
   own bound (6.3).
7. **"Not yet specified", recomputation and arithmetic.** Answered with
   lines in 2.3: recomputation of any vertex is free, slow memory holds any
   version, arithmetic is not costed, and the paper is silent on
   reassociation because its construction excludes it. The handoff's two
   defaults are consistent with the first two and stricter than the paper.

The plan's fact 3 ("any program" is SOAP plus the projections) is confirmed
by 4.4, and fact 1's reading of the paper by Definition 6, p. 9 ("is a
single SOAP statement"); the pin's half of fact 1 is R2's.

---

## 11. The executed checks

Small Python programs under `~/.cache/deinsum/soap-paper/` outside the
repository and two read-only `PYTHONPATH=src python3 -` sessions; the files
may not survive a restart, so each check is specified. The enumerations use
integers and sets only.

**A. Lemma 3 as a statement about boxes.** For a box $B$ of sides $D$ and a
set $T$ of translation vectors with $0\in T$, $r^i$ the number of distinct
nonzero $i$th coordinates of $T$: compare $\lvert\{c+t:c\in B,t\in T\}\rvert$
with (4) and with $2\lvert B\rvert-\prod_i(D^i-r^i)^+$. Exhaustive: $d=1$,
$D\in\{1,2,3,4,6\}$, $T$ of at most four vectors from $\{-2,\dots,3\}$: 130
pairs; $d=2$, $D\in\{1,2,3\}\times\{1,2,3,5\}$, $T$ of at most four vectors
from $\{-2,\dots,2\}^2$: 27,900 pairs; $d=3$, $D\in\{1,2\}^2\times\{1,3\}$,
$T$ of at most three vectors from $\{-1,0,1\}^3$: 2,816 pairs. No
counterexample to (4); least slack zero. Of the two-dimensional sets, 561
have no pair of vectors differing by at least $r^i$ in every coordinate, the
paper's "two extreme hyperrectangles". Random, 60,000 pairs with $d\le4$,
$D^i\le12$, up to eight vectors from $\{-6,\dots,6\}^d$: no counterexample to
the clipped form; no counterexample to (4) among the pairs with every
$r^i<D^i$; 20 counterexamples to (4) in a sample of 20,000, each with an
odd number of at least three dimensions $r^i\ge D^i$, as Lemma 3′'s proof
predicts, the least slack $-108$ at $D=(1,9,1,1)$.

**B. Lemma 4's chain.** For a finite $H$ inside the iteration domain, $X_H$
is the number of distinct addresses a counting phase must charge to run $H$,
and the claim is $\lvert H\rvert\le\lfloor\chi(X_H)\rfloor$ for (8)'s
$\chi$. GEMM on $[n]^3$: $X_H$ is the sum of the sizes of the $(i,k)$, $(j,k)$
and $(i,j)$ projections, the last charged on first creation; $\chi=(X/3)^{3/2}$.
LU on $\{k<i,j\}$ after the paper's §5.1 and §5.2: $X_H$ is the sum of the $(i,j)$, $(i,k)$,
$(k,j)$ projections; the same $\chi$. The stencil of Example 1 on $[n]^2$:
$X_H$ is the size of $\{(i-1,t),(i,t),(i+1,t),(i,t+1):(i,t)\in H\}$ minus the
made set $\{(i,t+1)\}$, plus the size of the $i$-projection; $\chi=((X+2)/4)^2$.
Unclipped keeps indices $-1$ and $n$; clipped drops them. Exhaustive: all
nonempty subsets of $[2]\times[2]\times[3]$ and of $[3]\times[2]\times[2]$
for GEMM (4,095 each), of LU at $N=4$ (16,383), of the unclipped stencil on
$4\times4$, $3\times5$ and $2\times7$ (65,535; 32,767; 16,383): no failure.
Random, 5,000 subsets each, half over the whole grid and half inside a random
box of sides at most five: GEMM at $n=6$ and $8$, LU at $N=7$ and $9$, the
unclipped stencil at $8\times8$: no failure; the clipped stencil at
$8\times8$: 461 failures, the least slack $-41$ at 63 points on 17
addresses. The clipped full-width strip of the $5\times5$ grid: $5b$ points
on 10 addresses for every $b$, cap 9, where the box formula says $8+2b$. The
first run of this check used the integer maximum of (8) and reported failures
for GEMM at $X=10$ (five updates on a budget whose best integer box does
four); with the floored real optimum they vanish.

**C. Figure 2's $St_1$.** $\chi=((X-2)/4)^2$ at $X_0=2S-2$ gives
$\chi/(X_0-S)=S-2$ at $S=8$ and $64$: the figure's $6$ and $62$.

**D. Example 6.** Maximize $khwbrs$ under Image $+krs+khwb\le X$ over reals
$\ge1$, by a feasible-only random search in log space with 300,000 trials.
Case (1): work$/X^{3/2}=0.1923$ at $X=10^3$ to $10^9$, which is $3^{-3/2}$.
Case (2): work$/X^2=0.110$ to $0.111$ over the same range, at
$k=b=c=1$, $r\approx w$, $s\approx h$; the symmetric point gives exactly
$1/9$.

**E. The package, read only.** `analyze_io(mttkrp(8,8,8,8), 64).soap_reference`:
for `x`, intensity $[1.0,1.0]$, budget `None`, branch `constant_intensity`,
data `j*l + k*l + j*k*l`, recorded `j*l + k*l`; for `u`, intensity $[4.0,4.0]$,
budget 192, leading term 1024; for `x;u`, intensity $[16/3,16/3]$, budget 160.
`analyze_io(gemm(8,8,8), 64)`: intensity $[4.0,4.0]$, budget 192, tile
$(8,8,8)$, leading term 128, which is $2N^3/\sqrt S$. `cover_counts` at
capacity eight: GEMM's `C` carries no artificial charge and the scope "every
legal trace under every rule"; MTTKRP's `x` and `u` and fusion's `h` and `y`
carry the intermediate's size as artificial charges and the scope
`made_once`.

---

## 12. Open after reading

1. Whether Lemma 4's chain $|H|\le\chi(X_H)$ holds for every set once offsets
   are present, and for a triangular domain. The executed evidence says yes
   in the unclipped model; the paper's proof covers neither; the package has
   no proof to adopt.
2. The convention a statement model should attach to an access translated
   outside its array (5.6), and what a tile side equal to the extent does to
   the offset terms. Both bear on A4's caps.
3. How Table 2's stencil rows are obtained: a time-stepping stencil on two
   arrays has no finite intensity from §4 alone, and the paper gives no
   derivation. A4's stencil control needs one.
4. Example 6's $\rho_{\max}=S/2$: not reproduced from the bound the paper
   states, which gives $4S/9$.
5. The paper's handling of the accumulator's initial vertex against our free
   zero: the budgets agree through the creation mark, but carrying a bound
   proved only for the paper's CDAG costs the accumulator words and one word
   of capacity at a first update; no line settles whether a bound proved for
   the paper's CDAG is meant to carry to a model where the accumulator starts
   at zero.
6. Whether the pin's `calculate_dominator_size` implements (4) and (6) or
   the pin's own simplification; R2 reads that.
