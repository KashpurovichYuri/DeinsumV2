# SOAP §6 restated in our terms

**Ticket A6, research. 2026-12-29.** A reading of Kwasniewski et al., *Pebbles,
Graphs, and a Pinch of Combinatorics* (SPAA '21), §6 (pp. 8–10) with Figure 2
(p. 3) and Table 2 (p. 10), against [the restatement of §§2–5](soap-restatement.md)
(A2), R2's [reading of the pin](../../.scratch/tickets/09-analysis-and-ri/09-dace-decisions.md#reading-of-2026-12-26-the-pins-rules-with-2mm-and-ri-tk-as-examples)
and the package on `main` at `eac1f9d` or a later commit of 2026-12-29. Everything is by reading unless marked
**executed**; the executed checks are small programs, specified in [§8](#8-the-executed-checks).
No test, package command or pin pass was run; the pin was not written to. No
lemma is proved here: where the paper states no result, this says so; where a
number is ours it is marked a *candidate*.

**Conventions.** As A2 §1: `p. n` is the PDF page; § is the paper's section, a
bare number a section of this note; R2 is the reading cited above; spec 13 is
[13 — Declare general statements](../../.scratch/specs/13-domains-and-accesses.md).
Figure 2's callouts are raster images in the PDF; they were read by extracting
the pieces with the standard library and compositing their soft masks
(**executed**, check 0), so every Figure 2 quote below is from the rendered
pieces, not from the page thumbnail. Two spellings of the chains: 2MM is
`X[i,k] += A[i,j]B[j,k]` then `C[i,l] += X[i,k]D[k,l]`; the §II chain is
`X[j,k,a] = J[j,a]K[k,a]`, `Y[i,a] += T[i,j,k]X[j,k,a]`, `Z[i,l] += Y[i,a]L[a,l]`
(`src/deinsum/kernels/controls.py`).

**Filed by the main agent on 2026-12-29**, as a research agent returned it; the
agent wrote no file. The probes it names under `/tmp` were not kept: their code
and outputs are in §8, abridged where marked.

---

## 1. §6 restated

**1.1 Why a multi-statement section (p. 8).** "I/O lower bounds are not
composable: the I/O cost of a program containing multiple statements may be
lower than the sum of the I/O costs of each statement if evaluated in isolation.
Data may be reused and merging of statements may lower the I/O cost." The
intensity "is independent of the CDAG size, as it depends only on the access
functions $\phi_j$. This is also true for programs that contain multiple
statements — to bound $\rho$ for multi-statement SOAP, we only need to model
dependencies between the arrays and how they are accessed." So §6 bounds $\rho$
for every program size at once; only $|A|$ in Theorem 1 carries the extents.

**1.2 Definition 5, the SDG (p. 8; Table 1 p. 4).** For statements
$St_1,\dots,St_k$ with input sets $In(St_i)$ and output sets $Out(St_i)$:
$G_S=(V_S,E_S)$, $V_S=\bigcup_i(In(St_i)\cup Out(St_i))$ and
$(A_u,A_v)\in E_S\iff\exists St_i: A_u\in In(St_i)\wedge A_v\in Out(St_i)$.
"Each edge is annotated with the corresponding access function vector of the
statement that generates it." Example 7 (Figure 2): $In(St_1)=\{A,B\}$,
$Out(St_1)=\{C\}$, $In(St_2)=\{C,D,E\}$, $Out(St_2)=\{E\}$,
$E_S=\{(A,C),(B,C),(C,E),(D,E),(E,E)\}$. The **Note** (p. 9): the SDG "may
contain self-edges when a statement updates the loaded array … In $G$, one
vertex corresponds to one version of a single array element, while in $G_S$,
one vertex encapsulates all versions of all array elements."

*In our terms.* The SDG is our `SymbolicGraph` (`src/deinsum/graphs.py`;
`GLOSSARY.md`, Symbolic dependence graph) with two differences of granularity,
not of object (**executed**, check 1): (i) the paper has one edge per
(statement, input array), annotated with the array's whole access vector; ours
has one edge per reading *component* (`graphs.py`), so `St1` of Figure 2
gives two edges $A\to C$ in ours against one in the paper's, and RI-TK's second
statement gives two edges $B\to K$; (ii) the paper's $In(St_i)$ lists the
accumulator (Example 7's $E\in In(St_2)$, edge $(E,E)$), as ours lists the
accumulator self-edge; the pin keeps one edge per distinct base access
(`sdg.py`; R2 §1, Statement graph). A read of one array through two
base accesses lands as one annotated edge in the paper, two components in ours,
one edge in the pin when the base accesses are SymPy-equal (R2 §b). An in-place
self-edge is the accumulator's previous version in all three (A2 §1, change 4).

**1.3 §6.1 and Definition 6, the subgraph statement (p. 9).** $I\subset V_S$
the input vertices (in-degree 0); $H\subset V_S\setminus I$ any subset;
$G_S[H]$ "corresponds to some subcomputation in which at least one vertex from
each array in $H$ was computed" (Table 1). The construction: "each $H\in
\mathcal P(X)$ represents a sequence of operations that are not interleaved
with other subcomputations … every subcomputation in the optimal $X$-partition
has a corresponding SDG subgraph $G_S[H]$", the arrays of $H$ being those with a
vertex computed in it. **Definition 6:** the subgraph SOAP statement $St_H$ "is
a single SOAP statement with the input $In(St_H)=\{A: A\notin H\wedge\exists
B\in H:(A,B)\in E_S\}$. Additionally, for each vertex $B\in H$ that is not
computed in $H$, that is $\nexists A\in H:(A,B)\in E_S$, self-edges $(B,B)\in E$
are preserved ($B\in In(St_H)$)." The *Intuition*: the inputs are "all vertices
$A\in V_s\setminus V(H)$ that have a child in $V(H)$ … This forms the lower
bound on the number of inputs for a corresponding subcomputation $H$: all the
vertices from arrays $A_i\in V(H)$ could potentially be computed during $H$ and
do not need to be loaded, but at least vertices from arrays $In(St_H)$ have to
be accessed." Example 8: $I=\{A,B,D\}$, three subgraph statements, $H_1=\{C\}$,
$H_2=\{E\}$ (printed "$\{C\}$") with $In=\{C,D,E\}$, $H_3=\{C,E\}$ with
$In=\{A,B,D\}$; "the self-edge $(C,C)$ [read $(E,E)$] is preserved in $H_2$,
but not in $H_3$."

*Read exactly.* (a) The "not computed in $H$" test must exclude the self-edge
itself, or $H_2=\{E\}$ would lose $(E,E)$ and Example 8 would read $In=\{C,D\}$.
(b) A member another member feeds loses its accumulator face, although
Corollary 1 charges that face for a single statement (A2 §5.3) and Figure 2's
own $St_H$ keeps it (1.5). (c) Definition 6 states no loop nest, domain or work
for $St_H$, and no validity condition on $H$ beyond $H\subset V_S\setminus I$;
p. 10 says "all possible subgraphs". Compactness is not in the paper; it is the
pin's `is_complete_tree` (`sdg.py`, R2 §1).

**1.4 Lemma 5 (p. 9).** "Given an $X$-partition $\mathcal P(X)=\{H_1,\dots,H_s\}$
of the $k$-statement SOAP, with its corresponding $G_S$, each subcomputation
$H$ has an associated intensity $\rho_H=\frac{|H|}{|Dom_{\min}(H)|-S}$ that is
upper-bounded by the computational intensity of the subgraph statement $St_H$
(Lemma 4)." *Proof:* $H$'s SDG subgraph takes every array with a vertex
computed in $H$; "Note that we allow a vertex recomputation: if some vertex is
(re)computed during the optimal schedule of $H$, its array vertex will belong
to $H$." "All arrays from which at least one vertex is loaded during $H$ are in
$In(St_H)$", and $In(St_H)$ is a subset of them, "Therefore, $St_H$ lower bounds
the input size of $H$." "By Lemma 4, the computational intensity of $St_H$
bounds the maximum number of computed vertices for any $H'\in\mathcal P(X)$
that belong to $H$, that is, the union of all arrays in $H$."

*Premises, named.* (P1) The CDAG is fixed and its edges go from every accessed
version to the consuming update (§3 p. 4; §2.1 move 3). (P2) Any vertex may be
recomputed, compute is free (§2.3 of A2). (P3) $St_H$ is a SOAP statement to
which Lemma 4 applies: one nest, injective coordinate accesses, the box lying in
its iteration domain (A2 §5.4). (P4) $|H|$ counts every vertex computed in the
phase, recomputed ones included.

*Where our version rule meets it.* Spec 13 ("Versions are the rule"): a read
names the version at its canonical position, and an intermediate's readers see
its last version. That is P1: a consumer update has the producer's *final*
version for parent, so a phase computing consumer points either holds those
versions (loaded or resident: the producer's array is among the charged or
entry words, and Lemma 5's "lower bound" on the input size stands) or makes
them itself (the producer's array lies in $H$ and its updates count in $|H|$;
under the ordered contract, whole chains). A phase that makes the producer's
*first* version and feeds it to the consumer is not a pebbling of the CDAG in
the paper's class any more than in ours. Figure 2's "Elements of $C$ are
recomputed, decreasing the I/O cost!" is legal because $St_1$ has no reduction:
$C[i,k]$ is one vertex. For 2MM the same box is refused (4.1).

*Where our maximum rule meets it.* Lemma 5 is per phase and per subgraph: the
phase's own $H'$ decides which statement bounds it. A count of one group for
the whole program (`analyze.py`, COMBINED: "Each group's count bounds the
whole program for any interleaving in its scope … counts are combined by
maximum, never summed") is the single-$\chi$ bound of A2 §3.2, $h\ge|V|/\chi$,
with $\chi$ the group's cap. Theorem 1 refines it per vertex.

**1.5 Figure 2's worked instance (p. 3).** The subgraph statement box prints
$G_S[H]$, $H=\{C,E\}$, $In(St_H)=\{A,B,D\}$, and the statement
$St_H:\ E[\phi_{St2,0}]=f(A[\phi_{St1,1}],B[\phi_{St1,2}],D[\phi_{St2,3}],E[\phi_{St2,1}])$
with "max $|D^i||D^j||D^k|$ s.t. $|Dom(\mathcal H)|=X$", $\rho_{St_H}=\frac{S-3}{2}$,
$Q_{St_H}=\frac{2MNK}{S-3}$, $Q_{tot}=Q_{St_H}<Q_{St_1}+Q_{St_2}$. Beside it
$\rho_{St_1}=S-2$, $Q_{St_1}=\frac{MN}{S-2}$, $\rho_{St_2}=\frac{\sqrt S}{2}$,
$Q_{St_2}=\frac{2MNK}{\sqrt S}$.

*What the figure shows about $St_H$.* The consumer with the producer inlined:
the work is the consumer's rectangle ($|D^i||D^j||D^k|$), the data are
Definition 6's inputs with Lemma 3's terms on the offset arrays, and the
consumer's accumulator $E[\phi_{St2,1}]$ stays an operand although Definition 6
drops its self-edge; the producer's vertices that the inlining recomputes are
not in the work. This is the pin's reading (R2 §1, Fusion and Merged rows).
*What is ours:* the paper derives neither number. **Executed** (check 3), (8)
over the reals at $j=1$ or $k=1$: the figure's own budget
$(i+1)+(k+1)+ij+kj$ with work $ikj$ has optimum $(X-2)^2/16$, $\rho=\frac{S-2}{4}$;
Definition 6's letter without the face gives $(X-3)^2/4$, $\rho=S-3$; the
members' vertices each once give $(X-2)^2/4$, $\rho=S-2$; the merged nest
$2ikj$ gives $(X-3)^2/2$, $\rho=2(S-3)$. None is $\frac{S-3}{2}$, which
$C(X-3)^2$ returns only at $C=\tfrac18$. A reading note, not a finding.
*By (10)* the program's bound is $|C|/\max(S-2,\rho_{CE})+|E|/\max(\tfrac{\sqrt
S}{2},\rho_{CE})=\frac{MN}{S-2}+\frac{MNK}{\rho_{CE}}$; the figure's $Q_{tot}$
is the $E$ term alone.

**1.6 Theorem 1 (p. 9).** "For each array vertex $A\in V_S$, denote $|A|$ as
the total number of vertices in the CDAG that belong to array $A$.
Denote further $S(A)$ the set of all subgraphs of $G_S$ that contain $A$."
Then

$$Q\ \ge\ \sum_{A\in V_S}\frac{|A|}{\max_{H\in S(A)}\rho_H},\tag{10}$$

"$\max_{H\in S(A)}\rho_H$ being the maximum computational intensity over all
subgraph statements of subgraphs $H$ that contain vertex $A$." *Proof:* "a
direct consequence of Lemma 5 and the fact that all vertices in CDAG $G$ are
associated with some array vertex … $\max_{H\in S(a)}\rho_H$ is the upper bound
on any subcomputation $H$ that contains any vertex from array $a$. Since there
are $|a|$ vertices associated with $a$, at least $|a|/\max\rho_H$ I/O
operations must be performed to compute these vertices. Since the
computational intensity expresses the average cost per vertex, even if some
subcomputation in an optimal $X$-partition spans more than one array, this is
already modeled by the set $S(a)$. Therefore, we can sum the I/O costs per
arrays $a$."

*What $|A|$ and $S(A)$ denote.* $|A|$ counts CDAG vertices, so every version:
the paper's accumulator has $|D^i||D^j|(|D^k|+1)$ (A2 §1, change 1); our
`work_of` counts updates, $|D^i||D^j||D^k|$ (`model.py`): a lower-order
difference to state on a record. Input arrays contribute nothing to the sum,
since no subgraph contains them ($H\subset V_S\setminus I$) and their vertices
are not computed; the proof's "to compute these vertices" says so. $S(A)$
ranges over *all* $2^{k}-1$ subgraphs, so (10) takes each array's loosest
intensity. p. 10: "applying Theorem 1 requires iterating over all possible
subgraphs. In the worst case, this yields exponential complexity … In practice
we observed that our approach scales well to programs containing up to 35
statements."

*What it asserts, per contract.* (10) is a statement about every pebbling of
the fixed CDAG: SOAP's class, which contains our default-rule traces and our
strict-rule traces (A2 §2.3). Its proof uses only the $X$-partition of
whichever pebbling is taken and Lemma 5, which allows recomputation: no order
is used, as the handoff found. It needs no premise of ours: not `made_once`,
not a phase-local premise (`GLOSSARY.md`, Scope). It differs from our counts in
three ways, each a decision for A8. (i) *Per array.* Each vertex is charged its
phase's intensity and the charges are summed by array; our maximum rule keeps
one group's count, so (10) is at least our number at leading order whenever the
largest group's intensity is each array's maximum, and for 2MM and 3MM it is
twice our number (§3). (ii) *The budget.* The paper sums terms each at its
own $X_0$. The phase argument at one common $X$ gives
$Q\ge(X-S)\bigl(\sum_A|A|/\max_{H\in S(A)}\chi_H(X)-1\bigr)$, maximized over
$X$; (10) is its leading-order form. Our `phase_bound` keeps the $-(X-S)$ and
the ceiling (A2 §3.2), so a per-array count would be
`(X-S)(Σ⌈|A|/χ̄_A(X)⌉-1)`: A8's form, not stated in the paper. (iii) *The
loosest wins.* Under the default rule, where our compute-once counts have scope
`made_once` and cover nothing (check 1: 2MM's counts all carry `('X',)`; the
chain's `('X','Y')`), (10) is the only bound we hold.

---

## 2. The two questions the plan lists as not yet specified

**2.1 The subgraph statement's domain and work.** *The paper.* Definition 6
says "a single SOAP statement" and nothing of its nest; Lemma 5's proof bounds
"the union of all arrays in $H$", i.e. every vertex computed in the phase
(P4); Table 1 says the subgraph "represents a subcomputation in which at least
one vertex from every array in $H$ is computed". For members with different
loop domains the paper's only instance is Figure 2 (1.5), where the producer's
loop $j$ is identified with the consumer's $k$ through the shared array and the
work is the consumer's rectangle. For 2MM, whose members have the same shape
but different arrays, Table 2 prints $4N^3/\sqrt S$ and §7 says only:
"Analyzing these programs as multi-statement SOAP either reproduces existing
tight bounds, or improves them by constant factors … on 14 out of 30
applications"; 3MM prints $6N^3/\sqrt S$. The route to either term is not
stated. For a chain whose members differ in shape the paper prints nothing.
*Where the paper is silent:* whether the producer's recomputed vertices count
in $|H|$ (Lemma 5's text says yes; Figure 2's work says no), what $St_H$'s
nest is when a member's loop is absent from another, and whether a reducing
producer can be inlined at all under §3 (8) — $f$ is "a constant time
computable function" and "each execution of statement $St$ is an evaluation of
$f$ for a given value of iteration vector $\psi$", which an inlined GEMM
producer is not. *The pin* merges the ranges scope by scope (`soap.py`) and
takes the work of the first largest scope (`soap.py`, the comment: "SDG
subgraph may span different scopes … we take the single scope with maximal
dimension"; the sum branch is dead, R2). *What our model could state.*
(W1) *Each vertex once*: the work is the union of the members' points
(`group_counts`, `bounds.py`: "The work is the members' total"), the data the
union of the inputs, a produced-and-consumed-inside array omitted
(`_internal`, `analyze.py`). Licensed by Lemma 5's "union of all arrays in
$H$" and by Corollary 1's "may be computed and do not need to be loaded";
refused as a single statement by §3 (8) when the producer reduces. (W2) *The
consumer with the producer inlined*: Figure 2's reading; licensed by Figure 2
and by §2.3's free compute; it undercounts $|H|$ against P4 whenever the
producer reduces. (W3) *The merged nest with every axis*: the package's group
reference, work the product of all axes (`analyze.py`), which "counts a
product's multiplication inside its consumer's step"; licensed by the
recomputation the class allows; it counts updates no legal pebbling makes when
the producer reduces (§3). None of the three is the paper's stated rule; the
choice is the user's (§6).

**2.2 Which subgraphs are valid, and what fusion costs.** *In theory* every
$H\subset V_S\setminus I$ is a subgraph statement (Definition 6; p. 10 "all
possible subgraphs"): $2^k-1$ of them for $k$ non-input vertices, 3 for 2MM,
RI-TK and Figure 2, 7 for 3MM and the chain (check 1). Lemma 5 holds for any
phase's $H'$, so a non-compact $H$ such as the chain's $\{X,Z\}$ ($In=\{J,K,L,Y\}$,
self-edge $Z$) is valid and merely weaker than a superset. *At the pin* the
candidates are the recursion's (`sdg.py`): sibling merges through a
shared input and producer-into-consumer merges, gated by the compactness test
`is_complete_tree`, the two-base-access tests, the accumulator edge and
`crosses_wcr`, and rule 1, which skips every producer that accumulates with an
$S$-dependent intensity; the driver `calculate_IO_of_SDG` takes the best
candidate per node, marks its members processed and sums the groups' $Q$: a
partition sum, not (10)'s per-array maximum. `propagate_SDG_rho` is never
called. *Ours:* `candidate_groups` lists each statement and each connected set
(`graphs.py`), which excludes $\{X,Z\}$. *Arithmetic.* The paper states no
constraint on fusion's extra arithmetic: Figure 1 "Ignoring compute cost"; §3
$f$ "constant time computable"; §6.1 "we allow a vertex recomputation"; §1
"loop tilings and fusions after relaxing loop-carried dependencies"; §7 on
adi, "such tiling may violate loop-carried dependency constraints, which our
algorithm relaxs", and "too many overapproximations may yield an invalid
schedule". The extra arithmetic is invisible to (10), whose $|A|$ counts each
vertex once while the inlined producer is recomputed per consumer step. The
plan's "arithmetic constraint on fusion" has no line to cite; if the engine
reports a fused group's executed updates, that number is ours.

---

## 3. The chains as worked cases

Readings of a fused statement $St_H$, by the lines of §2.1: **P** the pin's and
Figure 2's — the consumer's rectangle (largest member's work), every member's
accesses kept including the internal array when its producer accumulates and
each accumulator's face; **L** Definition 6's letter — inputs outside $H$, a fed
member's self-edge dropped, work the product of the merged axes; **U** the
package's group reference — external accesses with reducing members' faces,
internal intermediates dropped, work the product of all axes. Each row below is
the certified cover's intensity (**executed**, check 2), $\sqrt S/2$ at $S=64$
being 4.

**3.1 2MM.** SDG: $V_S=\{A,B,D,X,C\}$, $E_S=\{(A,X),(B,X),(X,X),(X,C),(D,C),(C,C)\}$,
$I=\{A,B,D\}$. Subgraph statements: $\{X\}$, $In=\{A,B\}$, self-edge $X$;
$\{C\}$, $In=\{D,X\}$, self-edge $C$; $\{X,C\}$, $In=\{A,B,D\}$, self-edge $X$
only. The singles are GEMMs, $\rho=\sqrt S/2$. The fused $\{X,C\}$:

| Reading | Work | Data | Cover, $\alpha$ | $\rho$ at $S=64$ / $4096$ | Legal phase attaining the cap? |
|---|---|---|---|---|---|
| P | $ikl$ | $ij+jk+ik+kl+il$ | $\{ik,kl,il\}$ at $\tfrac12$, $\tfrac32$ | 4 / 32 $=\sqrt S/2$ | the cover's box has $j=1$: $X$ at version 1 of $J$, refused for $C$; $\sqrt S/2$ is the intensity of $C$ with $X$ incoming, the single statement's phase |
| L | $ijkl$ | $ij+jk+kl$ | $\{ij,kl\}$, 2 | 64 / 4096 $=S$ | no: the box $(\tfrac X2,1,1,\tfrac X2)$ computes $X$ at version 1 |
| U | $ijkl$ | $ij+jk+kl+il$ | four at $\tfrac12$, 2 | 16 / 1024 $=S$ | no: same; the recomputing pebbling makes $N\cdot ikl$ $X$-updates for whole chains, not $ijkl$ |

So the fused subgraph's intensity is **not** above the single GEMM's under P:
fusion gains nothing at 2MM, which is Table 2's term. Under L and U, $\rho=S$
is an intensity no legal schedule attains; (10) still holds with it, weakly.
The pin forms none of these: rule 1 skips the pair, and driven by hand the
statement takes the `free_parameter` branch and `compare_st` raises (R2 §a):
"infeasible" at the pin means no number. (10) at $N=1024$, $S=64$: under P,
$2N^3/(\sqrt S/2)=5.37\cdot10^8=4N^3/\sqrt S$, Table 2's term; under L,
$2N^3/S=3.4\cdot10^7$; under U, $1.3\cdot10^8$. Our maximum rule (strict rule;
the pair's count sums the members' caps, $2(X/3)^{3/2}$, and equals a single's):
$N^3/(\sqrt S/2)=2.7\cdot10^8$, half of (10). *Candidate, ours:* Table 2's
$4N^3/\sqrt S$ is (10) exactly when $\rho_{XC}\le\sqrt S/2$, which reading P
gives; the paper prints the term without the route.

**3.2 3MM.** Seven subgraph statements (check 1). Under P every fused
intensity is $\sqrt S/2$ (covers $\{ik,kl,il\}$, $\{il,lm,im\}$ and the same on
the triple); (10) gives $6N^3/\sqrt S$, Table 2's term. Under U the triple's
cover is the five-cycle at $\tfrac12$ each, $\alpha=\tfrac52$, $\rho=\frac{S^{3/2}}{2\cdot3^{3/2}}$
(49.3 at 64), and (10) falls to $6.5\cdot10^7$. Ours: $2.7\cdot10^8$.

**3.3 The §II chain.** SDG edges $(J,X),(K,X),(T,Y),(X,Y),(Y,Y),(Y,Z),(L,Z),(Z,Z)$.
Singles by (8) over the inputs and the face: $X$ $\rho=S$; $Y$, data
$ai+ajk+ijk$, cover three at $\tfrac12$, $\rho=\sqrt S/2$; $Z$ $\rho=\sqrt S/2$
— the pin's replies (R2 §2). Fused: $\{X,Y\}$ under P (Y's face kept, $X$
dropped) $\rho=S^{2/3}/3$ (R2's reply; ours agrees, check 1); under L
$\rho=S/2$. $\{Y,Z\}$ under P $\sqrt S/2$; $\{X,Y,Z\}$ under P $S^{2/3}/3$;
under U $S$. (10) under P: $N^3/S+3N^4/S^{2/3}+3N^3/S^{2/3}$, $2.064\cdot10^{11}$
at $S=64$, against the pin's partition $3N^4/S^{2/3}+2N^3/\sqrt S=2.064\cdot10^{11}$:
they agree at leading order and differ in $Z$'s term, (10) taking $Z$'s loosest
intensity from the triple. Under U, $1.7\cdot10^{10}$. Ours: under the strict
rule $Y$'s own count $2N^4/\sqrt S=2.75\cdot10^{11}$ exceeds (10), a different
contract (check 2); under the default rule no certified count applies and (10)
is what we hold. The pin's hand-driven triple with $\rho=J\cdot K$ is not a
solution of (8) for any of the three readings and R2 already refuses it.

**3.4 RI-TK: what the machinery needs; no bound derived.** SDG: $V_S=\{C,X,B,K\}$,
$E_S=\{(C,B),(X,B),(B,B),(B,K),(K,K)\}$ — one edge $(B,K)$ annotated with
$\phi_B=[[i,m,p],[i,n,p]]$ in the paper, two in ours, one in the pin; three
subgraph statements. The machinery needs: (a) a statement model admitting one
array through two components that are not translates, which §3 (6)–(7)
excludes and §5 has no rule for (§5.1 needs disjoint access sets; §5.3 a
non-injective component): Table 2's `syrk` row, $MN^2/\sqrt S$, is the paper's
only instance of the shape, and by arithmetic it is half the work at the GEMM
intensity, i.e. $A$ charged at both accesses; (b) the union charged once
(`tensor_weights`, `covers.py`: $\rho=S$ for $K$ by the cover) or twice
(the pin's request: $\sqrt S/2$) — a difference to name, not resolve here;
(c) for $\{B,K\}$ the version rule: $B$ reduces, so §3.1's three readings apply
unchanged (check 2 poses P: $S$; U: $S^2/4$); (d) $|B|$ and $|K|$ by updates or
versions. What the engine states for RI-TK under each contract remains a result
to derive.

---

## 4. An enumeration procedure

Beside `candidate_groups`, which joins a reader to the statement it reads and
keeps connected sets:

```
enumerate(program, sdg, filters) -> list of (H, In(St_H), self_edges(H)), by |H| then order
  V, E, I = sdg.vertices, sdg.edges (accumulator self-edges included), {v : no (u, v) in E with u != v}
  for size in 1..k, for H in combinations(sorted(V - I), size):
      if "connected" in filters and H is not connected within itself: continue      # ours
      if "compact"    in filters and some v outside H has ancestors in H and descendants in H: continue   # the pin
      In  = {a outside H : some (a, b) in E with b in H}
      fed = {b in H : some (a, b) in E with a in H, a != b}
      self_edges = {b in H : (b, b) in E and b not in fed}                          # Definition 6, Example 8's reading
      if "no_accumulating_producer" in filters and some fed member b reads a tensor some other member writes with a reduction: continue  # pin rule 1
      if "one_base_access" in filters and some member reads an array through two components: continue   # pin rules
      yield (H, In, self_edges)
```

Cost: $2^k-1$ statements before filters; 3, 7, 7 and 3 for the chains. The
compactness test is one transitive closure of $G_S$ ($O(|V_S|^2)$ words) and
$O(|V_S|)$ per $H$; the pin's `nx.all_simple_paths` enumerates paths instead.
Then each statement is posed as §2.1's reading decides, and (10) is the
per-array maximum over the statements containing each array.

---

## 5. The closing table

| Paper's item | Package | Where | Contract |
|---|---|---|---|
| §6 intensities independent of extents | has it | covers over the incidence (`covers.py`) | all |
| Def. 5 SDG, one vertex per array, all versions | has it with one edge per component; accumulator self-edge | `symbolic_graph` (`graphs.py`); `GLOSSARY.md`, Symbolic dependence graph | all |
| Def. 5 one array through two base accesses: one annotated edge | two edges; union charged once | `tensor_weights` (`covers.py`) | all |
| Def. 6 inputs $\{A\notin H: A\to H\}$ | has it as the group's external accesses; an intermediate with an outside reader stays charged | `_reference`, `_internal` (`analyze.py`) | — |
| Def. 6 self-edge dropped for a fed member | weaker: the output row is always charged (A2 §1, change 3); tighter and valid, the pin's and Figure 2's choice | `cover_counts` (`bounds.py`) | — |
| Def. 6 "a single SOAP statement": nest, domain, work | lacks a rule; the group reference takes the product of all axes and "has no finite certificate of its own" | `analyze.py` | — |
| all subgraphs, $2^k-1$ (p. 10) | weaker: connected sets | `candidate_groups` (`graphs.py`) | — |
| compactness | not in the paper; the pin's `is_complete_tree`; ours has no test | `sdg.py` (R2) | — |
| Lemma 5, per phase and subgraph, recomputation allowed | has the phase form for one statement and for a group as the sum of the members' caps; only under `made_once` | note 4 Part B; `group_counts` (`bounds.py`); `Scope` | strict rule |
| Lemma 5 with a reducing producer made in the phase | lacks it: `_supply_classes` returns `None` when the producer reduces | `bounds.py` | — |
| Thm 1 (10), per-array sum | lacks the sum; has the maximum | `_certificate` (`analyze.py`), COMBINED | — |
| Thm 1 for every pebbling, no premise | lacks a count with that scope | `Scope.covers` (`bounds.py`) | SOAP's class |
| (10) at a common $X$ | not in the paper; `phase_bound`'s form for one $\chi$ | `bounds.py` | — |
| $|A|$ in versions | counts updates | `work_of` (`model.py`) | — |
| Table 2 `2mm` $4N^3/\sqrt S$, `3mm` $6N^3/\sqrt S$ | reproduced by (10) under reading P (check 2); our maximum rule gives half; the pin's partition sum gives them by rule 1 | §3; R2 §2 | SOAP's class |
| Figure 2's $St_H$, $\rho_{St_H}=\frac{S-3}{2}$ | printed values not reproduced from any reading; the package's `st1` control reproduces the $St_1$ row (A2 §5.7) | §1.5 | — |
| no arithmetic constraint on fusion | the group reference's work is recomputation-inclusive and reported as data, never as a bound | `analyze.py` | — |

---

## 6. What needs the user's grilling before A7/A8

1. **The subgraph statement's work and domain.** Options W1 each vertex once
   under the version rule (Lemma 5's "union of all arrays in $H$"; our
   `group_counts`), W2 the consumer with the producer inlined (Figure 2's
   formula and work; the pin's largest scope; undercounts $|H|$ against Lemma 5
   when the producer reduces), W3 the merged nest (the package's reference;
   counts updates no legal pebbling makes). Bearing: 2MM gives $4N^3/\sqrt S$,
   $4N^3/\sqrt S$ and $2N^3/S$ under them.
2. **The accumulator face of a fed member.** Charged (Corollary 1's logic,
   Figure 2's formula, the pin, our output row) or dropped (Definition 6's
   letter). Bearing: the chain's $\{X,Y\}$ has $\rho=S^{2/3}/3$ charged and
   $S/2$ dropped; charged is the tighter valid bound.
3. **Which subgraphs are candidates.** All $2^k-1$ (the paper), connected
   (ours), compact (the pin), with the pin's rules 1 and 2 as named options.
   Bearing: (10) takes the loosest intensity per array, so excluding a
   subgraph never weakens the bound but can make it false; for 2MM the
   exclusion is harmless only because reading P already gives $\rho\le\sqrt S/2$.
4. **The combination rule.** (10)'s per-array sum at a common $X$ for SOAP's
   class, beside the strict-rule maximum; or the pin's partition sum. Bearing:
   for 2MM and 3MM (10) is twice our number; under the default rule it is the
   only bound we hold; the partition sum has no proof.
5. **RI-TK's second statement.** Declare it as a general statement with two
   components and charge the union (ours), or at both accesses (the pin); the
   paper's `syrk` row is its only precedent and is underived. For A5/A7.
6. **$|A|$: versions or updates**, and whether a record reports a fused
   group's recomputation-inclusive updates.

---

## 7. Open after reading

1. The route by which Figure 2's $\frac{S-3}{2}$ and Table 2's chain rows were
   obtained: not stated, and not reproduced by the readings of §1.5.
2. Whether (10) as printed, each $\rho_H$ at its own $X_0$, is meant to carry to
   the common-$X$ form exactly; the paper's "average cost per vertex" is all it
   says.
3. A joint cap for a reducing producer made in the consumer's phase (the
   "tighter joint cap" of `TIGHTER_CAP`, `analyze.py`): A8's derivation; this
   note poses it and proves nothing.

---

## 8. The executed checks

Programs under a scratch directory, run with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /home/kashpur/miniconda3/bin/python3`
from a scratch directory; standard library and the package only. Their outputs
are abridged.

**0. Figure 2's callouts.** Every `NN 0 obj … stream` of the PDF inflated with
`zlib`; an image object's `/SMask` composited as `gray = 255 - mask` and
written as a PNG upscaled six times (chunks `length, tag, data, crc32(tag+data)`);
read back with the read tool. Pieces: `In(St_H) = {A : A ∉ H ∧ ∃B ∈ H : (A,B) ∈ E_S} = {A, B, D}`;
`St_H : E[φ_St2,0] = f(A[φ_St1,1], B[φ_St1,2], D[φ_St2,3], E[φ_St2,1])`;
`ρ_StH = (S−3)/2; Q_StH = 2MNK/(S−3); Q_tot = Q_StH < Q_St1 + Q_St2`;
`ρ_St1 = S−2; Q_St1 = MN/(S−2)`; `ρ_St2 = √S/2; Q_St2 = 2MNK/√S`;
`max |D^i||D^j||D^k|; s.t. |Dom(H)| = X`;
`|Dom(H)| = |D^i||D^j| + |D^i||D^k| + |D^k||D^j|`.

**1. The chains in the package (extents 8, `S=64`).** Core:

```python
def sdg(program):                       # Definition 5: In(St) lists the accumulator (Example 7)
    for name, statement in program.statements.items():
        inputs = {a.name for a in statement.operands} | ({name} if statement.reduction else set())
        vertices |= inputs | {name}; edges |= {(s, name) for s in inputs}
    I = {a for a in vertices if not any(t == a for s, t in edges if s != t)}
def subgraph_statement(vertices, edges, chosen):   # Definition 6 with the self-edge excluded from the "computed in H" test
    In = {a for a in vertices - chosen if any((a, b) in edges for b in chosen)}
    self_edges = {b for b in chosen if (b, b) in edges and not any((a, b) in edges for a in chosen - {b})}
report = analyze_io(program, 64)
```

Output (abridged): 2MM `Definition 5 SDG: edges [('A','X'),('B','X'),('C','C'),('D','C'),('X','C'),('X','X')] I = ['A','B','D']`;
`H={C,X}: In=['A','B','D'] preserved self-edges=['X']`; `candidate_groups:
(('X',),('C',),('X','C'))`; `report at S=64: lower_bound=256
claimed=compulsory floor`; `('X',): intensity 4.0 … counts=[(256, 63, 191,
('X',))]`; `('X','C'): data 'i*j + j*k + k*l + i*l' work 'i*l*k*j'
intensity 16.0 budget 128 … counts=[(256, 63, 191, ('X',))]`. 3MM: 7
statements, `H={C,X,Y}: In=['A','B','D','E'] self-edges=['X']`;
`('X','Y','C'): intensity 49.267 budget 320/3`. Chain: `H={X,Z}:
In=['J','K','L','Y'] self-edges=['Z']`; `('X',): branch=constant_intensity
intensity 1.0` (A2 §7.1, qualification 2); `('Y',): counts=[(768, 446, 210,
('X','Y'))]`; `('X','Y'): intensity 5.333 … counts=[(768, 269, 233, ('X','Y'))]`;
`('X','Y','Z'): intensity 64.0 … counts=[(768, -36, 199, ('X','Y'))]`. RI-TK:
`edges [('B','B'),('B','K'),('C','B'),('K','K'),('X','B')]`; `('K',):
intensity 8.0`; `('B','K'): intensity 1024.0 budget 96`.

**1b. Two covers.** RI-TK `('B','K')` over axes `(m,n,i,p,s)`, rows `is, msp,
mn`: cover `(1,1,1)`, $\alpha=3$; the least half-integer cover has weight 3,
since $i$ lies in `is` alone and $p$ in `msp` alone. Chain `('X',)` over `ja,
ka, jka`: cover `(0,0,1)`, $\alpha=1$.

**2. The readings posed to the certified solver.**

```python
def intensity(axes, rows, work):
    incidence = tuple(tuple(int(axis in row) for axis in axes) for row in rows)
    cover = optimal_cover(incidence, [Fraction(int(axis in work)) for axis in axes])   # the work's exponents select the cover
    cap = cover.cap(tuple(Access(f"a{m}", row) for m, row in enumerate(rows)))
    return cover.weights, cover.exponent, [(cap.continuous_budget(c) / c, cap.intensity(c)[1]) for c in (64, 4096)]
```

Output (abridged): `2MM P (work ikl; ij jk ik kl il): weights [0,0,1/2,1/2,1/2]
alpha 3/2: rho=4 / 32`; `L (ijkl; ij jk kl): [1,0,1] alpha 2: rho=64 / 4096`;
`U: four at 1/2, alpha 2: rho=16 / 1024`. `3MM P {X,Y}, {Y,C}, {X,Y,C}: alpha
3/2, rho=4 / 32; U {X,Y,C}: alpha 5/2, rho=49.27 / 2.52e4`. `Chain: X alone
[ja,ka] alpha 2 rho=64; Y alone three at 1/2 rho=4; P {X,Y} [1/3,1/3,1/3,2/3]
alpha 5/3 rho=5.333 / 85.33; L {X,Y} alpha 2 rho=32 / 2048; P {Y,Z} rho=4; P
{X,Y,Z} alpha 5/3 rho=5.333; L and U {X,Y,Z} rho=64 / 4096`. `RI-TK: B alone
rho=4; K alone, union once [imp,mn] alpha 2 rho=64; K at both accesses alpha
3/2 rho=4; P {B,K} rho=64; U {B,K} alpha 3 rho=1024`. `(10) at N=1024, S=64:
2MM P 5.36871e+08 [= 4N^3/sqrt(S)]; L 3.36e+07; U 1.34e+08; (ii) strict
2.68435e+08. 3MM P 8.05e+08 [= 6N^3/sqrt(S)]; U 6.54e+07; (ii) 2.68e+08. chain
P: X N^3/64 + Y N^4/5.333 + Z N^3/5.333 = 2.06377e+11; pin's partition
2.06427e+11; U 1.72e+10; (ii) strict Y alone 2.75e+11; default: no certified
count.`

**3. Figure 2's $St_H$ and 2MM's reading P over the reals.**

```python
def best(work, budget, X, trials=400000):          # feasible random search in log space, j = 1 half the draws
    draw = [max(1.0, 10 ** random.uniform(0, 5)) for _ in range(3)]
    if random.random() < 0.5: draw[2] = 1.0
    if budget(*draw) <= X: top = max(top, work(*draw))
```

Output: `figure's formula, E's face kept (ikj; (i+1)+(k+1)+ij+kj): X=1000:
search 62122 at (252, 246, 1.0); closed form (X-2)^2/16 = 62250; rho = 15.5 /
1023.5 = (S-2)/4`. `Definition 6's letter, no face: search 242683 at (530,
1.6, 281); (X-3)^2/4 = 248502; rho = 61 / 4093 = S-3`. `each vertex once:
248308; (X-2)^2/4 = 249001; rho = 62 = S-2`. `merged nest 2ikj: 487571;
(X-3)^2/2 = 497004; rho = 122 = 2(S-3)`. `Figure 2 prints (S-3)/2: [30.5,
2046.5]`. `2MM reading P at X=10^4: boundary search 176029 at i=40, j=1,
k=79, l=56; interior KKT point (i=k/√2, j=k, l=k√2) work 94252; cover cap
(X/3)^(3/2) = 192450: the boundary branch approaches the cover cap, the KKT
point is not the maximum.`
