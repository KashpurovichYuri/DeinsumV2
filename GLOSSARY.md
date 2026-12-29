# Sequential I/O for tensor contractions

The program specifies which values must be computed. A schedule specifies when to compute them and when to move them between slow and fast memory.

## From indices to values

**Tensor**: A named array with an ordered shape. Two tensors with the same shape and entries can still occupy distinct **logical addresses**.

**Logical address**: A **tensor** identity and an in-range tuple of indices, such as $A_{ik}$. The address stays the same when its value is copied between memories.

**Indexed statement**: A computation specified over an **iteration domain**, with **access maps** for its operands and result and an order for any reduction. For GEMM the statement is $C_{ij}\gets C_{ij}+A_{ik}B_{kj}$, in increasing $k$ for each $(i,j)$.

**Function**: The pure callable a general **indexed statement** applies to its operands' values at each update, `function(*operands)`; the I/O analysis never inspects it and numerical **replay** applies it in exact arithmetic. A statement without one is the n-ary multiply–accumulate `previous + ∏ operands`, which reads its accumulator implicitly. With one the statement assigns, replacing the address's **value version**, unless the output's **access** is among the operands: the statement then *lists* its output, and that operand reads the version before the update, the previous step's value or, at the first step, the free zero of a fresh array or the input value of one **updated in place**. A function that reduces without listing its output is refused, since every step but the last would be overwritten.

**Iteration domain**: The set of legal **iteration points** for an **indexed statement**. For an $m\times d$ by $d\times n$ product it is $[m]\times[n]\times[d]$, where $[r]=\{0,\ldots,r-1\}$; a **domain rule** makes it a ruled domain, an axis running between bounds in the loops around it.

**Domain rule**: Per axis of a statement, a lower and an upper bound, half-open and cut to the extent, each an integer or a sum of the axes around it in the loop order, of extents and of constants, as `k < i+1` or `1 <= i < I-1`. A rule naming its own axis or an inner one is no loop nest and is refused. Without a rule an axis runs over its extent, so the domain is rectangular. Work, an address's chain and a read's uses over a ruled domain are counted in closed form, never by visiting updates. An access's image (`Program.image_size`) is the **projection** of the domain onto the axes the access selects, taken by eliminating the other axes from the innermost outward and counted in closed form; where a condition naming two axes is no bound on either, the image is enumerated address by address and `Program.enumerated_images` lists the access. The compulsory floor's unions and differences of images are inclusion and exclusion over intersections, each counted over one copy of a domain per access, written in the array's coordinates; where a count is refused, a union splits into more terms than a budget, or a statement that assigns reads, through another access, the address it writes, the array is visited address by address instead, exact either way, and `Program.enumerated_images` lists the accesses whose images the visit counted.

**Loop order**: The order in which a statement's **points** come: by default the axes in the order the extents are bound, the reduction axes taking their places in their declared order, or else the `order` the statement declares. A rule is read against it, and the chain of an address is its updates in it.

**Iteration point**: The coordinates of one execution of an **indexed statement**. The GEMM point $(i,j,k)$ identifies one multiply–accumulate, not one stored matrix entry.

**Access map**: A map from an **iteration point** to a **logical address**, such as $(i,j,k)\mapsto A_{ik}$.

**Component**: One part of an **access map**, an `Access`: a selection of one loop coordinate per tensor dimension, with one **offset** per dimension. A statement reads each operand through one component, in the order it declares them; a statement reading one array at two positions, as $A[i]$ and $A[i+1]$, lists two components of it. The output is written through one component, listed again among the operands when a statement with a **function** reads the address it writes. `incidence` has a row per component and `symbolic_graph` an edge per reading component.

**Offset**: The integer a **component** adds to the coordinate it selects on one tensor dimension, as `I[i+1]` adds one on `i`; zero on every dimension unless given. Every access of every array must lie inside the array at every point of the domain, which the least and greatest coordinate each axis takes over the domain decide without a visit, counted in closed form over a ruled domain too; one that leaves it is refused, naming the access, where the paper counts the translated access as a vertex (restatement §5.6). An array some access **offsets** has its shape stated once by the caller (`Program`'s `shapes`); an array none does has the extents of its axes.

**Free axis, reduction axis**: Of a statement, the axes its output is indexed by are its free axes (`Program.free_axes`), and the axes it sums over are its reduction axes; a point's coordinates name both. A **box** or a **line** is laid over the free axes, and the spans a box order is offered name reduction axes.

**Projection**: The set of distinct addresses obtained by applying an **access map** to a set of **iteration points**. Varying $j$ while holding $i,k$ fixed leaves the projection onto $A$ a singleton.

**Value version**: The value at a **logical address** after a particular update, or its initial value. Consecutive GEMM updates at $C_{ij}$ produce different versions even when they reuse one accumulator slot.

**Chain** (of an address): The address's updates in the **loop order** restricted to the reduction axes, each producing one **value version**; `chain_length` counts them and may give none, where the address keeps version 0. A reduction step is a position in the chain, and `producer` names the update at a position.

**Update in place**: A statement's writing of an array that is a program input and is named in `Program`'s `in_place`: the first **value version** of each address it writes is the input's value, read once by the first update needing it, where a fresh result's first version is the free zero and costs no read. Such an array is an input, never an **intermediate**, and no **recomputation rule** permits it to be made again. An address of it that no update writes keeps its input value, where every address of a fresh array is written by some update. An update of an address waits for every reader of that address's first version in **canonical order**.

**Same-statement read**: A statement's read of the array it writes through another access than its listed output, as a stencil in time reads the step before or an update in place reads a factor its own earlier steps have updated (`Program.same_statement_reads`). Each such read sees the last update of its address before the reader in the **loop order**, or the input word where none precedes it (`sources`). A declaration is refused exactly where some reader precedes the first update of the address it reads, which would see the input where the statement writes the address later: decided by counts on the affine structure, the address's first update being the least point of its **chain** in loop order, followed axis by axis, against which the readers of the address's fibre through the read access are counted. A reader that is itself the address's first update reads version 0 as a listed output does. Where the bounds cannot be ordered to place the one against the other, the read is refused by name with them. The report names "a same-statement read" among the features whose capacity term it does not derive, and offers no box for the statement.

## Graph views

**Vertex**: A graph element representing a specified object. In the sharing cube every vertex is an update; in the **scalar computational DAG** vertices also represent input values.

**Edge**: A connection between two **vertices**. In the cube an undirected edge labels their shared **logical address**; in the DAG an arrow $u\to v$ means that $v$ consumes a value supplied by $u$.

**Hyperedge**: One relationship incident to a set of **vertices**, rather than necessarily a pair. For example, $A_{00}$ labels one group of eight consumers in the $8\times8$ product; it does not order those consumers or require eight copies of the input.

**Scalar computational DAG**: A directed acyclic graph of scalar inputs and computations, with edges from the source of a **value version** to the update that consumes it. Two updates consuming the same input have a common predecessor; that alone imposes no order between them.

**Symbolic dependence graph** (SDG, SOAP §6): A directed graph with tensors as vertices. An edge from one tensor to another identifies an access by which a statement reads the former to update the latter. An accumulator self-edge represents reading its previous version; individual versions form an acyclic chain in the scalar computational DAG.

**Intermediate**: A tensor produced inside the program that is neither a required final output nor a program input. An array a statement **updates in place** is written inside the program, but is an input. An intermediate's value may pass directly from producer to consumer in fast memory. After its last use it need not be stored.

**Address-sharing hyperedge**: The set of **iteration points** accessing one **logical address**. In the $2\times2$ GEMM cube each such set has two vertices and can be drawn as an ordinary edge; its meaning is shared storage, not a producer–consumer dependency.

## Memory and schedules

**Capacity** ($S$): The maximum number of scalar words simultaneously resident in fast memory, including operands and the accumulator during an update.

**Work**: A count of scalar updates in the specified **iteration domains**: what the program prescribes, whatever the **schedule** executes (see **executed updates**). For MTTKRP, $P$ counts product updates and $W$ consumer updates; the program prescribes $P+W$.

**Traffic** ($Q$): The total number of scalar words loaded from or stored to slow memory by a **schedule**. A second use of a resident word costs no transfer.

**Compulsory traffic** ($Q_0$): The floor imposed by required input reads and final output writes, counted in addresses: each **logical address** of an input that some read names at **value version** 0 costs one read (a statement that assigns overwrites without reading), and each address of a final output that some update writes costs one store, so an array **updated in place** leaves its unwritten addresses in slow memory. An input read in part is charged for the addresses read alone and an **intermediate** for nothing; where every array is read and written whole the floor is the sizes of the inputs and outputs. For dense $C=AB$ with empty fast memory and a fresh zero output, $Q_0=md+dn+mn$; there is no initial read of $C$.

**Live value**: A **value version** that has been produced or supplied and is still needed for a use or a final store. A live value can be spilled; at **compulsory traffic**, a once-read input must remain resident from its first through its last use.

**Schedule**: A legal ordering of updates and memory moves, including the choice of which words to keep resident. A witness for a traffic or capacity claim is a concrete schedule that attains it.

**Recomputation rule**: The permission under which a **replay** accepts a **schedule**: which produced tensors may have more than one **pass**. The **strict** rule (`False`) permits none, so every point runs at most once. The **default** rule (`True`) permits every **intermediate**. A mapping permits only the intermediates it maps to `True`. A final output is computed once under every rule.

**Pass**: One run of a produced word's ordered reduction chain, from its free zero up to some step. The first pass is prescribed. A later pass is legal only under permission for that tensor; it restarts at step 0 or continues a saved prefix. A consumer always reads the final **value version**.

**Executed updates**: The number of points a **schedule** executed, later **passes** included (`Replay.updates`). **Work** counts prescribed points; the difference is repeated work.

**Replay**: The independent check of one explicit **schedule** under a **recomputation rule**. It executes the moves and updates in order, recomputes the outputs, counts reads, writes and **executed updates**, tracks the peak occupancy, and raises an error at the first illegality. Without inputs it checks legality and counts only, returning no outputs. It never searches: given one trace and a rule, it answers whether it is valid and what it costs.

**Trace**: A proposed **schedule** as an explicit sequence of **moves** and updates: the object `replay` checks. A trace it accepts is a schedule; one it rejects stops at its first illegality.

**Move**: One memory operation on one word. A load copies a slow word into a free fast slot, a store copies a fast word into its slow slot, and a drop releases a fast slot without a transfer. Loads and stores are the **traffic**; drops and updates transfer nothing.

**Resident**: Held in a fast-memory slot, from its load or its creation by an update until its drop. The **capacity** bounds the resident words.

**Peak**: The most words resident at any one moment of a trace (`Replay.peak`). A trace needs its peak in words and fits a capacity $S$ when the peak is at most $S$. A trace that does not fit is reported as such at that capacity, not with the **traffic** it would have at a larger one.

**Canonical order**: **Statement order**, each statement in its loop order. It fixes which **value version** each read names, and which readers of a version an **update in place** waits for.

**Order**: The sequence of a program's updates without moves. It is legal when every reduction chain receives its steps in the declared order and no update overwrites a **value version** that a reader of it in **canonical order** still needs, unless a permitted **intermediate** runs a new **pass** before that reader runs, the reader then taking its final version (see **Pass**); `replay` rejects any other.

**Group**: A run of an order within which a word stays resident from its first to its last touch, where the **emitter** releases it. A group may contain several statements, and it is not a **phase**. A **statement group** is another thing: a set of statements counted together.

**Emitter**: `emit_moves_for_grouped_updates`, which turns a grouped order into a **trace** by one fixed policy. It loads a word at its first touch in a group. At the last touch it stores an output, a word that a later group reads, or a word the **recomputation rule** protects that has any later touch, and then drops it. A permitted **intermediate** that a later group only defines again is dropped unsaved. A **span** narrows the residency inside a group.

**Span**: The axes of one tensor that must keep their values between one use of a word and the next for it to stay resident; `hold` gives the **emitter** one span per tensor. A word of a spanned tensor is released after a use once its next use in the group differs in an axis of the span, and loaded again there. A tensor without a span stays from first to last touch, so `hold=None` is the emitter's own policy. In MTTKRP `hold={"w": "jk"}` keeps each factor $w[k,l]$ for one $(j,k)$ step: more reads of $w$, and a peak of $r+3$ words in a box of $r$ rows and one column where keeping every $w$ of the column needs $r+N_k+3$ at all extents eight: seven against fifteen at $r=4$.

**Hand schedule**: A **schedule** written for one declaration: its order, its preloads or its **spans** are chosen by hand, and two own their moves outright, the tiled GEMM and the one-extra-read witness. `candidate_schedules` names the hand schedules compared on the MTTKRP path; they are what was tried, not optima.

**Statement order**: All updates of the first statement in its default loop order, then those of the next; as such it is the **canonical order**. Taken as one group it retains each intermediate in fast memory until its last use; taken as one group per statement it stores and releases each one, and the consumer loads it back.

**Materialize**: Store an **intermediate** in slow memory as it is produced and load it back where it is consumed. To retain it is to keep it in fast memory instead; to **recompute** it is to make it again from its inputs.

**Exhaustive search**: Trying every legal **schedule** of a tiny program to find a true minimum. Its cost grows exponentially with the work, so it is a reference for tiny instances only. The search covers the **strict** rule; its orders remain legal under the default rule. Its **compulsory-traffic threshold** holds under the default rule too when each intermediate word feeds at most one **consumer** update, as in fusion. At compulsory traffic no intermediate is stored or loaded. Starting from the final outputs and working backwards, keep the pass supplying each retained update that reads it, or one complete pass for a word that no retained update reads. The resulting strict trace has the same traffic and no larger peak ([note 4, Theorem 3](papers/notes/recomputation.pdf)). A word with several consumers can be made again between their reads, so permission can lower the threshold. A least traffic at any other capacity need not carry over. A result of the search is a **witness**, confirmed by **replay**.

**Spill**: Store a **live value** to slow memory in order to free fast memory, then load it again when it is needed. Dropping a clean input and reading it again costs one read; writing back a value that exists only in fast memory costs a write and a read. Under the **strict** rule a live produced value stays resident or is spilled until its last use; under permission, an **intermediate** may instead be discarded and made again.

**Minimum traffic** ($Q_{\min}(S)$): The least **traffic** among all legal **schedules** at feasible **capacity** $S$. A lower bound applies to every such schedule; a replayed schedule gives an upper bound on this minimum.

**Compulsory-traffic threshold** ($S_0$): The least **capacity** attaining **compulsory traffic**. At a smaller feasible capacity the unavoidable additional traffic is $\Delta(S)=Q_{\min}(S)-Q_0>0$; knowing $S_0$ alone does not determine it.

**Capacity term** (`PhaseBound.term`): The lower bound $(X-S)\,(\lceil W/c(X)\rceil-1)-A$ on **traffic** from a **phase** count, before the compulsory floor raises it. $W$ is the **work** counted, $c(X)>0$ the sum of the exact **work cap** floors at $X$, and $A$ the **artificial charges**. Unless $X$ is specified, maximize the term over integer **projection budgets** $X>S$. `PhaseBound.value` is the larger of that term and compulsory traffic, in the count's **scope**.

**Phase**, or counting phase: A contiguous segment of a **trace** chosen by a counting proof, not by the **schedule**: counting marks from the start of the trace, a new phase starts just before each (X−S+1)th **mark** since the previous cut, so that every phase but the last holds exactly X−S marks. A schedule tile or slab is instead chosen to execute the work, and a **group** is chosen for the **emitter**. The proof bounds the updates one phase can hold and relates its charges back to physical **traffic**.

**Mark**: An event a **phase** count charges: a load, or the first creation of a final output word, paid for by its mandatory store. A mark without a corresponding physical transfer is an **artificial charge** that must be accounted for separately.

**Artificial charge**: A **mark** that no transfer pays for: in the compute-once count, the creation of a projected intermediate, of which there are exactly as many as products when each is made once. The bound subtracts them to return to reads plus writes.

**Entry words**: The words resident in fast memory when a **phase** begins, at most $S$ of them. Together with addresses charged by its marks they give at most $S+(X-S)=X$ distinct charged addresses. A product made and consumed in the phase can be used without its own address being charged.

**Conditional bound**: A lower bound that holds only for the **traces** meeting a stated premise at a stated budget. The phase-local bound of MTTKRP needs every consumed product to be made in its consumer's phase; `phase_local_holds` tests a trace for it, and a strategy label cannot certify it.

**Scope** (`Scope`): The **traces** a count covers, as data on the count rather than a sentence: the **intermediates** a trace outside the **strict rule** must make once (`made_once`), and any phase-local premise with its product and budget (`PhaseLocal`). `Scope.covers` answers whether every legal trace under a rule satisfies the scope, the rule given as the names it permits to repeat: a count covers every trace under a rule when none of `made_once` is permitted and the scope carries no premise. A count with **artificial charges** must name what a trace makes once.

**Mixed count** (`GroupCertificate.mixed`): The phase count of a consumer that bounds its updates of both **supply classes**, each granted the whole budget, the two floors summed. No mark is a product's creation, so it holds for every legal trace under every rule. It competes with the compulsory floor and the other applicable counts even when the rule permits the product to repeat. At MTTKRP `8⁴` and `S=8` it is 1,551 at `X=19`.

**Phase-local count** (`GroupCertificate.phase_local`): The **conditional bound** of a consumer that grants the whole budget to its updates using a **local product** alone. It is carried on the certificate with its **scope** and claimed under no rule; `phase_local_holds` tests a trace for its premise.

**Charged class** (`ChargedClass`, a count's `classes`): The accesses (`roles`) charged together under a single cover. `cover.weights` weights the accesses; `charged` sums those weights per tensor within the class to budget the union of its addresses. For a **local product**, `correspondence` pairs each producer output dimension with the consumer axis that selects it. A count's `cap` sums the class floors. `last_phase` is the work left after filling the counted full phases to that cap, not a measured phase size.

**Augmented reads**: Real loads plus the specific creation charges in a **phase** argument. In the GEMM note, the first update of each output address counts as one augmented read without a load; its mandatory final store covers that charge when bounding total **traffic**.

**Projection budget** ($X$): An upper bound on the sum of the specified **projection** sizes. In a **phase** proof, $S$ words at entry plus at most $X-S$ new charges cover those addresses if each was resident, loaded, or charged on creation; they need not all fit simultaneously.

**Computational intensity**: Work per word moved, with work measured here in scalar multiply–accumulate updates. The GEMM **phase** argument bounds updates per *charged* word in a full phase; the last phase can be shorter.

## Boxes, slabs and recomputing

**Box**: A rectangular set of one statement's outputs: for each free axis a set of consecutive indices, clipped at the extent. Its updates, visited reduction step by reduction step in the declared order, form a legal **order** wherever the box lies (`box_updates`).

**Tile**: A **box** processed on its own; tiling is executing a statement box by box. Upstream's tile is a different object: a size for each loop dimension.

**Fused tile**: The reference tile of a **statement group** of two statements, with a side on every axis of the pair. Its consumer's free axes give the shape of `Group.tile`, a **supplied box** that makes the pair's **intermediate**. A pair whose intermediate is a final output or has a reader outside the pair proposes no box. A supplied box tries sides near both the fused tile and the member's own tile; at MTTKRP `8⁴` and `S=64` this adds `i` by five to the member's seven and eight. After choosing the **streaming dimension**, the next largest reduction side can also give one **block** order without span variants, alongside the ordinary uncut boxes. The family offers each only under a rule that allows its executed updates.

**Block** (of a box order, `BoxOrder.reduction_sides`): A run of consecutive **reduction** steps of a **box**, one **group** of the **emitter**. Take the specified number of values along one axis for each tuple of indices declared before it, keeping the axes after it whole. Clip the last run at the extent. A partial accumulator is stored at a block's end and loaded by the next, and a **supply** is made in each block, so the cut trades traffic for peak. For a derived order, try a partial side above one. A full side gives the same runs as taking one value of the nearest preceding axis of extent greater than one. With no such axis the run is the entire reduction, already offered uncut. For example, in `jkhm` with `k` of extent two, `k` by two and `j` by one describe identical blocks.

**Box order** (`BoxOrder`): An order that visits one statement's updates **box** by box over its free axes, each box one **group** of the **emitter**, with the other statements in **statement order** around the boxes. A box order may **supply** an **intermediate**, run earlier statements in **lines**, hold **spans** and cut one reduction axis in **blocks**. The report's family tries sides one to four on each free axis and those near a reference tile, a stored box near its statement's own tile and a supplied box near that tile and near the **fused tile** of the pair whose points it runs; each box comes stored, whole and with the statement of each intermediate it alone reads run in lines, and then supplying its intermediate under every span variant.

**Box sequence** (`BoxSequence`): An order that boxes each member of a connected group of statements in declaration order, leaving nonmembers whole in their declared positions. The report tries every combination of plain member boxes (`box_sides`) when every member reduces and has a free axis. Each box is a **group** of the **emitter**. No point repeats. For dense RI-TJ at eight auxiliaries and eight AOs the family's only fit at three words is a sequence, at 2,120 transfers.

**Supply** (of a box order): An **intermediate** read only by the boxed statement (`box_supplies`). Each emitter group makes each needed word just before its first read in either operand. `makes_once` holds when every axis split across groups appears at the same tensor dimension in all supply reads. These splits include outer axes of a reduction cut. Otherwise the rule must permit this particular supply to repeat.

**Line** (of a box order, `BoxOrder.lines`): A run of a statement declared before the boxed one: its whole extent along one of its free axes and one index on each of its other free axes, each line a **group** of the **emitter**. It holds only its own line's words, one update's for a product or one output row's for a statement with a reduction, where the statement as one group holds all it reads across, and it loads again an input that other lines read. A statement with one free axis has no line.

**Empty span**: A **span** of no axes. A word of the tensor stays from first to last touch in its group, as if the tensor were unnamed.

**Rank slab**: In MTTKRP, a set of consecutive columns $l$ of the output $u$; the rank axis $l$ is the one both factors share. Inside a slab each product $x[j,k,l]$ is made at its step and used at once for every row $i$ (`reuse_each_x_across_rows`). A slab one column wide reads $t$ again for each column; a wider slab keeps more words.

**Row block, column block**: The consecutive sets of $r$ rows $i$ and $c$ columns $l$ that tile a MTTKRP output, the last set clipped. Each product belongs to one column and is made once per row block.

**Local product, incoming product**: In a **counting phase** of a consumer, a product made in that phase is local; one made in an earlier phase is incoming, whether it stayed resident or was loaded back. Local updates are bounded through the product's two factors as well, incoming ones through the product itself.

**Cover**: Nonnegative weights on the projections of a domain with total weight at least one on every axis. A cover bounds the size of any set of points by its **work cap**; the least-weight cover is found by a linear program and sets the exponent. With tile exponents $e$ such that $E^{\top}w\ge h$, $Ee\le\mathbf 1$ and $\sum_m w_m=h^{\top}e$ in exact rationals, the cover is a certified pair (`Cover.certify`): by weak duality each side is optimal for its program, which settles the exponent alone, the **work cap**'s constant and a tile attaining it being evaluated separately. A pair failing any test is refused, never repaired, and the certificate of a **report** names the **cover proposer** that answered.

**Work cap** ($\chi(X)$): An upper bound on the work of a point set whose projections sum to at most $X$: $\prod_m (w_mX/\alpha)^{w_m}$ for a **cover** with weights $w_m$ and $\alpha=\sum_m w_m$. Its floor at an integer budget is exact in integer arithmetic; a set attaining it need not exist. The budget of least intensity $\chi(X)/(X-S)$ is $\alpha S/(\alpha-1)$ when $\alpha>1$, and none when $\alpha=1$.

**Cover proposer**: The object at the package's solver seam that answers an incidence matrix and work powers with a **cover**'s weights and the budget exponents of a tile, or `None` when an axis appears in no access. The default enumerates the vertices of the cover problem and its dual exactly and keeps the centroid of each optimal set; an adapter to SciPy's HiGHS sits behind the optional extra `solver`. Nothing a proposer answers is used unchecked: the exact check admits or refuses the pair.

**Stopping rule** (`Stop`): The reason an integer budget search can end. `through` is the stopping budget; `PhaseBound.budget` is the chosen one. `evaluated` counts budgets whose **capacity term** was computed, excluding zero-cap probes for positive work and a right end used only to stop. A stated budget makes no optimality claim. For $k$ caps with sum $\chi(X)>k$, the *envelope* $W(X-S)/(\chi(X)-k)-A$ is non-increasing once $\sum_j C_jX^{\alpha_j-1}(\alpha_jS-(\alpha_j-1)X)\le k$. The search can stop when this upper bound falls to the best **capacity term**. For linear caps, $C=\sum_j C_j$ and $C(S-1)\ge2k$ give a closed form if the last budget below the work exceeds $S$. Otherwise visit step right ends until an affine estimate rules out improvement or the steps run out. [Proof](papers/notes/certified-covers.pdf).

**Strategy**: A named family of candidate orders together with the **certificate** that covers their traces; `reuse` and `recompute` are the two a **report** offers. A report offers `reuse` under every rule, its orders counted under the **strict** rule, and `recompute` when the rule permits some **intermediate**. The `reuse` certificate is read under the strict rule, and its hypotheses state, once per **intermediate**, that the family's traces make it once, which carries the bound to the report's rule; the `recompute` certificate is the report's `bounds`, read under the report's rule and covering every trace, including at a capacity where nothing runs. A strategy is neither a **recomputation rule** nor a proof.

**Continuous reference** (`SoapReference`): A comparison derived from a **statement group**'s declaration, never read from an upstream record. It gives the required data and work and, where available, intensity, continuous budget, tile and leading traffic term. Irrational quantities are enclosed between certified rationals. `inner_tile` requires separate tensor shares, positive weights and equality sides at least one, before clipping to extents. `recorded_data` applies the pinned simplification to the semantic data. `beyond` names what the pass may state instead where the declaration cannot settle it. Neither the reference nor its tile certifies a finite schedule.

**Report**: The result of `analyze_io`: a declaration, a **capacity** and a snapshot of the **recomputation rule**, with its explanation and **certificate**, the continuous SOAP reference of each statement, and **candidates** on request. Producing it enumerates no point, trace or value. `bounds` is the counts' **certificate**, the **compulsory traffic** or the strongest **capacity term** holding for every trace under the rule, whichever is larger, and it never moves. `certificate` and its `lower_bound` move: they are the counts' until the counting has shown that nothing fits at the capacity, and the compulsory traffic alone once it has, or once the declaration alone shows it, the certificate naming the evidence in `no_trace`. The evidence is the update that cannot fit, which the declaration alone shows, or, once the candidates have been counted over every strategy and no trace of the family fits, the **miss** of least peak, which says nothing of a trace outside the family. The number may therefore fall after `candidate()` is counted, where the counts stood above the floor; the phase counts stay in `bounds` as bounds for the capacities where a trace exists.

**Statement group** (`Group`, `candidate_groups`): Each statement alone and each connected set of statements is a candidate group. A group of several takes the reference of the fused statement, omitting intermediates that only the group reads. Its **phase** count sums the members' caps, granting each the whole budget. A tighter joint cap must allow all possible allocations, including shared addresses. Within their **scope**, group counts bound the whole program; combine them by maximum, never by summing their transfer counts.

**Fallback**: The order every declaration supports, **statement order** with release between statements. A report identifies it as a fallback when no order derived from the declaration is available; it is the first order a **strategy** tries and breaks ties in favour of.

**Candidate**: An order a report generated and counted without values, with its measured reads, writes, **peak** and **executed updates**. Among fitting candidates the report selects the least traffic, then peak, then executed updates, then supplied order: the best in the supplied family, which is not a proof that no cheaper legal **schedule** exists. A fresh **trace** of the selection is made on each request.

**Miss**: A legal order whose **peak** exceeds the **capacity**. `Miss.counted` holds the peak, the resident words and the operation first reaching it. The order has no measured cost at that capacity. `NoFit` collects such misses; it cannot prove infeasibility.

**Infeasible**: A **capacity** below the number of distinct words that some prescribed update needs. No legal **schedule** exists because every prescribed update must execute; the report names that update and its words. An order that happens to need more words is not such a proof.

**Recompute**: Make a produced word again in a later **pass** after loading its inputs again, instead of storing it or keeping it resident; legal only under permission, which the **recomputation rule** grants. The MTTKRP box recompute makes $x[j,k,l]$ at each step and column of a box and at once updates that column's rows (`recompute_x_in_box`); no $x$ is stored or loaded. A box of all rows makes each product once, so every rule accepts it.

**Product, factor, producer, consumer**: In MTTKRP the product is the intermediate $x[j,k,l]=v[j,l]\,w[k,l]$, made from the factors $v$ and $w$ in one update. The statement that writes a tensor is its producer; a statement that reads it is a consumer.

**Streaming dimension**: The axis left untiled in a continuous SOAP reference. With reductions, pinned `SoapStatement.create_schedule` sets non-reduction lengths to one before taking the first maximum in solver order at `Ss = 100`. A free axis can therefore win a tie at one. Both recorded MTTKRP reductions tie on $j,k$ and stream $j$. The package ranks only reduction axes by the upper ends of the certified enclosures at the report's own capacity, breaking ties in declared reduction order. It clips for execution after ranking. The pinned estimator rounds and clips a different object, the local domain derived from the outer tile. Streaming fixes no scalar loop order: the package's consecutive blocks split a streamed axis into single values only when it varies outside the proposed block.

## Distribution terminology (Deinsum, §V)

**Iteration distribution**: An assignment of **iteration points** to blocks and blocks to processes; a point has an offset within its block. Projecting the points assigned to a process through the statement's **access maps** identifies the addresses that process needs.

**Data placement**: The locations of the copies of tensor values. If two processes require the same $A_{ik}$, their **iteration distribution** explains the shared demand; **data placement** specifies where the copies reside.
