# Sequential I/O for tensor contractions

The program specifies which values must be computed. A schedule specifies when to compute them and when to move them between slow and fast memory.

## From indices to values

**Tensor**: A named array with an ordered shape. Two tensors with the same shape and entries can still occupy distinct **logical addresses**.

**Logical address**: A **tensor** identity and an in-range tuple of indices, such as $A_{ik}$. The address stays the same when its value is copied between memories.

**Indexed statement**: A computation specified over an **iteration domain**, with **access maps** for its operands and result and an order for any reduction. For GEMM the statement is $C_{ij}\gets C_{ij}+A_{ik}B_{kj}$, in increasing $k$ for each $(i,j)$.

**Iteration domain**: The set of legal **iteration points** for an **indexed statement**. For an $m\times d$ by $d\times n$ product it is $[m]\times[n]\times[d]$, where $[r]=\{0,\ldots,r-1\}$.

**Iteration point**: The coordinates of one execution of an **indexed statement**. The GEMM point $(i,j,k)$ identifies one multiply–accumulate, not one stored matrix entry.

**Access map**: A map from an **iteration point** to a **logical address**, such as $(i,j,k)\mapsto A_{ik}$.

**Free axis, reduction axis**: Of a statement, the axes its output is indexed by are its free axes (`Program.free_axes`), and the axes it sums over are its reduction axes; a point's coordinates name both. A **box** or a **line** is laid over the free axes, and the spans a box order is offered name reduction axes.

**Projection**: The set of distinct addresses obtained by applying an **access map** to a set of **iteration points**. Varying $j$ while holding $i,k$ fixed leaves the projection onto $A$ a singleton.

**Value version**: The value at a **logical address** after a particular update, or its initial value. Consecutive GEMM updates at $C_{ij}$ produce different versions even when they reuse one accumulator slot.

## Graph views

**Vertex**: A graph element representing a specified object. In the sharing cube every vertex is an update; in the **scalar computational DAG** vertices also represent input values.

**Edge**: A connection between two **vertices**. In the cube an undirected edge labels their shared **logical address**; in the DAG an arrow $u\to v$ means that $v$ consumes a value supplied by $u$.

**Hyperedge**: One relationship incident to a set of **vertices**, rather than necessarily a pair. For example, $A_{00}$ labels one group of eight consumers in the $8\times8$ product; it does not order those consumers or require eight copies of the input.

**Scalar computational DAG**: A directed acyclic graph of scalar inputs and computations, with edges from the source of a **value version** to the update that consumes it. Two updates consuming the same input have a common predecessor; that alone imposes no order between them.

**Symbolic dependence graph** (SDG, SOAP §6): A directed graph with tensors as vertices. An edge from one tensor to another identifies an access by which a statement reads the former to update the latter. An accumulator self-edge represents reading its previous version; individual versions form an acyclic chain in the scalar computational DAG.

**Intermediate**: A tensor produced inside the program that is not a required final output. Its value may pass directly from producer to consumer in fast memory. After its last use it need not be stored.

**Address-sharing hyperedge**: The set of **iteration points** accessing one **logical address**. In the $2\times2$ GEMM cube each such set has two vertices and can be drawn as an ordinary edge; its meaning is shared storage, not a producer–consumer dependency.

## Memory and schedules

**Capacity** ($S$): The maximum number of scalar words simultaneously resident in fast memory, including operands and the accumulator during an update.

**Work**: A count of scalar updates in the specified **iteration domains**: what the program prescribes, whatever the **schedule** executes (see **executed updates**). For MTTKRP, $P$ counts product updates and $W$ consumer updates; the program prescribes $P+W$.

**Traffic** ($Q$): The total number of scalar words loaded from or stored to slow memory by a **schedule**. A second use of a resident word costs no transfer.

**Compulsory traffic** ($Q_0$): The floor imposed by required input reads and final output writes. For dense $C=AB$ with empty fast memory and a fresh zero output, $Q_0=md+dn+mn$; there is no initial read of $C$.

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

**Order**: The sequence of a program's updates without moves. It is legal when every reduction chain receives its steps in the declared order; `replay` rejects any other.

**Group**: A run of an order within which a word stays resident from its first to its last touch, where the **emitter** releases it. A group may contain several statements, and it is not a **phase**. A **statement group** is another thing: a set of statements counted together.

**Emitter**: `emit_moves_for_grouped_updates`, which turns a grouped order into a **trace** by one fixed policy. It loads a word at its first touch in a group. At the last touch it stores an output, a word that a later group reads, or a word the **recomputation rule** protects that has any later touch, and then drops it. A permitted **intermediate** that a later group only defines again is dropped unsaved. A **span** narrows the residency inside a group.

**Span**: The axes of one tensor that must keep their values between one use of a word and the next for it to stay resident; `hold` gives the **emitter** one span per tensor. A word of a spanned tensor is released after a use once its next use in the group differs in an axis of the span, and loaded again there. A tensor without a span stays from first to last touch, so `hold=None` is the emitter's own policy. In MTTKRP `hold={"w": "jk"}` keeps each factor $w[k,l]$ for one $(j,k)$ step: more reads of $w$, and a peak of $r+3$ words in a box of $r$ rows and one column where keeping every $w$ of the column needs $r+N_k+3$ at all extents eight: seven against fifteen at $r=4$.

**Hand schedule**: A **schedule** written for one declaration: its order, its preloads or its **spans** are chosen by hand, and two own their moves outright, the tiled GEMM and the one-extra-read witness. `candidate_schedules` names the hand schedules compared on the MTTKRP path; they are what was tried, not optima.

**Statement order**: All updates of the first statement in its default loop order, then those of the next. Taken as one group it retains each intermediate in fast memory until its last use; taken as one group per statement it stores and releases each one, and the consumer loads it back.

**Materialize**: Store an **intermediate** in slow memory as it is produced and load it back where it is consumed. To retain it is to keep it in fast memory instead; to **recompute** it is to make it again from its inputs.

**Exhaustive search**: Trying every legal **schedule** of a tiny program to find a true minimum. Its cost grows exponentially with the work, so it is a reference for tiny instances only. The search covers the **strict** rule; its orders remain legal under the default rule. Its **compulsory-traffic threshold** holds under the default rule too when each intermediate word feeds at most one **consumer** update, as in fusion. At compulsory traffic no intermediate is stored or loaded. Starting from the final outputs and working backwards, keep the pass supplying each retained update that reads it, or one complete pass for a word that no retained update reads. The resulting strict trace has the same traffic and no larger peak ([note 4, Theorem 3](papers/notes/recomputation.pdf)). A word with several consumers can be made again between their reads, so permission can lower the threshold. A least traffic at any other capacity need not carry over. A result of the search is a **witness**, confirmed by **replay**.

**Spill**: Store a **live value** to slow memory in order to free fast memory, then load it again when it is needed. Dropping a clean input and reading it again costs one read; writing back a value that exists only in fast memory costs a write and a read. Under the **strict** rule a live produced value stays resident or is spilled until its last use; under permission, an **intermediate** may instead be discarded and made again.

**Minimum traffic** ($Q_{\min}(S)$): The least **traffic** among all legal **schedules** at feasible **capacity** $S$. A lower bound applies to every such schedule; a replayed schedule gives an upper bound on this minimum.

**Compulsory-traffic threshold** ($S_0$): The least **capacity** attaining **compulsory traffic**. At a smaller feasible capacity the unavoidable additional traffic is $\Delta(S)=Q_{\min}(S)-Q_0>0$; knowing $S_0$ alone does not determine it.

**Capacity term**: The lower bound on **traffic** that a **phase** count gives at one **capacity**: the compulsory floor or $(X-S)\,(\lceil W/c(X)\rceil-1)-A$, whichever is larger, over integer **projection budgets** $X>S$. $W$ is the **work** counted, $c(X)$ the sum of the exact **work cap** floors at $X$, one per cap, and $A$ the **artificial charges**. It is one certified part of $Q_{\min}(S)$ and names the **traces** it covers; a proof of $\Delta(S)$ may add to it below $S_0$.

**Phase**, or counting phase: A contiguous segment of a **trace** chosen by a counting proof, not by the **schedule**: counting marks from the start of the trace, a new phase starts just before each (X−S+1)th **mark** since the previous cut, so that every phase but the last holds exactly X−S marks. A schedule tile or slab is instead chosen to execute the work, and a **group** is chosen for the **emitter**. The proof bounds the updates one phase can hold and relates its charges back to physical **traffic**.

**Mark**: An event a **phase** count charges: a load, or the first creation of a final output word, paid for by its mandatory store. A mark without a corresponding physical transfer is an **artificial charge** that must be accounted for separately.

**Artificial charge**: A **mark** that no transfer pays for: in the compute-once count, the creation of a projected intermediate, of which there are exactly as many as products when each is made once. The bound subtracts them to return to reads plus writes.

**Entry words**: The words resident in fast memory when a **phase** begins, at most $S$ of them. Together with addresses charged by its marks they give at most $S+(X-S)=X$ distinct charged addresses. A product made and consumed in the phase can be used without its own address being charged.

**Conditional bound**: A lower bound that holds only for the **traces** meeting a stated premise at a stated budget. The phase-local bound of MTTKRP needs every consumed product to be made in its consumer's phase; `phase_local_holds` tests a trace for it, and a strategy label cannot certify it.

**Scope** (`Scope`): The **traces** a count covers, as data on the count rather than a sentence: the **intermediates** a trace outside the **strict rule** must make once (`made_once`), and any phase-local premise with its product and budget (`PhaseLocal`). `Scope.covers` answers whether every legal trace under a rule satisfies the scope, the rule given as the names it permits to repeat: a count covers every trace under a rule when none of `made_once` is permitted and the scope carries no premise. A count with **artificial charges** must name what a trace makes once.

**Mixed count** (`GroupCertificate.mixed`): The phase count of a consumer that bounds its updates of both **supply classes**, each granted the whole budget, the two floors summed. No mark is a product's creation, so it holds for every legal trace under every rule, and a report claims it under a rule that permits the product to repeat, where the compute-once count no longer covers every trace. At MTTKRP `8⁴` and `S=8` it is 1,551 at `X=19`.

**Phase-local count** (`GroupCertificate.phase_local`): The **conditional bound** of a consumer that grants the whole budget to its updates using a **local product** alone. It is carried on the certificate with its **scope** and claimed under no rule; `phase_local_holds` tests a trace for its premise.

**Charged class** (`ChargedClass`, a count's `classes`): The accesses a count charges together under one certified cover, with that cover's floor at the count's budget: a statement's own accesses, a group member's under its own cover, or a consumer's supply class, whose class for a **local product** maps the product's factors through the correspondence that pairs each dimension of the producer's output with the axis of the consumer's read that selects it. A count's `cap` is the sum of its classes' floors, and `last_phase` the work those floors leave to the last counting phase.

**Augmented reads**: Real loads plus the specific creation charges in a **phase** argument. In the GEMM note, the first update of each output address counts as one augmented read without a load; its mandatory final store covers that charge when bounding total **traffic**.

**Projection budget** ($X$): An upper bound on the sum of the specified **projection** sizes. In a **phase** proof, $S$ words at entry plus at most $X-S$ new charges cover those addresses if each was resident, loaded, or charged on creation; they need not all fit simultaneously.

**Computational intensity**: Work per word moved, with work measured here in scalar multiply–accumulate updates. The GEMM **phase** argument bounds updates per *charged* word in a full phase; the last phase can be shorter.

## Boxes, slabs and recomputing

**Box**: A rectangular set of one statement's outputs: for each free axis a set of consecutive indices, clipped at the extent. Its updates, visited reduction step by reduction step in the declared order, form a legal **order** wherever the box lies (`box_updates`).

**Tile**: A **box** processed on its own; tiling is executing a statement box by box. Upstream's tile is a different object: a size for each loop dimension.

**Fused tile**: The reference tile of a **statement group** of two statements, a fused statement: a side on every axis of the pair, from the same solver request as a statement's own tile. Read on the consumer's free axes, it gives the pair's `Group.tile`: the **supplied box** of the consumer that makes the pair's **intermediate** again, since that box alone runs exactly the pair's points. It also cuts one of the consumer's **reduction axes**, the largest after the axis that streams, which the pinned code takes as the reduction axis with the largest side, the first on ties; the family offers that box once. A pair whose intermediate is a final output, or has a reader outside the pair, proposes no box. The family takes a supplied box's sides near it beside those near the member's own tile, so that the reference adds sides and removes none; at MTTKRP `8⁴` and `S=64` that is `i` by five, where the member's own tile gives seven and eight.

**Block** (of a box order, `BoxOrder.reduction_sides`): A run of consecutive **reduction** steps of a **box**, one **group** of the **emitter**: that many values of the one cut reduction axis in each value of the axes outside it, the axes inside it whole, the last clipped at the extent. A partial accumulator is stored at a block's end and loaded by the next, and a **supply** is made in each block, so the cut trades traffic for peak. One axis is cut at a time: a block of two axes at once is no run of consecutive steps, and cutting `j` and `k` by two each would bring a word's steps as 0, 2, 1, 3.

**Box order** (`BoxOrder`): An order that visits one statement's updates **box** by box over its free axes, each box one **group** of the **emitter**, with the other statements in **statement order** around the boxes. A box order may **supply** an **intermediate**, run earlier statements in **lines**, hold **spans** and cut one reduction axis in **blocks**. The report's family tries sides one to four on each free axis and those near a reference tile, a stored box near its statement's own tile and a supplied box near that tile and near the **fused tile** of the pair whose points it runs; each box comes stored, whole and with the statement of each intermediate it alone reads run in lines, and then supplying its intermediate under every span variant.

**Box sequence** (`BoxSequence`): An order that visits each member of a connected group of statements **box** by box in declaration order, one plain **box order** per member, each box a **group** of the **emitter**. The earlier statement's boxes run before the later's, so an **intermediate** the later member reads is stored once at the end of the earlier member's boxes and loaded back by each box whose updates read it. No point repeats, so it belongs to both **strategies**. The report's family offers one per combination of the members' sides (`box_sides`) for each connected group whose every member reduces and has a free axis; a group with a member lacking either gets none, since that member runs whole, as a box order of the other statement runs it. Dense RI-TJ at eight and eight fits three words only by a sequence, at 2,120 transfers.

**Supply** (of a box order): The **intermediate** a box order names that only the boxed statement reads (`box_supplies` lists them). Its statement does not run before the boxes, and each box makes every word of it that its updates read once, right before the first update that reads it, the axes that index it nesting outermost within a step. Making it again needs permission unless no free axis it does not index is cut into several blocks; then the box makes every word once and belongs to the `reuse` **strategy**.

**Line** (of a box order, `BoxOrder.lines`): A run of a statement declared before the boxed one: its whole extent along one of its free axes and one index on each of its other free axes, each line a **group** of the **emitter**. It holds only its own line's words, one update's for a product or one output row's for a statement with a reduction, where the statement as one group holds all it reads across, and it loads again an input that other lines read. A statement with one free axis has no line.

**Empty span**: A **span** of no axes. A word of the tensor stays from first to last touch in its group, as if the tensor were unnamed.

**Rank slab**: In MTTKRP, a set of consecutive columns $l$ of the output $u$; the rank axis $l$ is the one both factors share. Inside a slab each product $x[j,k,l]$ is made at its step and used at once for every row $i$ (`reuse_each_x_across_rows`). A slab one column wide reads $t$ again for each column; a wider slab keeps more words.

**Row block, column block**: The consecutive sets of $r$ rows $i$ and $c$ columns $l$ that tile a MTTKRP output, the last set clipped. Each product belongs to one column and is made once per row block.

**Local product, incoming product**: In a **counting phase** of a consumer, a product made in that phase is local; one made in an earlier phase is incoming, whether it stayed resident or was loaded back. Local updates are bounded through the product's two factors as well, incoming ones through the product itself.

**Cover**: Nonnegative weights on the projections of a domain with total weight at least one on every axis. A cover bounds the size of any set of points by its **work cap**; the least-weight cover is found by a linear program and sets the exponent. With tile exponents $e$ such that $E^{\top}w\ge h$, $Ee\le\mathbf 1$ and $\sum_m w_m=h^{\top}e$ in exact rationals, the cover is a certified pair (`Cover.certify`): by weak duality each side is optimal for its program, which settles the exponent alone, the **work cap**'s constant and a tile attaining it being evaluated separately. A pair failing any test is refused, never repaired, and the certificate of a **report** names the **cover proposer** that answered.

**Work cap** ($\chi(X)$): An upper bound on the work of a point set whose projections sum to at most $X$: $\prod_m (w_mX/\alpha)^{w_m}$ for a **cover** with weights $w_m$ and $\alpha=\sum_m w_m$. Its floor at an integer budget is exact in integer arithmetic; a set attaining it need not exist. The budget of least intensity $\chi(X)/(X-S)$ is $\alpha S/(\alpha-1)$ when $\alpha>1$, and none when $\alpha=1$.

**Cover proposer**: The object at the package's solver seam that answers an incidence matrix and work powers with a **cover**'s weights and the budget exponents of a tile, or `None` when an axis appears in no access. The default enumerates the vertices of the cover problem and its dual exactly and keeps the centroid of each optimal set; an adapter to SciPy's HiGHS sits behind the optional extra `solver`. Nothing a proposer answers is used unchecked: the exact check admits or refuses the pair.

**Stopping rule** (`Stop`): The justification that no **projection budget** past the one returned gives a larger **capacity term**. The *envelope* bounds every count by $W(X-S)/(\chi(X)-k)-A$, non-increasing once $\sum_j C_jX^{\alpha_j-1}(\alpha_jS-(\alpha_j-1)X)\le k$, and stops when that bound has fallen to the best count. Caps that are all linear have a *closed form* when $C(S-1)\ge2k$: the last budget below the work is then a strongest one. Otherwise the right ends of the count's steps are taken until the same affine bound ends the walk. Irrational quantities are enclosed between rationals certified by integer powers; the full scan remains the tests' oracle.

**Strategy**: A named family of candidate orders together with the **certificate** that covers their traces; `reuse` and `recompute` are the two a **report** offers. A report offers `reuse` under every rule, its orders counted under the **strict** rule, and `recompute` when the rule permits some **intermediate**. The `reuse` certificate is read under the strict rule, and its hypotheses state, once per **intermediate**, that the family's traces make it once, which carries the bound to the report's rule; the `recompute` certificate is the report's own, read under the report's rule and covering every trace. A strategy is neither a **recomputation rule** nor a proof.

**Continuous reference** (`SoapReference`): What a pinned upstream record states for one **statement group**, derived from the declaration and never read from a record: the required data and the work, the intensity, the continuous budget, the tile and the leading traffic term, each irrational quantity enclosed between certified rationals. `recorded_data` is the semantic data, one entry per array and access, which the pinned code's simplification keeps wherever the declaration settles every access. `beyond` is `None` there and otherwise names what the pinned pass may state instead: for a consumer that reads an intermediate under a loop its read does not index, or a statement of a scalar output. An explanation repeats the clause beside the data, and the reproduction chooses the references it compares by the field.

**Report**: The result of `analyze_io`: a declaration, a **capacity** and a snapshot of the **recomputation rule**, with a lower bound (the **compulsory traffic** or the strongest **capacity term** holding for every trace under the rule, whichever is larger), its explanation and **certificate**, the continuous SOAP reference of each statement, and **candidates** on request. Producing it enumerates no point, trace or value.

**Statement group** (`Group`, `candidate_groups`): A set of statements whose points one **phase** count counts together. Each statement alone and each connected set of statements is a candidate group of a declaration. A group of several statements, a merged group in the pinned code's terms, is counted under the sum of its members' caps at one budget, a tighter shared cap being possible at the price of a share fixed in advance, and takes the reference of the fused statement, which omits an intermediate that only the group reads. Its counts bound the whole program, so the counts of overlapping groups are combined by maximum, never summed.

**Fallback**: The order every declaration supports, **statement order** with release between statements. A report identifies it as a fallback when no order derived from the declaration is available; it is the first order a **strategy** tries and breaks ties in favour of.

**Candidate**: An order a report generated and counted without values, with its measured reads, writes, **peak** and **executed updates**. Among fitting candidates the report selects the least traffic, then peak, then executed updates, then supplied order: the best in the supplied family, which is not a proof that no cheaper legal **schedule** exists. A fresh **trace** of the selection is made on each request.

**Miss**: A generated **candidate** whose **peak** exceeds the **capacity**, reported with the words resident at that peak and the operation that reached it. A miss shows that this candidate did not fit; a report with no fitting candidate is a no-fit result, not a proof of infeasibility.

**Infeasible**: A **capacity** below the number of distinct words that some prescribed update needs. No legal **schedule** exists because every prescribed update must execute; the report names that update and its words. An order that happens to need more words is not such a proof.

**Recompute**: Make a produced word again in a later **pass** after loading its inputs again, instead of storing it or keeping it resident; legal only under permission, which the **recomputation rule** grants. The MTTKRP box recompute makes $x[j,k,l]$ at each step and column of a box and at once updates that column's rows (`recompute_x_in_box`); no $x$ is stored or loaded. A box of all rows makes each product once, so every rule accepts it.

**Product, factor, producer, consumer**: In MTTKRP the product is the intermediate $x[j,k,l]=v[j,l]\,w[k,l]$, made from the factors $v$ and $w$ in one update. The statement that writes a tensor is its producer; a statement that reads it is a consumer.

**Streaming dimension**: Of a SOAP tile, the one dimension that is not tiled. The pinned code chooses the reduction dimension with the largest tile, the first on ties; the recorded MTTKRP tile streams $j$ and tiles $i$, $k$ and $l$. It fixes sizes, not a loop order: the pinned estimator generates no nest from it.

## Distribution terminology (Deinsum, §V)

**Iteration distribution**: An assignment of **iteration points** to blocks and blocks to processes; a point has an offset within its block. Projecting the points assigned to a process through the statement's **access maps** identifies the addresses that process needs.

**Data placement**: The locations of the copies of tensor values. If two processes require the same $A_{ik}$, their **iteration distribution** explains the shared demand; **data placement** specifies where the copies reside.
