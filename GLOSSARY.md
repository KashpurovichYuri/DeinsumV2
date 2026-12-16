# Sequential I/O for tensor contractions

The program specifies which values must be computed. A schedule specifies when to compute them and when to move them between slow and fast memory.

## From indices to values

**Tensor**: A named array with an ordered shape. Two tensors with the same shape and entries can still occupy distinct **logical addresses**.

**Logical address**: A **tensor** identity and an in-range tuple of indices, such as $A_{ik}$. The address stays the same when its value is copied between memories.

**Indexed statement**: A computation specified over an **iteration domain**, with **access maps** for its operands and result and an order for any reduction. For GEMM the statement is $C_{ij}\gets C_{ij}+A_{ik}B_{kj}$, in increasing $k$ for each $(i,j)$.

**Iteration domain**: The set of legal **iteration points** for an **indexed statement**. For an $m\times d$ by $d\times n$ product it is $[m]\times[n]\times[d]$, where $[r]=\{0,\ldots,r-1\}$.

**Iteration point**: The coordinates of one execution of an **indexed statement**. The GEMM point $(i,j,k)$ identifies one multiply–accumulate, not one stored matrix entry.

**Access map**: A map from an **iteration point** to a **logical address**, such as $(i,j,k)\mapsto A_{ik}$.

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

**Replay**: The independent check of one explicit **schedule** under a **recomputation rule**. It executes the moves and updates in order, recomputes the outputs, counts reads, writes and **executed updates**, tracks the peak occupancy, and raises an error at the first illegality. It never searches: given one trace and a rule, it answers whether it is valid and what it costs.

**Exhaustive search**: Trying every legal **schedule** of a tiny program to find a true minimum. Its cost grows exponentially with the work, so it is a reference for tiny instances only. The search covers the **strict** rule; its orders remain legal under the default rule, but its minima are not minima there. A result of the search is a **witness**, confirmed by **replay**.

**Spill**: Store a **live value** to slow memory in order to free fast memory, then load it again when it is needed. Dropping a clean input and reading it again costs one read; writing back a value that exists only in fast memory costs a write and a read. Under the **strict** rule a live produced value stays resident or is spilled until its last use; under permission, an **intermediate** may instead be discarded and made again.

**Minimum traffic** ($Q_{\min}(S)$): The least **traffic** among all legal **schedules** at feasible **capacity** $S$. A lower bound applies to every such schedule; a replayed schedule gives an upper bound on this minimum.

**Compulsory-traffic threshold** ($S_0$): The least **capacity** attaining **compulsory traffic**. At a smaller feasible capacity the unavoidable additional traffic is $\Delta(S)=Q_{\min}(S)-Q_0>0$; knowing $S_0$ alone does not determine it.

**Phase**: A contiguous segment of a **schedule** chosen for a counting proof; a schedule tile or slab is instead chosen to execute the work. The proof specifies its charges, which may include free creations as well as real loads, and relates total charges back to physical **traffic**.

**Augmented reads**: Real loads plus the specific creation charges in a **phase** argument. In the GEMM note, the first update of each output address counts as one augmented read without a load; its mandatory final store covers that charge when bounding total **traffic**.

**Projection budget** ($X$): An upper bound on the sum of the specified **projection** sizes. In a **phase** proof, $S$ words at entry plus at most $X-S$ new charges cover those addresses if each was resident, loaded, or charged on creation; they need not all fit simultaneously.

**Computational intensity**: Work per word moved, with work measured here in scalar multiply–accumulate updates. The GEMM **phase** argument bounds updates per *charged* word in a full phase; the last phase can be shorter.

## Distribution terminology (Deinsum, §V)

**Iteration distribution**: An assignment of **iteration points** to blocks and blocks to processes; a point has an offset within its block. Projecting the points assigned to a process through the statement's **access maps** identifies the addresses that process needs.

**Data placement**: The locations of the copies of tensor values. If two processes require the same $A_{ik}$, their **iteration distribution** explains the shared demand; **data placement** specifies where the copies reside.
