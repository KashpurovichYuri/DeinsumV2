# Reproduce upstream SOAP before generalizing the sequential bound

**Status:** in progress; upstream source inspected, reproduction scaffold in [`repro/upstream-soap/`](../../repro/upstream-soap/README.md), runs on a remote server outstanding. **Tickets:** [01 — GEMM](../tickets/06-upstream-soap/01-gemm.md) · [02 — Fusion](../tickets/06-upstream-soap/02-fusion.md) · [03 — MTTKRP](../tickets/06-upstream-soap/03-mttkrp.md).

## Problem statement

Given a `Program` and capacity $S$, a researcher wants to know which group of statements was analyzed, which addresses limit its work per phase, and what bound and tile follow. Today the caller selects one statement and `three_projection_bound` checks a known proof. It cannot explain which proof to use for a new group.

## Solution

Use the [pinned DaCe SOAP implementation](https://github.com/spcl/dace/tree/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap) as the reference **before** implementing a general optimizer. Reproduce its analysis of GEMM, the two-statement fusion example, and the fixed MTTKRP path. Keep the existing Python examples independently runnable.

For each example record the exact input and reproduction command, the candidate and selected statement groups, the required-data expression (`Dom_size`), work expression (`H_size`), intensity, I/O bound and any proposed tile. [Upstream SDG analysis](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/sdg.py#L1297-L1336) compares statement subgraphs. [`SoapStatement.solve`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/soap.py#L132-L199) has direct-return cases; on the solver path it sets `H_size` from the free symbols of `Dom_size` and sends both expressions. Record the branch actually taken and the actual solver request and response where applicable. Keep observed upstream results separate from paper equations and our derived bounds.

The solver is replaceable at upstream's `Solver` seam: `SoapStatement.solve` only calls `send_command` with one request string. The default is an open solver whose closed-form answers are checked numerically; select upstream's own solver when MATLAB or a cached response is available. Record which solver produced each response, and do not label an open-solver response as an upstream observation.

## Why three, and how to generalize?

For GEMM, an update set $E$ has coordinate projections $A_{ik}, B_{kj}, C_{ij}$. Each axis occurs twice, so half weight on each projection covers each axis once. Even when $E$ is not a box,

$$|E|\le\sqrt{|\pi_A E|\,|\pi_B E|\,|\pi_C E|}\le (X/3)^{3/2}$$

if the three cardinalities sum to at most $X$. Three counts the two operands and the result of this statement. The named function checks this particular sufficient condition, not the best weights or the optimal number of projections.

For **coordinate projections** in a justified phase budget, give projection $e$ weight $w_e\ge0$. Require $\sum_{e:\,a\in e}w_e\ge1$ for every iteration axis $a$. Then $|E|\le\prod_e|\pi_e E|^{w_e}$. Minimizing $\alpha=\sum_e w_e$ gives the smallest exponent from this cover argument. Under a single sum budget $X$, weighted AM–GM gives $\chi(X)=\prod_{e:w_e>0}(w_e X/\alpha)^{w_e}$ for $\alpha>0$. When $\alpha>1$, minimizing $\chi(X)/(X-S)$ gives the continuous choice $X=\alpha S/(\alpha-1)$. Neither this choice nor the minimum exponent necessarily gives the strongest **finite** bound. This is a way to check a projection proof; it does not describe the upstream solver implementation.

The program alone supplies the access maps, **not** the sum budget. In MTTKRP, counting consumers whose product was made in the phase allows four projections $(t,v,w,u)$ with weights $(2/3,1/3,1/3,1/3)$ and $X=5S/2$ for that class alone. Consumers whose product was available at entry or loaded from slow memory also need a bound. Alternatively, charge each product's creation once and use three projections $(t,x,u)$ for **all** consumers, correcting for the artificial marks when converting back to physical traffic. [Note 3, pp. 3–4](../../papers/notes/mttkrp.pdf) gives both proofs. Replacing `3` with an argument would establish neither.

## Acceptance and evidence

1. **GEMM:** compare upstream's actual expressions and tile with the hand derivation, including the treatment of the accumulator. Recover the local half-weight result independently of tensor names or axis order. Distinguish the continuous budget $3S$ from the simultaneous storage available to an integer tile. At size eight and $S=8$, the sequential comparison is lower bound 368 versus replayed cost 576.
2. **Fusion:** compare separate and grouped statements on the same arithmetic path. Identify whether the intermediate is incoming, produced in the phase, or required later. Explain whether each upstream assumption holds for arbitrary ordered interleavings. Use the independent tiny result (14 transfers at six words) to check a proposed sequential bound.
3. **MTTKRP:** compare the solver input actually obtained with Deinsum §IV-E, Fig. 4, including whether the output projection is present. State how an intermediate shared across rows is charged across a phase cut. Compare the sequential bounds at the *same* $X$: at all extents eight, $S=8$, $X=20$, the two reference proofs give 1,488 and 2,368. Only the latter gives 2,464 when evaluated at $X=24$.
4. For each, identify what can be reused as-is and what needs a different proof under ordered reductions, no recomputation, empty initial memory and mandatory final stores. If a candidate tile is presented as a schedule, replay it under those assumptions at the stated capacity. A replay costing less than a claimed lower bound refutes it; passing these comparisons alone cannot prove it.

Link the reproduction command and observed results from each ticket. If upstream chooses a different contraction path, establish the requested path before comparing costs. If a run cannot be reproduced, record the failing step and keep it open; a hand derivation is a reference, not an observed solver result. A response from the open solver counts as such a reference. The reproduction lives in [`repro/upstream-soap/`](../../repro/upstream-soap/README.md) and runs from a clean clone on a remote server.

## Out of scope

Implementing the optimizer belongs to [spec 07](07-analyze-io.md). Its caller-facing interface is agreed; which upstream code and proofs to reuse is decided from the three reproductions. Porting the whole DaCe frontend, selecting a contraction path, and distributing computation are outside this milestone.
