# Open coefficient discrepancy: shared-factor projections (SOAP §5, Table 2)

**Status.** Two distinct results: an asymptotically tight lower/upper
pair for the **reduced triangular SYRK declaration under our ordered
scalar-word contract**, and only a local phase-cap counterexample plus
a certified weaker lower bound for **reduced Cholesky**. Neither
establishes the meaning of every assumption in the published Table 2
or the full pinned source. The discrepancy is not silently resolved by
matching a printed coefficient. See [role proof](version-projections.md).

## Source trail and possible explanation

- Kwasniewski et al., SOAP (SPAA 2021), §5.1 requires disjoint access
  sets to turn components into independent arrays. Example 4 reasons
  about LU, then §5.2 adds a version axis. This does not establish
  disjointness for two lower-triangular factors of Cholesky or for
  A[i,k], A[j,k] in SYRK. Distinct iteration vectors can read the
  same physical address **and the same completed value**.
- Table 2 and §7 summarize leading terms; they are not finite lower
  bounds as printed. The paper states a factor-two improvement over
  earlier bounds for these two kernels. Its Table 2 records
  MN²/sqrt(S) and N³/(3 sqrt(S)). Do not compare a finite traffic value
  to a printed leading term without specifying the growth regime and
  neglected lower-order terms.
- The supplied DaCe SOAP archive, `tests/polybench/syrk.py:35–53`,
  scales C, then performs the symmetric rank-k update; alpha and beta
  are scalar inputs. `tests/polybench/cholesky.py:34–61` includes
  off-diagonal updates, divide, diagonal updates and sqrt. Our
  declarations omit these operators. The archive's
  `tests/transformations/soap/polybench_results.py:42,64` expects the
  Table 2 expressions, but a fixture is not a proof.
- In the archive's `dace/transformation/estimator/soap/soap.py`,
  `calculate_dominator_size` (lines 577–592, 660–674) loops over base
  accesses to the same array and adds each access size after offset
  and SSA/reduction adjustments. Thus separate base components can
  contribute separately instead of using an exact cross-component
  address union. This is a concrete mechanism to investigate, not
  yet a verified explanation of every step of the Cholesky/SYRK
  estimator. The repository's [pinned reproduction](../../repro/upstream-soap/README.md)
  has no full captures of these two cases. For the fixed ordered reduced SYRK CDAG, a selected final-output lineage
argument also covers repeated version vertices (see [contracts](recomputation-contracts.md));
native version-level replay remains open. Next capture the actual
  SDFG, access/SSA records, dominator expression, W, rho, and solver
  input/output for each; compare to the archive and the paper separately.

## Cholesky: strengthen the local observation, not the global claim

Let r be an integer >=4, take rows r+1..2r, strict pairs j<i, and
reduction levels 0..r-1. The factor union has r² entries, the accumulator
triangle has C=r(r-1)/2 entries, and there are rC updates. They consume
already completed factor values. At S=r²+C the entire panel fits;
complete all earlier columns, load the panel, execute its updates,
then store/drop and complete the remainder. No update in this panel
finalizes its accumulator. The version-aware test replays r=4 and 8,
not merely a numerical set of accesses.

At X=S+1, the ratio of panel work to the disjoint-three-face cap
(X/3)^(3/2) tends to sqrt(2) as r grows. In particular the former
finite failure is not just an O(r) boundary effect. This refutes that
specific pointwise cap for the native marked phases at those budgets.
It **does not** establish a lower cost schedule for complete Cholesky,
refute an estimate restricted to other phase budgets, or settle
whether a more global argument using dependencies or extra source
operators yields the published coefficient. Keep the gap open.

## SYRK: a whole-schedule asymptotic witness

Use the same declared triangular SYRK C[i,j] += A[i,k] A[j,k], j<=i,
with each output chain in increasing k, arbitrary legal interleavings,
in-place C and no recomputation. Let q be prime, d>=2, N=q^d; identify
row indices with vectors in the finite field F_q^d. Every unordered
pair of distinct vectors defines a unique affine line of q points.
There are L=N(N-1)/(q(q-1)) such lines: each accounts for exactly
q(q-1)/2 strict output pairs. This is a partition, not a duplication
of any output update.

For each line, load its C pairs once and retain them. For each
k=0..M-1 load the q factor words for the line once, update every
pair, and drop those factor words. Store the retained pairs.
Compute the N diagonals separately. All reductions keep their k
order, there are no dependencies between different C addresses,
and no intermediate is recomputed. The peak in scalar words is

    S = q(q-1)/2 + q = q(q+1)/2.

Exact traffic (including initial C loads and final stores) is

    Q_witness = M*N*(N-1)/(q-1) + M*N + N*(N+1).

The first term is q*M*L, the second handles the diagonals;
the last is one read and one write of every lower-triangular C.
The untouched upper triangle is unchanged in slow memory.

For d=2 and M=N=q², simplify:

    Q_witness = q^4*(q+3) + q²,
    Q_witness / (M*N²/sqrt(S))
        = (q+3+1/q²)*sqrt(q(q+1)/2)/q² -> 1/sqrt(2).

Here q runs through primes, S -> infinity and S/N² -> 0.
The [certified lower bound](version-projections.md) has the same
leading term in this regime: W_off=M*N(N-1)/2,
rho=sqrt(S/2), the last-phase correction O(S) and the removed
diagonal work are lower order. Thus the reduced ordered model's
optimum is asymptotically MN²/sqrt(2S) **along this family**. This is
more than comparing finite phases or finite costs with leading terms.
In fact if q>=5 is fixed and d grows, with M=N, the ratio to the
paper term tends to sqrt(S)/(q-1)<1 as well.

Run [the independent witness](syrk_affine_plane.py):
`python papers/notes/syrk_affine_plane.py` from the repository root
with the package installed. Existing version-projection tests check
pair coverage, numerical outputs against ordinary statement-order
execution, exact traffic, peak, finite lower bound and replay for
small primes and d=2,3. The asymptotic claim follows from the general
construction, not extrapolation of those small tests.

### Limits of the comparison

This incompatible leading coefficient for the reduced native model
does not on its own attribute an error to the paper or the full DaCe
source: first check whether the two are using the same CDAG,
memory/traffic unit, legal schedules (in particular any restrictions
on output-pair tiles), scalar operations and growth regime.
The full SYRK source could plausibly be extended by a separate
in-place beta pass and retaining alpha during the updates. These
would cost O(N²) traffic and O(1) additional words in the growing-q
regime, but such a multi-writer source-equivalent replay is not
implemented here. For Cholesky the additional operations interact
with dependencies differently; no whole-schedule claim transfers.

**Next acceptance gate:** reproduce or account for the paper/pin
difference with a named execution contract. Keep both results visible;
do not change the mathematical engine or disallow legal interleavings
merely to reproduce the printed coefficient.
