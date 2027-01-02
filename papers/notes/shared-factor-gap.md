# Open coefficient discrepancy: shared-factor projections (SOAP §5, Table 2)

**Status update.** Full scaled triangular SYRK and full lower Cholesky
now both have a matching native lower/upper leading term along
specified growing families. The [Cholesky panel-pair witness](cholesky-panel-pairs.md)
extends the local observation below using dependency-legal panel
factorization and a transversal pair partition of trailing updates.
The earlier gap analysis is retained as evidence. Neither
establishes the meaning of every assumption in the published Table 2
or the full pinned SDFG extraction. The discrepancy is not silently resolved by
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
  off-diagonal updates, divide, diagonal updates and sqrt. The scaled SYRK and full ordered factorization
  controls include these operators. The archive's
  `tests/transformations/soap/polybench_results.py:42,64` expects the
  Table 2 expressions, but a fixture is not a proof.
- In the archive's `dace/transformation/estimator/soap/soap.py`,
  `calculate_dominator_size` (lines 577–592, 660–674) loops over base
  accesses to the same array and adds each access size after offset
  and SSA/reduction adjustments. Thus separate base components can
  contribute separately instead of using an exact cross-component
  address union. The independent source-method audit below verifies
  this mechanism on explicit access records, not the complete estimator. The repository's [pinned reproduction](../../repro/upstream-soap/README.md)
  has no full captures of these two cases. For the fixed ordered reduced SYRK CDAG, a selected final-output lineage
argument also covers repeated version vertices (see [contracts](recomputation-contracts.md));
native version-level replay remains open. Next capture the actual
  SDFG, access/SSA records, dominator expression, W, rho, and solver
  input/output for each; compare to the archive and the paper separately.

## Cholesky: historical local observation and the new global witness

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
operators yields the published coefficient. The later [panel-pair construction](cholesky-panel-pairs.md) now supplies
a separate complete-factorization asymptotic witness. The full original
DaCe extraction and contract reconciliation remain open.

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
The full SYRK source is now covered by the separate ordered
`scaled_syrk(M,N)` declaration. Execute the beta pass once, retain
alpha for the affine-line updates, and count both rank-zero scalars
as real memory words. For d=2 and M=N=q², the same explicit schedule
has peak S=q(q+1)/2+1 and traffic

    Q_full = Q_witness + N*(N+1) + 2
           = q^5 + 4*q^4 + 2*q² + 2.

The lower-bound proof ignores scalar inputs in its phase cap (which
can only weaken that bound) and selects the off-diagonal product
updates. Its leading term is still MN²/sqrt(2S). Hence the normalized
ratio tends to 1/sqrt(2) for the full scaled arithmetic as well.
Numeric replay at q=2,3,5 independently checks arithmetic, peak and
traffic; the asymptotic result follows from the formula. For
Cholesky, a small source-loop reference and the full ordered replay
now agree exactly, including divide and diagonal sqrt. Those
operators interact with dependencies differently; the independent
[panel-pair schedule](cholesky-panel-pairs.md) now resolves the native
whole-factorization growth-family question without transferring the SYRK
schedule unchanged.

### Direct probe of the original DaCe implementation

Run from the repository root using the supplied archive checkout:

    python repro/upstream-soap/audit_shared_roles.py /path/to/dace

The script compiles the original method bodies directly from
`soap.py` and `utils.py`; its access records are explicit (zero
offsets and no SSA axes). For A[i,k], A[j,k], and destination
C[i,j] (or the same A for Cholesky), the original method returns
Dom=ij+ik+jk and H=ijk in both cases. The open solver derives
rho=sqrt(S)/2 and X=3S; the independent numerical check passes.
This is precisely the independent-role expression, whereas actual
physical factor words can overlap. This explains the sqrt(2)
difference between those phase models, not every detail of the pin
or the paper's conclusion. The full import on Python 3.12 failed
for lack of aenum; the pinned Python 3.10/SymPy 1.9 environment and
SDFG extraction, SSA records and actual MATLAB solver response are
still required for a full end-to-end comparison. The audit prints
hashes of the source files and the installed SymPy version.

**Next acceptance gate:** reproduce or account for the paper/pin
difference with a named execution contract. Keep both results visible;
do not change the mathematical engine or disallow legal interleavings
merely to reproduce the printed coefficient.
