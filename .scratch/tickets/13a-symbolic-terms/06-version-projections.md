# A5: certify in-place projection roles

The preceding single-fresh-statement analyzer deliberately refuses
in-place updates. Establish a separately checked scope for one
in-place accumulating statement with two unshifted factor accesses and
a final output. Reuse the ordered domain constraints and certified
fractional-cover solver; do not infer the target coefficients from
kernel names.

1. Prove each same-storage factor read sees a completed chain or an
   unwritten input by symbolic lexicographic comparison of all possible
   producers with its consumer. Refuse intermediate-version reads.
2. Project strict/weak axis comparisons onto the factor addresses.
   Distinct tensors are disjoint; shared tensors split only if the
   projected comparisons contradict. Otherwise charge their union.
3. Charge the accumulator as a separate role. This is valid under the
   final-version premise: each address changes from accumulator to factor
   at most once. Mark each last update of the output chain when necessary
   and subtract at most the number of written addresses, rather than
   double-counting a resident word. Count load/store and finalization
   marks, one per operation, and keep the compulsory floor.
4. For a pair of overlapping factors of form ik,jk and ordered output ij,
   symmetrize the strict half (double the updates, double the output
   projection, same factor union). Derive both the ordinary grouped
   bound and the strict-half candidate. If diagonal updates exist, remove
   them only from that candidate's symbolic work.
5. Test LU, Cholesky and triangular SYRK using actual declarations, small
   arbitrary phase sets and independent legal traces. Compare printed
   coefficients separately. A discrepancy is a result to be explained,
   not a reason to split overlapping projections without proof.
6. Later address §5.3 non-injective affine projections and the original
   full source factorizations (scalings/divisions/square roots, multiple
   writers). Retain a counterexample if a proposed cap fails even on the
   reduced update domain.
