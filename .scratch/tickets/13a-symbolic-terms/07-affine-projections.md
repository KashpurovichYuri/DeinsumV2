# A5: certify pair-to-coordinate affine projections

SOAP §5.3 estimates overlap in non-injective projections; its example 6
maps window and filter indices to an image coordinate. The present
Program access representation cannot yet declare sums of different
axes. Establish an independent exact primitive for a nonzero integer
affine pair map on a rectangular lattice before integrating that map
into declaration/cover/phase interfaces.

- Derive the fundamental integral kernel step from the gcd, maximum
  fibre size in the declared rectangle, and an injection criterion.
- Count images of consecutive rectangular subdomains exactly by
  subtracting the number of adjacent equal-image lattice pairs.
- For arbitrary subsets use the maximum fibre and ceil division,
  never infer contiguity or injection from a cardinality alone.
- Test signed/non-unit coefficients, arbitrary subsets and the
  stride=2 collision of two size-two coordinate sets. The primitive
  does not by itself establish convolution's phase bound.
