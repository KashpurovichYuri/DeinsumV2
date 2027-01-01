# Exact pair-to-coordinate projection (SOAP §5.3)

This is a proof primitive, not yet a whole-program convolution model.
The current access language maps an axis to each array dimension, with
an integer translation; general sums of axes require an explicit
extension. Do not use a coordinate-only incidence for such a sum.

For f(i,j)=a i + b j + c on 0<=i<R, 0<=j<W, require nonzero integer
a,b. Put g=gcd(|a|,|b|). Two lattice points belong to the same
fibre exactly when their difference is an integer multiple of
v=(b/g,-a/g), by the elementary coprime divisibility argument.
Write p=|v_i| and q=|v_j|.

The maximum fibre in the declared rectangle is exactly
min(floor((R-1)/p)+1, floor((W-1)/q)+1). A fibre cannot have more
successive points along either coordinate; start at the appropriate
corner of the rectangle and step until one axis reaches its boundary
to attain this bound. Hence injectivity on the full declared domain
is decidable by whether this maximum equals one.

For a subset H of arbitrary shape, ceil(|H|/maximum_fibre) is a
valid lower bound on the number of distinct images, and the minimum
of |H| and the full rectangular image size is an upper bound.

For the product of two *consecutive* intervals of lengths r,w
(within the rectangle), every nonempty fibre induces a connected
path of lattice points with step v: the interval cuts out a consecutive
set of integer step parameters. Two points one primitive step apart
have the same image. The number of distinct images is precisely the
number of these components, equivalently vertices minus edges:

    image(r,w) = r w - max(0,r-p) max(0,w-q).

For the convolution coordinate a=1, b=stride>0, this specializes to
r w if stride>=r, and r+stride*(w-1) otherwise. The latter expression
assumes r,w>0 (the general formula also gives zero for an empty box).
The condition stride>=r is sufficient for consecutive intervals or
an actual bounded coordinate span, not arbitrary projected-set
cardinalities. For stride 2, sets {0,2} and {0,1} both have size 2 but
their four pairs map to only three addresses (0,2,4). The full-domain
injection condition requires a coordinate extent at most the stride
or a singleton second axis.

This exact result is useful in a future generalized incidence/fibre
certificate. To recover full direct-convolution I/O terms requires
a map for every array role, a multi-axis fibre inequality on arbitrary
phases, and a physical-word budget accounting for overlap. The
primitive neither assumes a rectangular phase nor uses the
rectangular image as a lower bound for arbitrary subsets.

Run tests.test_affine_projections to compare exact fibre maxima and
interval-image sizes against integer enumeration, including signed
and nonprimitive coefficients, plus all subsets of small lattices.
