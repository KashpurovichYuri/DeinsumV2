"""Certify translated input images and affine-pair fibres before phase accounting."""

from dataclasses import dataclass
from math import gcd, prod

from .model import Program


@dataclass(frozen=True)
class Translation1D:
    """Record a tensor's distinct translations of one coordinate projection.

    For finite nonempty P,D subsets of integers, |P+D| >= |P|+|D|-1:
    order P and D and take the increasing chain from min(P)+min(D)
    through max(P)+min(D), then through max(P)+max(D).
    The inequality is tight for consecutive P and D. It counts addresses
    read in a sweep, not external versions of a space-time subcomputation.
    """
    tensor: str
    axis: str
    offsets: tuple[int, ...]

    def __post_init__(self):
        """Require distinct integer translations of a nonempty input group."""
        if (not self.offsets or any(type(d) is not int for d in self.offsets)
                or len(set(self.offsets)) != len(self.offsets)):
            raise ValueError("a translated group has distinct integer offsets")

    def minimum(self, cardinality: int) -> int:
        """Bound the size of the translated image for a coordinate set of given size."""
        if type(cardinality) is not int or cardinality < 0:
            raise ValueError("cardinality must be a nonnegative integer")
        return cardinality + len(self.offsets) - 1 if cardinality else 0


def translated_inputs(program: Program, statement: str) -> tuple[Translation1D, ...]:
    """Extract one-dimensional simple-overlap input groups from the declared accesses.

    Refuse groups that have different axes, scalar or higher-dimensional
    components, or refer to the destination. These need another projection
    or version theorem, not a fabricated translation certificate.
    """
    s = program.statement(statement)
    groups = {}
    for access in s.operands:
        if access.name == s.output.name or len(access.axes) != 1:
            raise ValueError("the translated input theorem needs independent one-dimensional input groups")
        groups.setdefault(access.name, []).append(access)
    result = []
    for name, accesses in groups.items():
        axes = {a.axes for a in accesses}
        if len(axes) != 1:
            raise ValueError("one translated group must share its coordinate projection")
        result.append(Translation1D(name, axes.pop(), tuple(sorted({a.offsets[0] for a in accesses}))))
    return tuple(result)


@dataclass(frozen=True)
class AffinePairProjection:
    """Certify an integer pair map a*i+b*j+c on a rectangular lattice.

    Extents and coefficients are exact. The offset c changes no fibre
    or image cardinality. Two lattice points share an image iff their
    difference is an integer multiple of (b/g,-a/g), g=gcd(|a|,|b|).
    This primitive deliberately does not assert a convolution phase
    bound or extend Program's access vectors to affine sums.

    >>> image = AffinePairProjection((5, 4), (1, 2))
    >>> image.kernel_step, image.maximum_fibre, image.injective, image.box_image()
    ((2, -1), 3, False, 11)
    >>> image.bounds(10)
    (4, 10)
    """
    extents: tuple[int, int]
    coefficients: tuple[int, int]
    offset: int = 0

    def __post_init__(self):
        """Require a positive integer rectangle and two nonzero integer coefficients."""
        if (len(self.extents) != 2 or any(type(n) is not int or n < 1 for n in self.extents)
                or len(self.coefficients) != 2 or any(type(a) is not int or not a for a in self.coefficients)
                or type(self.offset) is not int):
            raise ValueError("require two positive extents, two nonzero integer coefficients and an integer offset")
        object.__setattr__(self, "extents", tuple(self.extents))
        object.__setattr__(self, "coefficients", tuple(self.coefficients))

    @property
    def kernel_step(self) -> tuple[int, int]:
        """Return the primitive signed step between equal-image lattice points."""
        a,b = self.coefficients
        g = gcd(abs(a),abs(b))
        return b//g,-a//g

    @property
    def maximum_fibre(self) -> int:
        """Bound and attain the largest number of lattice points in one fibre."""
        return min((n-1)//abs(step)+1 for n,step in zip(self.extents,self.kernel_step))

    @property
    def injective(self) -> bool:
        """Decide whether the map is injective on the full declared rectangle."""
        return self.maximum_fibre == 1

    def box_image(self, lengths: tuple[int,int] | None = None) -> int:
        """Count a product of two consecutive intervals within the rectangle.

        Each nonempty fibre is a path of adjacent primitive kernel steps.
        The number of components equals vertices minus edges, independent
        of the intervals' origins and the signs of the coefficients.
        """
        u,v = self.extents if lengths is None else lengths
        if any(type(n) is not int or not 0 <= n <= extent for n,extent in zip((u,v),self.extents)):
            raise ValueError("interval lengths must be within their extents")
        di,dj = map(abs,self.kernel_step)
        return u*v-max(0,u-di)*max(0,v-dj)

    def bounds(self, cardinality: int) -> tuple[int,int]:
        """Enclose the distinct addresses of any subset of a given cardinality."""
        if type(cardinality) is not int or not 0 <= cardinality <= prod(self.extents):
            raise ValueError("subset cardinality must fit the declared rectangle")
        return (-(-cardinality//self.maximum_fibre),min(cardinality,self.box_image()))

    def address(self, point: tuple[int,int]) -> int:
        """Map one checked lattice point to its exact address."""
        if len(point)!=2 or any(type(i) is not int or not 0 <= i < n for i,n in zip(point,self.extents)):
            raise ValueError("point outside the declared rectangle")
        return self.offset+sum(a*i for a,i in zip(self.coefficients,point))
