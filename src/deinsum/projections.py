"""Certify one-dimensional translated input images before phase accounting."""

from dataclasses import dataclass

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
