"""Bound sequential traffic from proven projection budgets (research notes 1 and 3)."""

from math import isqrt, prod

from .model import Program


def three_projection_bound(program: Program, statement: str, capacity: int, *, budget: int | None = None) -> int:
    """Lower-bound total traffic using one statement with a three-projection cover.

    Project the update set onto the left operand, right operand and result.
    Require distinct arrays and each domain axis in at least two accesses.
    Half weight on each projection then covers each axis with weight at least
    one. With at most X distinct addresses in total, the geometric-mean
    bound gives at most floor((X/3)**(3/2)) updates per phase
    for every legal interleaving. The default X=3S minimizes
    the continuous intensity bound. Mark first creation of each projected
    produced address: mandatory stores cover final outputs; subtract one mark
    per internal address. Every physical load is a mark. All but the last
    phase have X-S marks, and estimates cannot lower the compulsory floor.

    >>> from deinsum import gemm, mttkrp
    >>> three_projection_bound(gemm(8, 8, 8), "C", 8)
    368
    >>> three_projection_bound(mttkrp(8, 8, 8, 8), "u", 8, budget=20)
    2368
    """
    if type(capacity) is not int or capacity < 3:
        raise ValueError("the three distinct words require capacity of at least three")
    if budget is None:
        budget = 3 * capacity
    if type(budget) is not int or budget <= capacity:
        raise ValueError("the projection budget must be an integer greater than capacity")
    if statement not in program.statements:
        raise ValueError(f"unknown statement {statement!r}; the program declares {tuple(program.statements)}")
    accesses = program.statements[statement].accesses
    arrays = {access.name for access in accesses}
    axes = program.axes[statement]
    if len(arrays) != 3 or any(sum(axis in a.axes for a in accesses) < 2 for axis in axes):
        raise ValueError("statement does not admit the three distinct half-weight projections")
    updates = prod(program.extents[axis] for axis in axes)
    per_phase = isqrt(budget**3 // 27)
    full_phases = (updates - 1) // per_phase
    internal = arrays.intersection(program.statements).difference(program.outputs)
    creation_marks = sum(program.tensors[name].size for name in internal)
    return max(program.compulsory, (budget - capacity) * full_phases - creation_marks)
