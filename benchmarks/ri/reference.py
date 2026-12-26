"""Check the dense RI equations on the published cases: exact index sums, NumPy, and their comparison.

``index_sums`` evaluates Eqs. 6-10 of the RI paper as hand-written index loops in exact rational
arithmetic, so every published fixture is exact and the standard library suffices.
``numpy_contractions`` runs each case's declared subscripts and is the second reference.
``first_mismatch`` applies a case's declared tolerance to two such records. None imports the
installed package, and only ``numpy_contractions`` imports NumPy, when it is called. No reference
here checks a declared reduction order: exact sums do not depend on it, and NumPy chooses its own.
The equations follow Kashpurovich, Oleynichenko and Stegailov (2026).
"""

from fractions import Fraction
from itertools import product, zip_longest
from typing import NamedTuple


def index_sums(case, *, exchange="shared"):
    """Sum each stage's equations by explicit index loops in exact arithmetic; return one record per stage.

    A record maps each tensor the stage's path names to its axes, shape and flat exact values. With
    ``exchange="printed"`` the second exchange factor of Eqs. 7 and 10 reads its integral with the two
    AO indices exchanged, as the paper prints it; the two readings agree only when that integral is
    symmetric in its AO indices. A case split over several ranks gives the sums of the whole problem;
    its slices and placement are not used.

    >>> from benchmarks.ri.cases import load_case
    >>> sums, = index_sums(load_case("unit", "fock"))
    >>> [str(sums[name]["values"][0]) for name in ("V", "J", "H", "K2", "K", "Y", "F")]
    ['-2', '2', '-1', '1', '1/2', '3/2', '5/2']
    """
    if exchange not in READINGS:
        raise ValueError(f"unknown exchange reading {exchange!r}; this reference gives {READINGS}")
    printed = exchange == "printed"
    extents, inputs = {}, {}
    for identity, tensor in case["inputs"].items():
        for axis, extent in zip(tensor["axes"], tensor["shape"]):
            extents.setdefault(axis, extent)
        inputs[identity] = _read(tensor)
    stages = []
    for stage in case["stages"]:
        known = {name: inputs[identity] for name, identity in stage["inputs"].items()}
        second = {}  # the as-printed second exchange factor of each tensor computed so far
        sums = {}
        for op in stage["path"]:
            key = op["output"], tuple(op["inputs"])
            if key not in EQUATIONS:
                raise ValueError(f"no equation in this reference for {key}")
            operands = [known[name] for name in op["inputs"]]
            if printed and key in READS_INTEGRAL:
                second[op["output"]] = _read(EQUATIONS[key](*operands, extents, transposed=True))
            if printed and key == SQUARE:
                operands[1] = second["H"]
            sums[op["output"]] = tensor = EQUATIONS[key](*operands, extents)
            if printed and key == RAW_FACTOR:
                second["H"] = _read(EQUATIONS[key](second["U"], known["L"], extents))
            known[op["output"]] = _read(tensor)
        for name, identity in stage["outputs"].items():  # what a later stage may enter with
            inputs[identity] = known[name]
        stages.append(sums)
    return stages


def numpy_contractions(case):
    """Run each stage's declared subscripts and labelled expressions with NumPy; return one record per stage.

    The record has the form ``index_sums`` gives, with NumPy's values in place of exact ones. As
    there, a case split over several ranks gives the values of the whole problem.

    >>> from benchmarks.ri.cases import load_case
    >>> numpy_contractions(load_case("unit"))[0]["Y"]["values"]
    [1.5]
    """
    import numpy as np  # the one reader here that needs NumPy

    available = {identity: (tensor["axes"], np.array(tensor["values"], dtype=np.float64).reshape(tensor["shape"]))
                 for identity, tensor in case["inputs"].items()}
    stages = []
    for stage in case["stages"]:
        known = {name: available[identity] for name, identity in stage["inputs"].items()}
        sums = {}
        for op in stage["path"]:
            operands = [known[name][1] for name in op["inputs"]]
            if "einsum" in op:
                axes = op["einsum"].split("->")[1]
                result = np.einsum(op["einsum"], *operands)
            elif op.get("expression") in EXPRESSIONS:
                axes = known[op["inputs"][0]][0]
                result = EXPRESSIONS[op["expression"]](*operands)
            else:
                raise ValueError(f"no NumPy reading for the expression {op.get('expression')!r}")
            known[op["output"]] = axes, result
            sums[op["output"]] = {"axes": axes, "shape": list(result.shape), "values": result.ravel().tolist()}
        for name, identity in stage["outputs"].items():  # what a later stage may enter with
            available[identity] = known[name]
        stages.append(sums)
    return stages


EXPRESSIONS = {"0.5 * K2": lambda K2: 0.5 * K2, "J - K": lambda J, K: J - K, "h + Y": lambda h, Y: h + Y}


class Mismatch(NamedTuple):
    """Name where two records part.

    The stage is always given, and the tensor unless a whole stage is missing. With an index,
    ``expected`` and ``actual`` are the two values; without one, they are what one record lacks, or
    the two lengths of a tensor.
    """
    stage: int
    tensor: str | None
    index: int | None
    expected: object
    actual: object


def first_mismatch(expected, actual, arithmetic):
    """Return the first mismatch, naming where ``actual`` leaves the declared tolerance around ``expected``, or None.

    Both are records of stages, as ``index_sums`` and ``numpy_contractions`` give them. A value agrees
    when ``|actual - expected| <= atol + rtol |expected|``. A stage or tensor that one record lacks
    is reported before any value, with no index. Only values are compared: a tensor's ``axes`` and
    ``shape`` are not, nor is a tensor that only ``actual`` has.

    >>> exact = [{"V": {"values": [Fraction(1, 2)]}}]
    >>> first_mismatch(exact, [{"V": {"values": [0.5]}}], {"atol": 0, "rtol": 0}) is None
    True
    >>> first_mismatch(exact, [{"V": {"values": [0.500000000002]}}], {"atol": 1e-12, "rtol": 0})
    Mismatch(stage=0, tensor='V', index=0, expected=Fraction(1, 2), actual=0.500000000002)
    >>> first_mismatch(exact, [{"V": {"values": [0.500000000002]}}], {"atol": 1e-11, "rtol": 0}) is None
    True
    """
    atol, rtol = Fraction(arithmetic["atol"]), Fraction(arithmetic["rtol"])
    for stage, (wanted, given) in enumerate(zip_longest(expected, actual)):
        if wanted is None or given is None:
            return Mismatch(stage, None, None, "derived", "not derived")
        for name, tensor in wanted.items():
            if name not in given:
                return Mismatch(stage, name, None, "derived", "not derived")
            values = given[name]["values"]
            for index, (target, value) in enumerate(zip_longest(tensor["values"], values)):
                if target is None or value is None:
                    return Mismatch(stage, name, None, len(tensor["values"]), len(values))
                try:
                    outside = abs(Fraction(value) - target) > atol + rtol * abs(target)
                except (ValueError, OverflowError):  # NaN or infinity has no distance from the exact value
                    outside = True
                if outside:
                    return Mismatch(stage, name, index, target, value)
    return None


def _transform(B, L, extents):
    """Give G by Eq. 8: each integral multiplied by the Cholesky factor of the inverse metric."""
    return _tensor("mnp", extents, lambda m, n, p: sum(B(m=m, n=n, b=b) * L(b=b, p=p) for b in range(extents["b"])))


def _metric(D, G, extents):
    """Give V by Eq. 9: the density contracted with the integrals of one transformed auxiliary."""
    return _tensor("p", extents, lambda p: sum(D(r=r, s=s) * G(m=r, n=s, p=p) for r in range(extents["r"]) for s in range(extents["s"])))


def _coulomb(G, V, extents):
    """Give J by Eq. 9."""
    return _tensor("mn", extents, lambda m, n: sum(G(m=m, n=n, p=p) * V(p=p) for p in range(extents["p"])))


def _exchange_factor(C, G, extents, transposed=False):
    """Give H by Eq. 10 with one integral for both exchange reads, the contract's dense extension.

    ``transposed`` reads the integral as G[s,m,P], the orientation of the paper's second factor.
    """
    def value(i, m, p):
        """Sum over the AO index the coefficient carries."""
        integral = (lambda s: G(m=s, n=m, p=p)) if transposed else (lambda s: G(m=m, n=s, p=p))
        return sum(C(i=i, s=s) * integral(s) for s in range(extents["s"]))
    return _tensor("imp", extents, value)


def _raw_metric(D, B, extents):
    """Give V[b] by Eq. 6: the density contracted with the raw integrals of one auxiliary."""
    return _tensor("b", extents, lambda b: sum(D(r=r, s=s) * B(m=r, n=s, b=b) for r in range(extents["r"]) for s in range(extents["s"])))


def _fitted_metric(X, Vb, extents):
    """Give W by Eq. 6: the supplied inverse metric applied to Vb, the raw metric's vector."""
    return _tensor("c", extents, lambda c: sum(X(c=c, b=b) * Vb(b=b) for b in range(extents["b"])))


def _raw_coulomb(B, W, extents):
    """Give J by Eq. 6."""
    return _tensor("mn", extents, lambda m, n: sum(B(m=m, n=n, b=c) * W(c=c) for c in range(extents["c"])))


def _raw_exchange_factor(C, B, extents, transposed=False):
    """Give U by Eq. 7 with one integral for both exchange reads, the contract's dense extension.

    ``transposed`` reads the integral as B[s,m,b], the orientation of the paper's second factor.
    """
    def value(i, m, b):
        """Sum over the AO index the coefficient carries."""
        integral = (lambda s: B(m=s, n=m, b=b)) if transposed else (lambda s: B(m=m, n=s, b=b))
        return sum(C(i=i, s=s) * integral(s) for s in range(extents["s"]))
    return _tensor("imb", extents, value)


def _transform_factor(U, L, extents):
    """Give the transformed exchange factor H by the metric step of Eq. 7."""
    return _tensor("imp", extents, lambda i, m, p: sum(U(i=i, m=m, b=b) * L(b=b, p=p) for b in range(extents["b"])))


def _matrix_square(H, H_again, extents):
    """Give the unscaled exchange sum K2 = 2K.

    The loops follow the declared order, auxiliary outermost and occupied innermost. Exact sums do not
    depend on it, and no reference in this module checks a reduction order.
    """
    return _tensor("mn", extents, lambda m, n: sum(H(i=i, m=m, p=p) * H_again(i=i, m=n, p=p) for p in range(extents["p"]) for i in range(extents["i"])))


def _halve(K2, extents):
    """Give K by applying the half factor of Eqs. 7 and 10 once."""
    return _tensor("mn", extents, lambda m, n: Fraction(1, 2) * K2(m=m, n=n))


def _subtract(J, K, extents):
    """Give the one observable Y = J - K."""
    return _tensor("mn", extents, lambda m, n: J(m=m, n=n) - K(m=m, n=n))


def _add(h, Y, extents):
    """Give F = h + Y by Eq. 5."""
    return _tensor("mn", extents, lambda m, n: h(m=m, n=n) + Y(m=m, n=n))


EQUATIONS = {
    ("G", ("B", "L")): _transform,
    ("V", ("D", "G")): _metric, ("J", ("G", "V")): _coulomb, ("H", ("C", "G")): _exchange_factor,
    ("Vb", ("D", "B")): _raw_metric, ("W", ("X", "Vb")): _fitted_metric, ("J", ("B", "W")): _raw_coulomb,
    ("U", ("C", "B")): _raw_exchange_factor, ("H", ("U", "L")): _transform_factor,
    ("K2", ("H", "H")): _matrix_square, ("K", ("K2",)): _halve, ("Y", ("J", "K")): _subtract,
    ("F", ("h", "Y")): _add,
}
READS_INTEGRAL = {("H", ("C", "G")), ("U", ("C", "B"))}  # where the exchange readings exchange the AO indices
SQUARE, RAW_FACTOR = ("K2", ("H", "H")), ("H", ("U", "L"))  # where the as-printed second factor is used, and continues
READINGS = ("shared", "printed")


def _tensor(axes, extents, value):
    """Collect ``value`` over every combination of the indices of ``axes``, in C order."""
    return {"axes": axes, "shape": [extents[axis] for axis in axes],
            "values": [value(**dict(zip(axes, indices))) for indices in product(*(range(extents[axis]) for axis in axes))]}


def _read(tensor):
    """Give exact access to one tensor by axis name, whatever order its axes are stored in."""
    values = [Fraction(number) for number in tensor["values"]]
    strides = dict(zip(tensor["axes"], _c_strides(tensor["shape"])))

    def at(**index):
        """Return the value at one combination of axis indices."""
        return values[sum(index[axis] * stride for axis, stride in strides.items())]
    return at


def _c_strides(shape):
    """Give the C-order stride of each axis of ``shape``."""
    strides = [1] * len(shape)
    for position in range(len(shape) - 2, -1, -1):
        strides[position] = strides[position + 1] * shape[position + 1]
    return strides
