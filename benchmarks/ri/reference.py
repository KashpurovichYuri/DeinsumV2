"""Check the dense RI equations on the published cases by exact index sums.

``index_sums`` evaluates Eqs. 6-10 of the RI paper as hand-written index loops in exact rational
arithmetic, so every published fixture is exact and the standard library suffices. It imports
neither NumPy nor the installed package. The equations follow Kashpurovich, Oleynichenko and
Stegailov (2026).
"""

from fractions import Fraction
from itertools import product


def index_sums(case):
    """Sum each stage's equations by explicit index loops in exact arithmetic; return one record per stage.

    A record maps each tensor the stage's path names to its axes, shape and flat exact values.

    >>> from benchmarks.ri.cases import load_case
    >>> sums, = index_sums(load_case("unit", "fock"))
    >>> [str(sums[name]["values"][0]) for name in ("V", "J", "H", "K2", "K", "Y", "F")]
    ['-2', '2', '-1', '1', '1/2', '3/2', '5/2']
    """
    extents, inputs = {}, {}
    for identity, tensor in case["inputs"].items():
        for axis, extent in zip(tensor["axes"], tensor["shape"]):
            extents.setdefault(axis, extent)
        inputs[identity] = _read(tensor)
    stages = []
    for stage in case["stages"]:
        known = {name: inputs[identity] for name, identity in stage["inputs"].items()}
        sums = {}
        for op in stage["path"]:
            key = op["output"], tuple(op["inputs"])
            if key not in EQUATIONS:
                raise ValueError(f"no equation in this reference for {key}")
            sums[op["output"]] = tensor = EQUATIONS[key](*[known[name] for name in op["inputs"]], extents)
            known[op["output"]] = _read(tensor)
        for name, identity in stage["outputs"].items():  # what a later stage may enter with
            inputs[identity] = known[name]
        stages.append(sums)
    return stages


def _transform(B, L, extents):
    """Give G by Eq. 8: each integral multiplied by the Cholesky factor of the inverse metric."""
    return _tensor("mnp", extents, lambda m, n, p: sum(B(m=m, n=n, b=b) * L(b=b, p=p) for b in range(extents["b"])))


def _metric(D, G, extents):
    """Give V by Eq. 9: the density contracted with the integrals of one transformed auxiliary."""
    return _tensor("p", extents, lambda p: sum(D(r=r, s=s) * G(m=r, n=s, p=p) for r in range(extents["r"]) for s in range(extents["s"])))


def _coulomb(G, V, extents):
    """Give J by Eq. 9."""
    return _tensor("mn", extents, lambda m, n: sum(G(m=m, n=n, p=p) * V(p=p) for p in range(extents["p"])))


def _exchange_factor(C, G, extents):
    """Give H by Eq. 10 with one integral for both exchange reads: the contract's dense extension."""
    return _tensor("imp", extents, lambda i, m, p: sum(C(i=i, s=s) * G(m=m, n=s, p=p) for s in range(extents["s"])))


def _raw_metric(D, B, extents):
    """Give V[b] by Eq. 6: the density contracted with the raw integrals of one auxiliary."""
    return _tensor("b", extents, lambda b: sum(D(r=r, s=s) * B(m=r, n=s, b=b) for r in range(extents["r"]) for s in range(extents["s"])))


def _fitted_metric(X, Vb, extents):
    """Give W by Eq. 6: the supplied inverse metric applied to V."""
    return _tensor("c", extents, lambda c: sum(X(c=c, b=b) * Vb(b=b) for b in range(extents["b"])))


def _raw_coulomb(B, W, extents):
    """Give J by Eq. 6."""
    return _tensor("mn", extents, lambda m, n: sum(B(m=m, n=n, b=c) * W(c=c) for c in range(extents["c"])))


def _raw_exchange_factor(C, B, extents):
    """Give U by Eq. 7 with one integral for both exchange reads: the contract's dense extension."""
    return _tensor("imb", extents, lambda i, m, b: sum(C(i=i, s=s) * B(m=m, n=s, b=b) for s in range(extents["s"])))


def _transform_factor(U, L, extents):
    """Give the transformed exchange factor H by the metric step of Eq. 7."""
    return _tensor("imp", extents, lambda i, m, p: sum(U(i=i, m=m, b=b) * L(b=b, p=p) for b in range(extents["b"])))


def _matrix_square(H, H_again, extents):
    """Give the unscaled exchange sum K2 = 2K, auxiliary outermost and occupied innermost as declared."""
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
