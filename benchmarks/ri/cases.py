"""Read dense RI benchmark contracts without importing a planner or numerical runtime."""

import json
from copy import deepcopy
from math import prod
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_case(fixture, route="iteration", *, iterations=1, ranks=1, placement="supplied"):
    """Read one case as ordinary JSON data, with flat input values in declared axis order.

    >>> case = load_case("unequal")
    >>> case["inputs"]["G"]["shape"], list(case["outputs"])
    ([4, 4, 2], ['Y'])
    >>> [s["name"] for s in load_case("odd", "full", iterations=2)["stages"]]
    ['transform', 'iteration', 'iteration']
    >>> load_case("unit", ranks=2)["distribution"]["G_slices"]
    [[0, 1], [1, 1]]
    """
    manifest = json.loads((HERE / "manifest.json").read_text())
    data = json.loads((HERE / "fixtures.json").read_text())
    if manifest["revision"] != "dense-ri-v2" or manifest["revision"] != data["revision"]:
        raise ValueError("unsupported or mismatched RI revision")
    if fixture not in manifest["fixtures"] or route not in (manifest["stages"].keys() | manifest["repeat"].keys()):
        raise ValueError(f"unknown RI fixture or route: {fixture!r}, {route!r}")
    spec = manifest["fixtures"][fixture]
    n, a, o = spec["shape"]
    extents = dict(m=n, n=n, r=n, s=n, b=a, c=a, p=a, i=o)
    storage_axes = _storage_axes(manifest)

    def tensor(name):
        """Describe a tensor's axes and shape in storage order."""
        axes = storage_axes[name]
        return {"axes": axes, "shape": [extents[axis] for axis in axes]}

    repeat = manifest["repeat"].get(route, {})
    if type(iterations) is not int or iterations not in (1, 2) or (iterations == 2 and not repeat):
        raise ValueError("only full and raw have a second iteration in this revision")
    names = [repeat["setup"]] if "setup" in repeat else []
    names.extend([repeat.get("body", route)] * iterations)
    values = data["fixtures"][fixture]
    stages, inputs, outputs = [], {}, {}
    retained = set()
    for index, name in enumerate(names):
        stage = manifest["stages"][name]
        # A local path uses the same symbols each time; only its entry and exit identities change.
        rename = manifest["second_iteration"] if iterations == 2 and index == len(names) - 1 else {}
        entry = _identities(stage["inputs"], rename)
        exit_ids = _identities(stage["outputs"], rename)
        for key, identity in entry.items():
            if identity in inputs or identity in outputs:
                retained.add(identity)
                continue
            inputs[identity] = dict(tensor(key), values=values[identity])
            if len(values[identity]) != prod(inputs[identity]["shape"]):
                raise ValueError(f"{identity} values do not fill its declared shape")
        for key, identity in exit_ids.items():
            outputs[identity] = tensor(key)
        path = [deepcopy(manifest["operations"][op]) for op in stage["path"]]
        stages.append(dict(name=name, inputs=entry, outputs=exit_ids, path=path))
    final = set(stages[-1]["outputs"].values())
    for identity in retained - final:
        # Carried to a later stage: not an observable unless the last stage stores it too.
        outputs.pop(identity, None)
    tolerance = manifest["tolerances"]["rounding" if spec["kind"] == "rounding" else "exact"]
    distribution = _distribution(manifest, route, a, ranks, placement)
    reassociation = manifest["reassociation"]["local" if ranks == 1 else "auxiliary"]
    return {
        "revision": manifest["revision"], "seed": manifest["seed"], "storage": manifest["storage"],
        "fixture": fixture, "shape": spec["shape"], "kind": spec["kind"], "boundary": route,
        "distribution": distribution, "R": 0 if route == "transform" else iterations,
        "retain": sorted(retained), "invariant": repeat.get("invariant", []),
        "arithmetic": dict(tolerance, reassociation=reassociation), "recomputation": manifest["recomputation"],
        "inputs": inputs, "outputs": outputs, "stages": stages,
    }


def _storage_axes(manifest):
    """Derive each contraction's storage axes from its result subscripts and refuse a second definition that differs.

    This compares result subscripts only, across every route: an operand's subscripts and a layout that
    one definition gives are not compared.
    """
    axes = manifest["axes"].copy()
    for op in manifest["operations"].values():
        if "einsum" in op:
            name = op["output"]
            _, result = op["einsum"].split("->")
            if name in axes and axes[name] != result:
                raise ValueError(f"conflicting RI storage axes for {name}: {axes[name]} and {result}")
            axes[name] = result
    return axes


def _identities(names, rename):
    """Map stage-local tensor names to their identities in this iteration."""
    return {name: rename.get(name, name) for name in names}


def _distribution(manifest, route, auxiliaries, ranks, placement):
    """Specify the initial copies, required placement and half-open auxiliary slices by rank."""
    if type(ranks) is not int or ranks not in (1, 2, 3, 4):
        raise ValueError("this revision covers one to four ranks")
    if ranks == 1 and placement == "supplied":
        return manifest["local"]
    if route != "iteration" or ranks == 1 or placement not in manifest["placement"]:
        raise ValueError("only a multi-rank supplied-G iteration has supplied or charged placement")
    width, extra = divmod(auxiliaries, ranks)
    starts = [r * width + min(r, extra) for r in range(ranks + 1)]
    return dict(manifest["auxiliary"], **manifest["placement"][placement], p=ranks, placement=placement,
                G_slices=[[starts[r], starts[r + 1]] for r in range(ranks)])


def compulsory_words(case):
    """Count required reads and final stores in scalar words for a published sequential stage.

    >>> [compulsory_words(load_case("eight", route)) for route in ("iteration", "pair", "fock")]
    [656, 720, 720]
    """
    _require_published(case)
    distribution = case["distribution"]
    # The published distribution fixes fast memory empty at entry; the check above holds the record to it.
    if distribution["p"] != 1 or len(case["stages"]) != 1:
        raise ValueError("the floor requires one sequential stage on one rank")
    return sum(prod(tensor["shape"]) for side in ("inputs", "outputs") for tensor in case[side].values())


def require_match(left, right):
    """Reject differing case contracts; keep solver and implementation provenance outside the case.

    >>> require_match(load_case("odd"), load_case("odd"))
    >>> require_match(load_case("odd"), load_case("odd", "pair"))
    Traceback (most recent call last):
        ...
    ValueError: different RI contracts: boundary, outputs, stages
    """
    _require_published(left, right)


def _require_published(case, *copies):
    """Check all records against one published case, even if they omit the same field."""
    try:
        distribution = case["distribution"]
        published = load_case(case["fixture"], case["boundary"], iterations=case["R"] or 1,
                              ranks=distribution["p"], placement=distribution["placement"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"missing or invalid RI contract field: {error}") from error
    # Compare JSON fields, not Python values: False == 0 and True == 1.
    cases = (published, case, *copies)
    differences = []
    for key in sorted(set().union(*cases)):
        fields = [json.dumps(record[key], sort_keys=True, allow_nan=False) if key in record else None
                  for record in cases]
        if len(set(fields)) != 1:
            differences.append(key)
    if differences:
        raise ValueError("different RI contracts: " + ", ".join(differences))
