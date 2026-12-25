"""Regenerate the shared RI inputs with NumPy; readers need only the JSON files."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def fixture(description, seed):
    """Draw dense inputs in a fixed order and prepare the supplied G and X."""
    n, a, o = description["shape"]
    rng = np.random.default_rng(seed)
    B = rng.integers(-1, 2, (n, n, a))
    L = np.eye(a, dtype=int) - np.eye(a, k=-1, dtype=int)
    D = rng.integers(-3, 4, (n, n))
    C = rng.integers(-3, 4, (o, n))
    h = rng.integers(-3, 4, (n, n))
    D2 = rng.integers(-3, 4, (n, n))
    C2 = rng.integers(-3, 4, (o, n))
    if not h.any():
        h[0, 0] = 1  # Even the scalar Fock control must distinguish F from Y.
    if description["kind"] == "symmetric":
        i, j = np.tril_indices(n, -1)
        for array in (B, D, D2, h):
            array[i, j] = array[j, i]
    arrays: dict[str, np.ndarray] = {"B": B, "D": D, "C": C, "h": h, "D2": D2, "C2": C2}
    if description["kind"] == "rounding":
        arrays = {name: array / 10 for name, array in arrays.items()}
    arrays["L"] = L
    arrays["G"] = arrays["B"] @ L
    arrays["X"] = L @ L.T
    return {name: array.ravel().tolist() for name, array in arrays.items()}


def main():
    """Write the versioned inputs beside the manifest, one C-order vector per tensor."""
    manifest = json.loads((HERE / "manifest.json").read_text())
    data = {name: fixture(spec, manifest["seed"]) for name, spec in manifest["fixtures"].items()}
    rows = []
    for name, arrays in data.items():
        vectors = [f'      "{key}": {json.dumps(values, allow_nan=False)}' for key, values in arrays.items()]
        rows.append(f'    "{name}": {{\n' + ",\n".join(vectors) + "\n    }")
    header = '{\n  "revision": ' + json.dumps(manifest["revision"]) + ',\n  "fixtures": {\n'
    (HERE / "fixtures.json").write_text(header + ",\n".join(rows) + "\n  }\n}\n")


if __name__ == "__main__":
    main()
