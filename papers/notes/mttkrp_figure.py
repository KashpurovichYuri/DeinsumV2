"""Generate the array graph and one scalar fan-out in the MTTKRP note (Graphviz)."""

from pathlib import Path
import subprocess

from deinsum.model import Word
from deinsum.kernels.mttkrp import mttkrp


def figure() -> str:
    """Draw the tensor dependencies and consumers of one completed product."""
    p = mttkrp(2, 2, 2, 2)
    lines = [
        'digraph { rankdir=LR; graph [fontname="Helvetica"];',
        'node [fontname="Helvetica", style=filled, fillcolor="#edf6fa"];',
        'edge [fontname="Helvetica", fontsize=11, color="#37526b"];',
        'subgraph cluster_sdg { label="Array dependencies";',
    ]
    for access, dest in p.array_edges():
        if access.name != dest:
            lines.append(f'{access.name} -> {dest} [label="{access.axes}"];')
    lines.extend(['}', 'subgraph cluster_scalar { label="One produced value";',
                  'value [label="x[0,0,0]", fillcolor="#e2f1dc"];'])
    consumers = p.address_groups(p.points("u"))[Word("x", (0, 0, 0))]
    for n, point in enumerate(sorted(consumers, key=lambda pt: pt.indices)):
        lines.append(f'c{n} [label="u update {point.indices}"]; value -> c{n};')
    return "\n".join([*lines, '}', 'u -> value [style=invis];', '}'])


if __name__ == "__main__":
    dest = Path(__file__).with_name("mttkrp-graph.pdf")
    subprocess.run(["dot", "-Tpdf", "-o", dest], input=figure(), text=True, check=True)
