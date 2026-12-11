"""Draw research note 2's access-annotated SDG from its contraction declaration.

Run ``python3 -m papers.notes.fusion_figure`` from the repository root (Graphviz).
"""

from pathlib import Path
import subprocess

from deinsum.kernels.fusion import fusion


def figure() -> str:
    """Draw the fused statement group with edges from the declared accesses."""
    program = fusion(2, 2, 2)
    lines = [
        'digraph { rankdir=LR; bgcolor="transparent";',
        'node [shape=ellipse, style=filled, fontname="Helvetica", fillcolor="#e6f3fa"];',
        'edge [fontname="Helvetica", fontsize=11, color="#37526b"];',
        'subgraph cluster_fused { label="fused group"; labelloc=b; style=dashed;',
    ]
    for name in program.statements:
        role = "output" if name in program.outputs else "intermediate"
        lines.append(f'{name} [label="{name}\\n{role}", fillcolor="#e2f1dc"];')
    lines.append('}')
    for access, target in program.array_edges():
        label = f"{access.name}[{','.join(access.axes)}]"
        lines.append(f'{access.name} -> {target} [label="{label}"];')
    return "\n".join([*lines, "}"])


if __name__ == "__main__":
    dest = Path(__file__).with_name("fusion-sdg.pdf")
    subprocess.run(["dot", "-Tpdf", "-o", dest], input=figure(), text=True, check=True)
