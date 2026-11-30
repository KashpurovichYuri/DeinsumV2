"""Generate Figure 1 from the standard 2-by-2 GEMM statement.

Run ``python3 -m papers.notes.gemm_figure`` from the repository root.
Graphviz's neato renders the vector PDF. Coordinates here are page layout;
all incidence, edge labels, and the excerpt boundary come from gemm.graphs.
"""

from pathlib import Path
import subprocess

from gemm.graphs import address_groups, dependency_excerpt
from gemm.model import Gemm, Update, Word


def digits(point):
    return "".join(str(index) for index in point)


def label(word):
    return f"{word.array}{word.row}{word.col}"


def node(name, text, xy, style=""):
    x, y = xy
    return f'{name} [label="{text}", pos="{x},{y}!" {style}];'


def cube(program):
    # Oblique projection of the three axes. Draw an edge only if the two
    # updates are incident to the same address in the computed view.
    positions = {p: (18 + 84*p.j + 32*p.k, 22 + 64*p.i + 29*p.k) for p in program.points()}
    for p, xy in positions.items():
        yield node("c" + digits(p), digits(p), xy, 'style="rounded,filled"')
    for word, members in address_groups(program).items():
        u, v = sorted(members)
        ux, uy = positions[u]
        vx, vy = positions[v]
        if u.j != v.j:      # horizontal, draw label outside the face
            dx, dy = (-8 if u.k else 2), (8 if u.i else -8)
        elif u.i != v.i:    # vertical, clear the crossing horizontal edge
            dx, dy = (11 if u.j or u.k else -11), (-12 if u.k else 8)
        else:               # oblique
            dx, dy = (3, -5) if u.j else (-4, 5)
        yield f'c{digits(u)} -> c{digits(v)} [dir=none];'
        xy = ((ux + vx) / 2 + dx, (uy + vy) / 2 + dy)
        yield node("w" + label(word), label(word), xy, 'shape=plaintext style="" fontsize=8')


def dag(program):
    first, other, later = Update(0, 0, 0), Update(0, 1, 0), Update(0, 0, 1)
    view = dependency_excerpt(program, (first, other, later))
    updates = {first: (302, 92), other: (302, 39), later: (422, 92)}
    # Input rows keep the shared operand between its two consumers.
    shared, b0, c0 = program.statement.words(first)
    _, b1, c1 = program.statement.words(other)
    a2, b2, _ = program.statement.words(later)
    inputs = {b0: (205, 122), c0: (205, 97), shared: (205, 67),
              c1: (205, 38), b1: (205, 13), a2: (385, 128), b2: (454, 128)}
    for u in sorted(view.updates):
        yield node("u" + digits(u), digits(u), updates[u], 'style="rounded,filled"')
    sources = {edge.source for edge in view.edges if isinstance(edge.source, Word)}
    for w in sorted(sources):
        text = label(w)
        if w.array == program.statement.output.name:
            text = "0[" + text + "]"
        yield node("s" + label(w), text, inputs[w], 'shape=ellipse fillcolor=white')
    for edge in sorted(view.edges, key=repr):
        v = edge.consumer
        target = "u" + digits(v)
        if isinstance(edge.source, Word):
            yield f's{label(edge.source)} -> {target};'
            continue
        u = edge.source
        x, y = updates[u]
        style = "solid"
        if v not in view.updates:
            yield node(target, digits(v), (422, y), 'style="rounded,dashed" color=gray')
            style = "dashed"
        yield f'u{digits(u)} -> {target} [style={style}];'
        version = f"{label(edge.word)} (v{u.k + 1})"
        yield node("v" + digits(u), version, (x + 60, y + 8), 'shape=plaintext style="" fontsize=9')


if __name__ == "__main__":
    program = Gemm(2, 2, 2)
    lines = [
        "digraph Figure {",
        'graph [overlap=true splines=line margin=0 pad=0.04];',
        'node [shape=box style=filled fillcolor="#edf3f7" color="#415e70" '
        'width=0 height=0 margin="0.045,0.025" fontname="Helvetica" fontsize=10];',
        'edge [color="#385264" arrowsize=0.65];',
        node("left", "(a)  Shared addresses", (74, 151), 'shape=plaintext style="" fontsize=12'),
        node("right", "(b)  Scalar value dependencies", (330, 151), 'shape=plaintext style="" fontsize=12'),
        *cube(program), *dag(program), "}",
    ]
    output = Path(__file__).with_name("gemm-views.pdf")
    subprocess.run(["neato", "-n2", "-Tpdf", "-o", output], input="\n".join(lines), text=True, check=True)
