"""Declare independently named writers and obtain a finite reference version graph.

This is the correctness oracle for the multiwriter model, not a new
symbolic bound or a replacement for Program. It shares Statement, Access,
Point, Word and the affine domain parser. Only compile_versions materializes the reference graph; geometric
queries do not build it.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from heapq import merge
from math import prod
from types import MappingProxyType

from ._domain_count import NoFormula, count, reaches
from ._domain_image import projection
from ._domain_rules import nested_points, parse_rule
from .model import Point, Program, Statement, Word, _default_order
from ._symbolic_domain import dimension_map, domain_volume


class OrderedProgram:
    """Declare statements in reference order, independently of storage names.

    Inputs name the arrays with initial values; outputs name requested
    final arrays. A common outer loop prefix interleaves the statements
    at each coordinate of that prefix; it defines sources, not a barrier
    for other verified schedules. Repeated access labels denote diagonal
    projections, not additional iteration axes. An accumulation into fresh storage initializes to zero
    only when its own output has no previous version. All ordinary reads
    must see an initial or produced value.

    >>> from deinsum import Access
    >>> scale = Statement(output=Access("C","i"), operands=(Access("C","i"),),
    ...                   reduction="", function=lambda c: 2*c)
    >>> p = OrderedProgram({"i":2}, {"scale":scale, "again":scale}, inputs=("C",), outputs=("C",))
    >>> p.work, p.shapes["C"]
    (4, (2,))
    """

    def __init__(self, extents: Mapping[str, int], statements: Mapping[str, Statement],
                 *, inputs, outputs, shapes=None, outer="", dimension_aliases=None):
        """Check domains and storage without enumerating reference updates."""
        self.extents = MappingProxyType(dict(extents))
        if any(not isinstance(a,str) or len(a)!=1 or not a.isalpha() or
               type(n) is not int or n<1 for a,n in self.extents.items()):
            raise ValueError("expected single-letter axes with positive integral extents")
        aliases = dict(dimension_aliases or {})
        if (aliases.keys()-self.extents.keys() or any(not isinstance(s,str) or not s.isidentifier()
                    or s in ("S","X") for s in aliases.values())):
            raise ValueError("name declared axes with symbolic identifiers other than S and X")
        sizes = {}
        if any(sizes.setdefault(symbol,self.extents[a])!=self.extents[a] for a,symbol in aliases.items()):
            raise ValueError("axes with the same symbolic name must have equal extents")
        self.dimension_aliases = MappingProxyType(aliases)
        if (not isinstance(outer,str) or len(set(outer))!=len(outer) or not set(outer)<=self.extents.keys()):
            raise ValueError("name distinct declared outer axes")
        self.outer = outer
        if not isinstance(statements,Mapping):
            raise ValueError("statements must map distinct IDs to statements")
        self.statements = MappingProxyType(dict(statements))
        if not self.statements or any(not isinstance(n,str) or not n or not isinstance(s,Statement)
                                      for n,s in self.statements.items()):
            raise ValueError("name nonempty distinct statement IDs")
        self.inputs, self.outputs = tuple(inputs), tuple(outputs)
        if (len(set(self.inputs)) != len(self.inputs) or not self.outputs or
                len(set(self.outputs)) != len(self.outputs)):
            raise ValueError("name distinct inputs and nonempty distinct outputs")
        declared = {a.name for s in self.statements.values() for a in s.accesses}
        writers = {s.output.name for s in self.statements.values()}
        if not set(self.inputs) <= declared or not set(self.outputs) <= writers:
            raise ValueError("inputs must be declared storage and outputs must have a writer")
        if declared - writers - set(self.inputs):
            raise ValueError("every storage array without a writer must be an input")
        given = {} if shapes is None else dict(shapes)
        if set(given)-declared or any(not isinstance(shape,(list,tuple)) or
                                      any(type(n) is not int or n<1 for n in shape)
                                      for shape in given.values()):
            raise ValueError("state positive integral shapes of declared storage")
        shifted = {a.name for s in self.statements.values() for a in s.accesses if a.has_offsets}
        if shifted - given.keys():
            raise ValueError("state shapes for offset storage")
        rules, axes, works, tensors = {}, {}, {}, {}
        for name,s in self.statements.items():
            domain = "".join(dict.fromkeys(s.output.axes))+s.reduction
            if len(domain)!=len(set(domain)) or not set(domain)<=self.extents.keys():
                raise ValueError(f"invalid free or reduction axes of {name}")
            domain_axes = s.order or "".join(a for a in self.extents if a in domain)
            if sorted(domain_axes)!=sorted(domain):
                raise ValueError(f"invalid loop order of {name}")
            loop = s.order or _default_order(domain_axes,s.reduction)
            if not loop.startswith(self.outer):
                raise ValueError(f"{name}: loop order must start with common outer prefix {self.outer!r}")
            rule = parse_rule(name,domain,loop,self.extents,s.bounds)
            rules[name], axes[name], works[name] = rule,domain_axes,count(rule)
            image = reaches(rule)
            for access in s.accesses:
                if (not isinstance(access.name,str) or not access.name or
                        not isinstance(access.axes,str) or
                        not set(access.axes)<=set(domain)):
                    raise ValueError(f"invalid access in {name}: {access}")
                derived = tuple(self.extents[a] for a in access.axes)
                shape = tuple(given.get(access.name,derived))
                if len(shape)!=len(derived) or tensors.setdefault(access.name,shape)!=shape:
                    raise ValueError(f"inconsistent shape of {access.name}")
                for a,offset,n in zip(access.axes,access.offsets,shape,strict=True):
                    span = image[a]
                    if span is not None and (span[0]+offset<0 or span[1]+offset>=n):
                        raise ValueError(f"access outside shape of {access.name} in {name}")
        self.shapes = MappingProxyType(tensors)
        self.axes = MappingProxyType(axes)
        self._rules = MappingProxyType(rules)
        self._work = MappingProxyType(works)

    @classmethod
    def from_program(cls, program: Program) -> "OrderedProgram":
        """Adapt the existing unique-writer declaration without renaming storage."""
        return cls(program.extents,program.statements,inputs=program.inputs,outputs=program.outputs,
                   shapes={n:t.shape for n,t in program.tensors.items()},dimension_aliases=program.dimension_aliases)

    @property
    def work(self) -> int:
        """Count prescribed updates without materializing the graph."""
        return sum(self._work.values())

    def work_of(self, name: str) -> int:
        """Return the exact cardinality of one statement's domain."""
        return self._work[name]

    def statement(self, name: str) -> Statement:
        """Return the statement with the given independent ID."""
        return self.statements[name]

    def symbolic_work(self, *, dimensions=None):
        """Derive supported domain polynomials before enumerating versions.

        Reuse the exact ordered-domain counter; return None for unsupported
        domains and verify every polynomial at the declared specialization.
        No projection cap or I/O coefficient is asserted.
        """
        aliases = dict(dimension_map(self,dimensions))
        values = {symbol:self.extents[a] for a,symbol in aliases.items()}
        volumes = {n:domain_volume(self,n,aliases) for n in self.statements}
        for name,volume in volumes.items():
            if volume is not None and volume.evaluate(values)!=self.work_of(name):
                raise ValueError(f"symbolic work disagrees with domain of {name}")
        return volumes

    def compulsory_floor(self) -> int:
        """Bound compulsory traffic by exact individual image sizes, without a graph.

        For initially backed storage whose writers all consume their prior
        version, each accessed address must ultimately read its input.
        Every updated final address must be stored. Take maxima within
        each array (not sums of potentially overlapping images). If a
        projection has no counting formula, omit that image.
        """
        reads, writes = {}, {}
        initial = set(self.inputs) - {s.output.name for s in self.statements.values()
                                      if not s.accumulates}
        def image(name, access):
            rule = self._rules[name]
            selected = tuple(rule.loop_order.index(a) for a in set(access.axes))
            try:
                projected = projection(rule, selected)
                return 0 if projected is None else count(projected)
            except NoFormula:
                return 0
        for name,s in self.statements.items():
            accesses = (*s.operands,s.output) if s.accumulates else s.operands
            for a in accesses:
                if a.name in initial:
                    reads[a.name] = max(reads.get(a.name,0),image(name,a))
            if s.output.name in self.outputs:
                a = s.output
                writes[a.name] = max(writes.get(a.name,0),image(name,a))
        return sum(reads.values())+sum(writes.values())

    def loop_order(self, name: str) -> str:
        """Return the reference loop order of a named statement."""
        return "".join(self._rules[name].loop_order)

    def _points(self, name: str):
        """Enumerate a statement in its own reference loop order."""
        rule = self._rules[name]
        positions = tuple(rule.loop_order.index(a) for a in self.axes[name])
        for indices in nested_points(rule,positions):
            yield Point(name,indices)

    def points(self):
        """Interleave statements per common outer prefix, without sorting all updates."""
        if not self.outer:
            for name in self.statements:
                yield from self._points(name)
            return
        stages = {name:i for i,name in enumerate(self.statements)}
        def key(point):
            """Order by outer coordinates and then by the declared statement stage."""
            axes = self.axes[point.statement]
            return (*[point.indices[axes.index(a)] for a in self.outer],stages[point.statement])
        yield from merge(*(self._points(n) for n in self.statements),key=key)

    def words(self, point: Point) -> tuple[Word,...]:
        """Return operand words and the written word at a valid point."""
        axes = self.axes.get(point.statement)
        if (axes is None or len(point.indices)!=len(axes) or
                any(type(i) is not int or not 0<=i<self.extents[a] for a,i in zip(axes,point.indices))):
            raise ValueError(f"out-of-domain update: {point}")
        rule = self._rules[point.statement]
        if not rule.contains(tuple(point.indices[axes.index(a)] for a in rule.loop_order)):
            raise ValueError(f"out-of-domain update: {point}")
        return tuple(Word(a.name,a.coordinates(point.indices,axes)) for a in self.statements[point.statement].accesses)


@dataclass(frozen=True)
class Version:
    """Identify one value of a physical word, initial when writer is None."""
    word: Word
    writer: Point | None = None


@dataclass(frozen=True)
class VersionUpdate:
    """Record ordered read versions, output version and physical predecessor.

    Reads follow operand order plus the implicit accumulator, if any.
    None in reads means a fresh accumulator's free zero, not a memory
    word. prior is the previous physical version even for an assignment
    that does not read it. None there means previously uninitialized.
    """
    reads: tuple[Version | None,...]
    output: Version
    prior: Version | None


@dataclass(frozen=True)
class VersionGroup:
    """Describe finite value boundaries of a subset of original statements."""
    statements: tuple[str,...]
    work: int
    initial_reads: frozenset[Version]
    imports: frozenset[Version]
    exports: frozenset[Version]
    final_outputs: frozenset[Version]


@dataclass(frozen=True)
class VersionLedger:
    """Hold the finite source graph and exact compulsory address ledger."""
    program: OrderedProgram
    records: Mapping[Point,VersionUpdate]
    initial_reads: frozenset[Version]
    final: Mapping[Word,Version]

    @property
    def compulsory(self) -> int:
        """Count initial reads and stores of changed requested final words."""
        return len(self.initial_reads)+len(self.final)

    def group(self, statements) -> VersionGroup:
        """Describe the actual produced-version edges crossing a group boundary."""
        names = tuple(statements)
        if not names or len(set(names))!=len(names) or not set(names)<=self.program.statements.keys():
            raise ValueError("name nonempty distinct declared statements")
        selected = set(names)
        initial, imports, exports = set(),set(),set()
        for point,record in self.records.items():
            for source in record.reads:
                if source is None:
                    continue
                if point.statement in selected:
                    if source.writer is None:
                        initial.add(source)
                    elif source.writer.statement not in selected:
                        imports.add(source)
                elif source.writer is not None and source.writer.statement in selected:
                    exports.add(source)
        return VersionGroup(tuple(n for n in self.program.statements if n in selected),
                            sum(self.program.work_of(n) for n in selected),
                            frozenset(initial),frozenset(imports),frozenset(exports),
                            frozenset(v for v in self.final.values() if v.writer.statement in selected))


def compile_versions(program: OrderedProgram) -> VersionLedger:
    """Build the finite last-writer oracle in reference order.

    The compulsory floor is independent of grouping; an old version of
    an output is not itself a required store. No geometric proof is made
    by enumerating updates. For large programs use a future symbolic
    source/image analysis instead.
    """
    last, records, initial = {},{},set()
    def prior(word):
        """Resolve the current physical version or an absent fresh word."""
        return last.get(word,Version(word) if word.array in program.inputs else None)
    for point in program.points():
        s = program.statements[point.statement]
        *operands,dest = program.words(point)
        before = prior(dest)
        reads = []
        for access,word in zip(s.operands,operands,strict=True):
            source = prior(word)
            if source is None and access!=s.output:
                raise ValueError(f"read before initialization: {point}, {word}")
            reads.append(source)
        if s.function is None:
            reads.append(before)
        initial.update(v for v in reads if v is not None and v.writer is None)
        output = Version(dest,point)
        records[point] = VersionUpdate(tuple(reads),output,before)
        last[dest] = output
    final = {w:v for w,v in last.items() if w.array in program.outputs}
    written = Counter(w.array for w in final)
    for name in program.outputs:
        if name not in program.inputs and written[name]!=prod(program.shapes[name]):
            raise ValueError(f"fresh output {name} has unwritten words")
    if len(records)!=program.work:
        raise ValueError("reference enumeration disagrees with counted work")
    return VersionLedger(program,MappingProxyType(records),frozenset(initial),MappingProxyType(final))
