"""Record what upstream's SOAP analysis computes, without changing it.

Upstream builds its statement graph and compares statement groups by calling
``SoapStatement.solve`` again and again. This module wraps the methods that
produce the facts worth recording and files each fact under the ``solve`` call
in progress, in call order. It imports nothing from DaCe: ``capture.py`` passes
the class in, and the tests use a stand-in with the same methods.

>>> import json
>>> class Statement:
...     def __init__(self, name, dom="i*j + i*k + j*k"):
...         self.name, self.subgraph, self.dom, self.variables = name, {name}, dom, []
...         self.inner_tile, self.outer_tile = [], []  # upstream's dataclass fields, empty until a reply
...     def calculate_dominator_size(self):
...         self.Dom_size = self.dom
...     def calculate_H_size(self):
...         self.H_size = "i*j*k"
...     def count_V(self):
...         self.V = "i*j*k"
...     def solve(self, solver):
...         self.calculate_dominator_size(); self.calculate_H_size(); self.count_V()
...         if self.dom == "i*j*k + i*j":  # upstream returns at constant intensity before its solver
...             self.rhoOpts, self.Q = "1", "i*j*k"
...             return
...         if solver is not None:
...             self.parse_solution(solver.send_command(f"{self.Dom_size};{self.H_size}"))
...             self.H_size = "i*j*k"  # upstream overwrites it on the solver path
...         self.Q = "i*j*k/2"
...     def parse_solution(self, reply):
...         self.variables = json.loads(reply)["variables"]  # upstream: sp.symbols(...), in the reply's order
...         self.rhoOpts = "sqrt(S)/2"
>>> class Solver:
...     def send_command(self, request):
...         return '{"variables": ["k", "i", "j"], "rhoOpts": ["sqrt(S)/2"]}'
>>> recorder = Recorder()
>>> recorder.attach(Statement)
>>> solver = recorder.watch(Solver(), "open-solver")
>>> Statement("c_1").solve(solver)
>>> Statement("h_1", "i*j*k + i*j").solve(solver)
>>> [(record["name"], record["branch"]) for record in recorder.solves]
[('c_1', 'solver'), ('h_1', 'constant_intensity')]
>>> recorder.solves[0]["variables"]
['k', 'i', 'j']
>>> recorder.solves[0]["exchanges"]
[{'request': 'i*j + i*k + j*k;i*j*k', 'responder': 'open-solver', 'response': '{"variables": ["k", "i", "j"], "rhoOpts": ["sqrt(S)/2"]}'}]
>>> recorder.solves[0]["Dom_size"], recorder.solves[0]["Q"]
('i*j + i*k + j*k', 'i*j*k/2')
>>> direct = recorder.solves[1]
>>> direct["variables"], direct["exchanges"], direct["replies"], direct["rhoOpts"]
([], [], [], '1')
>>> direct["inner_tile"], direct["outer_tile"], [key for key in ("Xopts", "stream_dim") if key in direct]
([], [], [])
>>> later = Recorder()
>>> later.attach(Statement)
>>> Statement("k_1").solve(None)
>>> len(recorder.solves), [(record["name"], record["branch"]) for record in later.solves]
(2, [('k_1', 'solver_without_exchange')])
"""

import functools
import traceback

WRAPPED = ("solve", "calculate_dominator_size", "calculate_H_size", "count_V", "parse_solution")
STATIC = ("Dom_size", "H_size", "V")
RESULT = ("H_size", "variables", "rhoOpts", "Q", "V", "stream_dim", "Xopts", "inner_tile", "outer_tile", "xpart_dims")
LISTS = ("variables", "Xopts", "inner_tile", "outer_tile", "xpart_dims")


class Recorder:
    """Collect one record per upstream ``solve`` call, in call order."""

    def __init__(self):
        self.solves = []
        self.phase = None
        self._stack = []

    def attach(self, statement_class):
        """Wrap the methods of upstream's ``SoapStatement`` that produce the recorded facts."""
        for name in WRAPPED:
            original = vars(statement_class).get(f"_unrecorded_{name}")
            if original is None:
                original = vars(statement_class)[name]
                setattr(statement_class, f"_unrecorded_{name}", original)
            setattr(statement_class, name, self._wrap(original, name))

    def watch(self, solver, responder=None):
        """File each solver exchange under the ``solve`` call that made it, naming ``responder``."""
        send = solver.send_command

        def send_command(command):
            exchange = {"request": command, "responder": responder}
            if self._stack:
                self._stack[-1]["exchanges"].append(exchange)
            try:
                exchange["response"] = send(command)
            except BaseException as error:
                exchange["error"] = f"{type(error).__name__}: {error}"
                raise
            return exchange["response"]
        solver.send_command = send_command
        return solver

    def _wrap(self, original, name):
        @functools.wraps(original)
        def wrapper(statement, *args, **kwargs):
            """Call the original method and file what it computed."""
            if name == "solve":
                record = describe(statement)
                record.update(phase=self.phase, exchanges=[], error=None)
                self.solves.append(record)
                self._stack.append(record)
                try:
                    return original(statement, *args, **kwargs)
                except BaseException as error:
                    record["error"] = f"{type(error).__name__}: {error}"
                    record["traceback"] = traceback.format_exc()
                    raise
                finally:
                    self._stack.pop()
                    after = describe(statement)
                    record.update({key: after[key] for key in RESULT if key != "H_size" and key in after})
                    record["H_size_after_solve"] = after.get("H_size")
                    record["branch"] = branch(record)
            result = original(statement, *args, **kwargs)
            if name == "parse_solution" and self._stack:
                self._stack[-1]["replies"].append(str(args[0]) if args else None)
            elif self._stack:
                for key in STATIC:
                    if hasattr(statement, key):
                        self._stack[-1][key] = str(getattr(statement, key))
            return result
        return wrapper


def describe(statement):
    """Capture the declaration and, when already computed, the results of one upstream statement."""
    record = {"name": str(getattr(statement, "name", "")),
              "subgraph": sorted(str(node) for node in getattr(statement, "subgraph", ()) or ()),
              "phis": {}, "output_accesses": {}, "replies": []}
    for array, accesses in getattr(statement, "phis", {}).items():
        record["phis"][str(array)] = {str(access): _params(params) for access, params in accesses.items()}
    for array, params in getattr(statement, "output_accesses", {}).items():
        record["output_accesses"][str(array)] = {"baseAccess": str(params.baseAccess), "wcr": bool(params.wcr),
                                                 "ssa_dim": [_spell(dim) for dim in params.ssa_dim]}
    for key in STATIC + RESULT:
        if key != "variables" and hasattr(statement, key):
            value = getattr(statement, key)
            record[key] = [str(item) for item in value] if key in LISTS else str(value)
    # Upstream assigns the variables only in parse_solution, in the reply's order; a direct return has none.
    variables = getattr(statement, "variables", None)
    record["variables"] = [] if variables is None else [str(variable) for variable in variables]
    return record


def branch(record):
    """Name the return branch upstream's ``solve`` took, from the expressions it computed."""
    import sympy as sp
    dom, work = _expression(record.get("Dom_size")), _expression(record.get("H_size"))
    if dom is None or work is None:
        return "unknown"
    if dom == 0 or not dom.free_symbols:
        return "no_free_symbols"
    if sum(sp.degree_list(_leading(dom))) == sum(sp.degree_list(_leading(work))):
        return "constant_intensity"
    if len(dom.free_symbols) != len(work.free_symbols):
        return "free_parameter"
    return "solver" if record.get("exchanges") else "solver_without_exchange"


def _params(params):
    return {"ssa_dim": [_spell(dim) for dim in params.ssa_dim], "offsets": sorted(list(offset) for offset in params.offsets)}


def _spell(value):
    try:
        return str(list(value))
    except TypeError:
        return str(value)


def _expression(text):
    import sympy as sp
    try:
        return sp.sympify(text) if text is not None else None
    except (sp.SympifyError, TypeError, ValueError):
        return None


def _leading(expression):
    import sympy as sp
    try:
        return sp.LT(expression)
    except AttributeError:  # pragma: no cover - SymPy releases name this differently
        return sp.Poly(expression).LT().as_expr()
