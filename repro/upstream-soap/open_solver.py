"""Answer upstream SOAP solver requests with open, numerically checked closed forms.

Upstream's ``SoapStatement.solve`` sends one request string,
``"<Dom_size>;<H_size>"``, to its solver and expects JSON naming the iteration
variables, the optimal intensity, the tile as a function of the partition size
``X``, and the best ``X`` as a function of the fast-memory size ``S``. Upstream's
own solver is a MATLAB server. This module derives the same answer in the open.

The request is read as the box optimization upstream poses: maximize the monomial
``H`` over tile lengths ``v >= 1`` subject to the posynomial ``Dom <= X``. Three
exact steps replace upstream's symbolic KKT solve:

1. a fractional cover of the variables by the monomials of ``Dom`` (a tiny linear
   program solved exactly), giving weights ``w`` and the exponent
   ``alpha = sum(w)`` of the work bound ``H <= C * X**alpha``;
2. the tile at which every weighted monomial takes its share ``w_m * X / alpha``,
   with variables the cover over-satisfies pinned to their lower bound one;
3. the budget ``X = alpha * S / (alpha - 1)`` at which the intensity ``H / (X - S)``
   is least, since the traffic bound is the work divided by that intensity.

Every answer is then checked against a numerical solve of the same optimization.
A request without such a closed form is rejected, never guessed.

>>> print(solve("i*j + i*k + j*k;i*j*k").intensity)
sqrt(S)/2
>>> solve("i*j*k + i*l + j*l + k*l;i*j*k*l").budget
5*S/2
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
import math
import re

import sympy as sp

X, S = sp.symbols("X S", positive=True)
_IDENTIFIERS = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class UnsupportedRequest(ValueError):
    """Reject a request whose closed form this solver does not derive."""


@dataclass(frozen=True)
class Solution:
    """Describe one answered request in upstream's symbols ``X`` and ``S``.

    >>> solution = solve("i*j + i*k + j*k;i*j*k")
    >>> solution.variables
    ('i', 'j', 'k')
    >>> solution.tile_texts
    ('(X/3)**(1/2)', '(X/3)**(1/2)', '(X/3)**(1/2)')
    >>> str(solution.work)
    'sqrt(3)*X**(3/2)/9'
    """

    variables: tuple[str, ...]
    tiles: tuple[sp.Expr, ...]
    tile_texts: tuple[str, ...]
    work: sp.Expr
    budget: sp.Expr
    intensity: sp.Expr

    def response(self) -> str:
        """Format the solution as upstream's solver replies, in MATLAB's field names."""
        def texts(values):
            return [str(value) for value in values]
        return json.dumps({
            "variables": list(self.variables),
            "rhoOpts": texts([self.intensity]),
            "varsOpt": list(self.tile_texts),
            "Xopts": texts([self.budget]),
            "inner_tile": texts([_tidy(tile.subs(X, self.budget)) for tile in self.tiles]),
            "outer_tile": texts([_tidy(tile.subs(X, S)) for tile in self.tiles]),
        })


def parse_request(request: str) -> tuple[sp.Expr, sp.Expr]:
    """Split a request into ``Dom`` and ``H`` over its own variables.

    >>> str(parse_request("i*j + i*k + j*k;i*j*k")[0])
    'i*j + i*k + j*k'
    """
    if request.count(";") != 1:
        raise UnsupportedRequest(f"a request is '<Dom_size>;<H_size>', not {request!r}")
    dom_text, _, out_text = request.partition(";")
    names = sorted(set(_IDENTIFIERS.findall(request)))
    if any("S" in name for name in names):
        raise UnsupportedRequest(f"upstream rewrites every 'S' in a reply, so {names} cannot be answered")
    symbols = {name: sp.Symbol(name, positive=True) for name in names}
    try:
        dom = sp.sympify(dom_text.replace("^", "**"), locals=symbols)
        out = sp.sympify(out_text.replace("^", "**"), locals=symbols)
    except sp.SympifyError as error:
        raise UnsupportedRequest(f"cannot parse {request!r}: {error}") from error
    return sp.expand(dom), sp.expand(out)


def solve(request: str) -> Solution:
    """Derive the closed-form answer to one upstream solver request.

    >>> solve("j*l + k*l;j*k*l").tile_texts
    ('X/2', 'X/2', '1')
    >>> solve("i*j*k + j*k*l + i*l;i*j*k*l").tile_texts
    ('(X/3)**(1/2)', '(X/3)**(1/4)', '(X/3)**(1/4)', '(X/3)**(1/2)')
    >>> solve("i*j + i;i*j")
    Traceback (most recent call last):
    ...
    open_solver.UnsupportedRequest: no closed form: every optimal cover leaves the monomial i at weight zero
    """
    dom, out = parse_request(request)
    names = sorted(str(symbol) for symbol in dom.free_symbols | out.free_symbols)
    variables = [sp.Symbol(name, positive=True) for name in names]
    target = _degrees(out, variables, "work")
    terms = _terms(dom, variables)
    exponents = [exponent for _, exponent in terms]
    coefficients = [coefficient for coefficient, _ in terms]
    _, covers = _covers(exponents, target)
    positive = sorted((weights for weights in covers if all(weights)),
                      key=lambda weights: sum(sum(weights[m] * exponents[m][i] for m in range(len(exponents))) > target[i]
                                              for i in range(len(target))))
    if not positive:
        zero = next(index for index, weight in enumerate(covers[0]) if weight == 0)
        raise UnsupportedRequest(f"no closed form: every optimal cover leaves the monomial "
                                 f"{_name(exponents[zero], names)} at weight zero")
    for weights in positive:
        tile = _tile(exponents, coefficients, target, weights)
        if tile is not None:
            break
    else:
        raise UnsupportedRequest(f"no closed-form tile makes each monomial of {request!r} take its weighted share")
    presented = [_present(logs, exponent) for logs, exponent in tile]
    tiles = tuple(expression for expression, _ in presented)
    work = out.xreplace(dict(zip(variables, tiles)))
    degree = sum(power * exponent for power, (_, exponent) in zip(target, tile))
    if degree > 1:
        budget = _tidy(sp.Rational(degree) * S / (degree - 1))
        intensity = _tidy(work.subs(X, budget) / (budget - S))
    elif degree == 1:
        budget = sp.oo
        intensity = _tidy(sp.limit(work / (X - S), X, sp.oo))
    else:
        raise UnsupportedRequest(f"no finite budget optimizes the intensity when the work grows as X**{degree}")
    return Solution(tuple(names), tiles, tuple(text for _, text in presented), work, budget, intensity)


class OpenSolver:
    """Stand in for upstream's ``Solver``: upstream calls only the methods defined here.

    >>> solver = OpenSolver(check=False)
    >>> solver.start_solver()
    >>> solver.set_timeout(60)
    >>> json.loads(solver.send_command("i*j + i*k + j*k;i*j*k"))["Xopts"]
    ['3*S']
    >>> solver.end_solver()
    >>> solver.status, len(solver.log)
    ('disconnected', 1)
    """

    def __init__(self, check: bool = True):
        self.check = check
        self.log = []
        self.status = "disconnected"

    def start_solver(self):
        """Match upstream's connection protocol without a server."""
        self.status = "connected"

    def set_timeout(self, timeout):
        """Accept the timeout upstream sets; nothing here can time out."""

    def end_solver(self):
        """Match upstream's shutdown protocol without a server."""
        self.status = "disconnected"

    def send_command(self, command):
        """Answer one request and log it together with its numerical check."""
        solution = solve(command)
        entry = {"request": command}
        entry["check"] = numerical_check(command, solution) if self.check else None
        self.log.append(entry)
        if self.check and not entry["check"].get("passed"):
            raise UnsupportedRequest(f"numerical check did not pass for {command!r}: {entry['check']}")
        entry["response"] = solution.response()
        return entry["response"]


def numerical_check(request: str, solution: Solution, budgets=(64, 1000, 10**4)) -> dict:
    """Compare a closed form with a numerical solve of the same optimization.

    >>> report = numerical_check("i*j + i*k + j*k;i*j*k", solve("i*j + i*k + j*k;i*j*k"))
    >>> report["passed"], len(report["tile"])
    (True, 3)
    """
    try:
        import numpy as np
        from scipy.optimize import minimize, minimize_scalar
        from scipy.special import logsumexp
    except ImportError as error:  # pragma: no cover - the pinned environment ships SciPy
        return {"skipped": str(error)}
    dom, out = parse_request(request)
    names = sorted(str(symbol) for symbol in dom.free_symbols | out.free_symbols)
    variables = [sp.Symbol(name, positive=True) for name in names]
    target = np.array(_degrees(out, variables, "work"), dtype=float)
    work_at = sp.lambdify(variables, out, "numpy")
    terms = _terms(dom, variables)
    matrix = np.array([exponent for _, exponent in terms], dtype=float)
    log_coefficients = np.log([float(coefficient) for coefficient, _ in terms])

    def soft_weights(y):
        totals = log_coefficients + matrix @ y
        return np.exp(totals - logsumexp(totals))

    def log_sum(y):
        return float(logsumexp(log_coefficients + matrix @ y))

    def maximize(budget, start):
        def run(y):
            return minimize(lambda y: -target @ y, y, jac=lambda y: -target, bounds=[(0, None)] * len(start),
                            constraints=[{"type": "ineq", "fun": lambda y: math.log(budget) - log_sum(y),
                                          "jac": lambda y: -soft_weights(y) @ matrix}],
                            method="SLSQP", options={"maxiter": 1000, "ftol": 1e-14}).x
        point = run(run(start))
        return point if log_sum(point) <= math.log(budget) + 1e-9 else None

    rows = []
    for budget in budgets:
        closed = float(solution.work.subs(X, budget))
        starts = [np.zeros(len(names)), np.ones(len(names))]
        try:
            starts.append(np.array([math.log(float(tile.subs(X, budget))) for tile in solution.tiles]))
        except (ValueError, TypeError):
            pass
        points = [point for point in (maximize(budget, start) for start in starts) if point is not None]
        numeric = max((float(work_at(*np.exp(point))) for point in points), default=0.0)
        rows.append({"X": budget, "closed": closed, "numeric": numeric, "relative_gap": (numeric - closed) / closed})
    optimum = None
    if solution.budget.is_finite:
        memory = 1000.0

        def intensity(budget):
            return float(solution.work.subs(X, budget)) / (budget - memory)

        found = minimize_scalar(intensity, bounds=(memory * 1.000001, memory * 1000), method="bounded",
                                options={"xatol": 1e-7 * memory})
        closed = float(solution.intensity.subs(S, memory))
        optimum = {"S": memory, "closed_budget": float(solution.budget.subs(S, memory)), "numeric_budget": float(found.x),
                   "closed": closed, "numeric": float(found.fun), "relative_gap": (found.fun - closed) / closed}
    passed = all(abs(row["relative_gap"]) < 1e-6 for row in rows)
    return {"tile": rows, "budget": optimum, "passed": bool(passed and (optimum is None or abs(optimum["relative_gap"]) < 1e-4))}


def _tidy(expression):
    return sp.powsimp(sp.simplify(expression), force=True)


def _degrees(monomial, variables, role):
    """Return powers of the positive monomial used in the optimization."""
    poly = sp.Poly(monomial, *variables)
    if len(poly.terms()) != 1 or poly.LC().is_positive is not True:
        raise UnsupportedRequest(f"the {role} expression {monomial} must be a single positive monomial")
    return poly.monoms()[0]


def _terms(dom, variables):
    poly = sp.Poly(dom, *variables)
    terms = []
    for monom, coefficient in zip(poly.monoms(), poly.coeffs()):
        if not coefficient.is_rational or coefficient <= 0:
            raise UnsupportedRequest(f"required-data term {coefficient} must be a positive rational")
        terms.append((Fraction(int(coefficient.p), int(coefficient.q)), monom))
    return terms


def _name(exponent, names):
    return "*".join(name for name, power in zip(names, exponent) for _ in range(power)) or "1"


def _linear_solve(rows, rhs):
    """Solve a rational linear system exactly.

    Return ``(rank, solution, unique)``; ``solution`` is None when inconsistent.
    """
    width = len(rows[0]) if rows else 0
    rows = [[Fraction(x) for x in row] + [Fraction(b)] for row, b in zip(rows, rhs)]
    rank = 0
    for col in range(width):
        pivot = next((r for r in range(rank, len(rows)) if rows[r][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [x / scale for x in rows[rank]]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[rank])]
        rank += 1
    if any(all(x == 0 for x in row[:width]) and row[width] != 0 for row in rows):
        return rank, None, False
    solution = [Fraction(0)] * width
    for r in range(rank):
        column = next(c for c in range(width) if rows[r][c] != 0)
        solution[column] = rows[r][width]
    return rank, solution, rank == width


def _covers(exponents, target):
    """Solve ``min(sum w)`` with every variable covered to at least its target weight.

    Return the optimum and every basic solution that attains it.
    """
    m_count, n_count = len(exponents), len(target)
    best, solutions = None, []
    for zeros in range(m_count + 1):
        for zero_set in combinations(range(m_count), zeros):
            free = [m for m in range(m_count) if m not in zero_set]
            for tight in combinations(range(n_count), len(free)):
                if not free:
                    continue
                rows = [[exponents[m][i] for m in free] for i in tight]
                _, solution, _ = _linear_solve(rows, [target[i] for i in tight])
                if solution is None:
                    continue
                weights = [Fraction(0)] * m_count
                for m, weight in zip(free, solution):
                    weights[m] = weight
                covered = [sum(weights[m] * exponents[m][i] for m in range(m_count)) for i in range(n_count)]
                if any(weight < 0 for weight in weights) or any(c < t for c, t in zip(covered, target)):
                    continue
                value = sum(weights)
                candidate = tuple(weights)
                if best is None or value < best:
                    best, solutions = value, [candidate]
                elif value == best and candidate not in solutions:
                    solutions.append(candidate)
    if best is None:
        raise UnsupportedRequest("a variable of the work expression never occurs in the required-data expression")
    return best, solutions


def _factorize(number):
    """Return the prime exponents of a positive rational."""
    numerator, denominator = sp.factorint(number.numerator), sp.factorint(number.denominator)
    return {prime: Fraction(numerator.get(prime, 0) - denominator.get(prime, 0)) for prime in set(numerator) | set(denominator)}


def _gamma(logs):
    """Turn prime exponents into a number."""
    return sp.prod([sp.Integer(prime) ** sp.Rational(theta) for prime, theta in logs.items()] or [sp.Integer(1)])


def _tile(exponents, coefficients, target, weights):
    """Find the tile making every monomial take its weighted share of the budget.

    A variable the cover over-satisfies must be one for the work bound to be tight.
    The other tile lengths form a family; the canonical member is the one closest
    to the all-ones tile in log space. Each entry is ``(prime exponents of
    gamma_i, e_i)`` for ``variable_i = gamma_i * X**e_i``; an empty dict is one.
    """
    alpha = sum(weights)
    over = [sum(weights[m] * exponents[m][i] for m in range(len(exponents))) - target[i] for i in range(len(target))]
    if any(r < 0 for r in over):
        return None
    ones = [({}, Fraction(0))] * len(target)
    kept = [i for i, r in enumerate(over) if r == 0]
    shares = [weight / (alpha * coefficient) for weight, coefficient in zip(weights, coefficients)]
    primes = sorted({prime for share in shares for prime in _factorize(share)})
    logs = [[_factorize(share).get(prime, 0) for prime in primes] for share in shares]
    solution = _least_norm([[exponents[m][i] for i in kept] for m in range(len(exponents))],
                           [[Fraction(1)] + row for row in logs])
    if solution is None:
        return None
    tile = list(ones)
    for column, i in enumerate(kept):
        tile[i] = ({prime: solution[column][1 + k] for k, prime in enumerate(primes)}, solution[column][0])
    return tile if _shares_hold(tile, exponents, coefficients, weights, alpha) else None


def _least_norm(rows, rhs):
    """Return the smallest solution of a rational system, or None when it has none.

    Small means the least sum of squares over all right-hand sides at once.
    """
    width = len(rows[0]) if rows else 0
    reduced = [[Fraction(x) for x in row] + [Fraction(b) for b in right] for row, right in zip(rows, rhs)]
    pivots = []
    rank = 0
    for col in range(width):
        pivot = next((r for r in range(rank, len(reduced)) if reduced[r][col] != 0), None)
        if pivot is None:
            continue
        reduced[rank], reduced[pivot] = reduced[pivot], reduced[rank]
        scale = reduced[rank][col]
        reduced[rank] = [x / scale for x in reduced[rank]]
        for r in range(len(reduced)):
            if r != rank and reduced[r][col] != 0:
                factor = reduced[r][col]
                reduced[r] = [x - factor * y for x, y in zip(reduced[r], reduced[rank])]
        pivots.append(col)
        rank += 1
    span = len(rhs[0])
    if any(all(x == 0 for x in row[:width]) and any(row[width:]) for row in reduced):
        return None
    free = [c for c in range(width) if c not in pivots]
    basis = []
    for f in free:
        vector = [Fraction(0)] * width
        vector[f] = Fraction(1)
        for r, c in enumerate(pivots):
            vector[c] = -reduced[r][f]
        basis.append(vector)
    result = []
    for i in range(width):
        if i in pivots:
            row = pivots.index(i)
            result.append([reduced[row][width + k] for k in range(span)])
        else:
            result.append([Fraction(0)] * span)
    if basis:
        gram = [[sum(a * b for a, b in zip(u, v)) for v in basis] for u in basis]
        for k in range(span):
            target_vector = [result[i][k] for i in range(width)]
            coefficients = _linear_solve(gram, [sum(n[i] * target_vector[i] for i in range(width)) for n in basis])[1]
            for i in range(width):
                result[i][k] -= sum(c * n[i] for c, n in zip(coefficients, basis))
    return result


def _shares_hold(tile, exponents, coefficients, weights, alpha):
    """Check exactly that each monomial equals its share of the budget."""
    for coefficient, exponent, weight in zip(coefficients, exponents, weights):
        if any(entry is None for entry in tile):
            return False
        scale = sp.prod([_gamma(tile[i][0]) ** power for i, power in enumerate(exponent) if power] or [sp.Integer(1)])
        degree = sum(power * tile[i][1] for i, power in enumerate(exponent) if power)
        if degree != 1 or sp.simplify(coefficient * scale - weight / alpha) != 0:
            return False
    return True


def _present(logs, exponent):
    """Spell ``gamma * X**e`` as ``c * (X * m)**e`` when that is exact, for readable records.

    SymPy itself splits a positive rational out of a fractional power, so the
    compact spelling is produced here; upstream re-parses either form.

    >>> _present({3: Fraction(-1, 2)}, Fraction(1, 2))[1]
    '(X/3)**(1/2)'
    >>> _present({2: Fraction(-1, 3), 5: Fraction(-2, 3)}, Fraction(2, 3))[1]
    '(2*X/5)**(2/3)/2'
    """
    expression = _tidy(_gamma(logs) * X**sp.Rational(exponent))
    if not exponent:
        return expression, str(expression)
    parts = {}
    for prime, theta in logs.items():
        choice = None
        for whole in range(-16, 17):
            split = (theta - whole) / exponent
            if split.denominator == 1 and (choice is None or abs(split) + abs(whole) < choice[0]):
                choice = (abs(split) + abs(whole), int(split), whole)
        if choice is None:
            return expression, str(expression)
        parts[prime] = choice[1:]
    scale = sp.prod([sp.Integer(prime) ** whole for prime, (_, whole) in parts.items()] or [sp.Integer(1)])
    ratio = sp.prod([sp.Integer(prime) ** split for prime, (split, _) in parts.items()] or [sp.Integer(1)])
    power = sp.Rational(exponent)
    text = _ratio_text(ratio, power == 1)
    if power != 1:
        text = f"{text}**({power})"
    if scale.q == 1:
        return expression, text if scale == 1 else f"{text}*{scale.p}"
    return expression, f"{text}/{scale.q}" if scale.p == 1 else f"{text}*({scale})"


def _ratio_text(ratio, plain):
    """Spell ``ratio * X`` as ``X``, ``X/3``, ``2*X`` or ``(2*X/5)``."""
    sign = "-" if ratio < 0 else ""
    number = abs(ratio)
    if number == 1:
        text = str(X)
    elif number.q == 1:
        text = f"{number.p}*{X}"
    elif number.p == 1:
        text = f"{X}/{number.q}"
    else:
        text = f"{number.p}*{X}/{number.q}"
    return sign + text if plain or number == 1 else f"{sign}({text})"
