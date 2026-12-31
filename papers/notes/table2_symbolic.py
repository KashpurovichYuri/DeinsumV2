"""Compare native symbolic terms with independent Table 2 targets.

Run from the root after installing the package. The targets live here,
outside the engine. Work-only rows and transformed kernels remain visible.
"""

from fractions import Fraction
from deinsum import (
    Polynomial, PowerProduct, SymbolicTerm, analyze_symbolic, cholesky, gemm, lu,
    polybench_three_mm, symm, syrk, triangular_syrk, trmm, two_mm,
)


def target(symbols, coefficient):
    """Spell an independent Table 2 comparison monomial."""
    return SymbolicTerm(Polynomial.monomial(tuple(symbols), coefficient),
                        PowerProduct(Fraction(1), 1, (("S", Fraction(-1, 2)),)))


def cases():
    """List row/control declarations, dimension mappings, targets and source qualifications."""
    return (
        ("GEMM", gemm(7, 11, 13), dict(i="I", j="J", k="K"), target("IJK", 2),
         "fresh, unit alpha; corrected cubic"),
        ("SYRK square", syrk(7, 11), {}, target("MNN", 1),
         "different domain from PolyBench"),
        ("SYMM dense", symm(7, 11), {}, target("MMN", 2),
         "different access/updates from PolyBench"),
        ("TRMM fresh", trmm(7, 11), {}, target("MMN", 1),
         "fresh triangular product; source version proof open"),
        ("SYRK triangle", triangular_syrk(7, 11), {}, None,
         "work only; versions"),
        ("LU", lu(7), {}, None, "work only; versions"),
        ("Cholesky", cholesky(7), {}, None, "work only; versions"),
        ("2MM", two_mm(2, 3, 4, 5), {}, None, "joint accounting"),
        ("3MM fork", polybench_three_mm(2, 3, 2, 4, 3), {}, None, "joint accounting"),
    )


def main():
    """Check the claimed terms by algebraic equivalence and print open proof obligations."""
    matches = 0
    failed = 0
    for label, program, dimensions, expected, scope in cases():
        report = analyze_symbolic(program, dimensions=dimensions)
        print(f"{label}: {scope}")
        print("  V = " + " + ".join(f"{volume.statement}: {volume.work}" for volume in report.volumes))
        if expected is None:
            print("  OPEN: " + "; ".join(report.reasons))
            failed += report.term is not None
            continue
        equal = report.term is not None and report.term.leading.equivalent(expected)
        matches += equal
        failed += not equal
        print(f"  χ(X) = {report.cap}; X0 = {report.budget_factor}*S; ρ = {report.intensity}")
        leading = report.term.leading if report.term is not None else report.reasons
        print(f"  leading = {leading}; target = {expected}: {'MATCH' if equal else 'DIFFERS'}")
    print(f"{matches} algebraic matches on declared models, {failed} differences.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
