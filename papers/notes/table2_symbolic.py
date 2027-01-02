"""Compare native symbolic terms with independent Table 2 targets.

Run from the root after installing the package. The targets live here,
outside the engine. Work-only rows and transformed kernels remain visible.
"""

from fractions import Fraction
from deinsum import (
    Polynomial, PowerProduct, SymbolicTerm, analyze_symbolic, analyze_projections,
    analyze_space_time, analyze_joint_products, analyze_joint_supply, analyze_recursive_supply, cholesky, gemm, jacobi1d, lu,
    polybench_three_mm, symm, syrk, triangular_syrk, trmm, two_mm,
    analyze_ordered_projections, ordered_lu, ordered_cholesky, scaled_gemm,
)


def target(symbols, coefficient=1, *, radicand=1, root=1, exponent=Fraction(-1, 2)):
    """Spell an independent Table 2 comparison monomial."""
    return SymbolicTerm(Polynomial.monomial(tuple(symbols), coefficient),
                        PowerProduct(Fraction(radicand), root, (("S", exponent),)))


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
    # Dedicated analyzers have different proof scopes. Use the same exact
    # comparison, with independently specified paper and certified targets.
    stencil = analyze_space_time(jacobi1d(17, 9))
    expected = target("MT", 2, exponent=Fraction(-1))
    equal = stencil.term.leading.equivalent(expected)
    matches += equal
    failed += not equal
    print(f"Jacobi-1D: M=N-2, bulk asymptote; {stencil.term.leading}: "
          f"{'MATCH' if equal else 'DIFFERS'}")
    weaker = 0
    for label, program, paper, certified in (
        ("LU", lu(7), target("NNN", Fraction(2, 3)), None),
        ("Cholesky", cholesky(7), target("NNN", Fraction(1, 3)),
         target("NNN", radicand=Fraction(1, 18), root=2)),
        ("SYRK triangle", triangular_syrk(7, 11), target("MNN"),
         target("MNN", radicand=Fraction(1, 2), root=2)),
    ):
        report = analyze_projections(program)
        candidate = report.candidates[-1]
        term = candidate.term.leading
        equal = term.equivalent(paper)
        known = certified is not None and term.equivalent(certified)
        matches += equal
        weaker += not equal and known
        failed += not (equal or known)
        print(f"{label}: reduced source domain; {candidate.kind}; "
              f"χ(X) = {candidate.cap}; X0 = {candidate.budget_factor}*S; ρ = {candidate.intensity}")
        print(f"  leading = {term}; target = {paper}: "
              f"{'MATCH' if equal else 'CERTIFIED WEAKER' if known else 'DIFFERS'}")
    for label, program, expected in (
        ("2MM", two_mm(5, 5, 5, 5), target("NNN", 4)),
        ("3MM fork", polybench_three_mm(5, 5, 5, 5, 5), target("NNN", 6)),
    ):
        report = analyze_joint_products(program, dimensions=dict.fromkeys(program.extents, "N"))
        mixed = analyze_joint_supply(program, dimensions=dict.fromkeys(program.extents, "N"))
        recursive = analyze_recursive_supply(program, dimensions=dict.fromkeys(program.extents, "N"))
        equal = all(term.leading.equivalent(expected) for term in (report.term, mixed.bulk_term, recursive.bulk_term))
        matches += equal
        failed += not equal
        print(f"{label}: shared budget, compute-once cap; "
              f"χ(X) = {report.cap}; X0 = {report.budget_factor}*S; ρ = {report.intensity}")
        print(f"  mixed supply, native recomputation permitted, long-reduction regime: {mixed.bulk_term.leading}")
        print("  cap classes: " + " + ".join(str(c.cap) for c in mixed.classes))
        print(f"  recursive forest: {recursive.bulk_term.leading}; same finite cap at S=8: " +
              str(recursive.finite_bound(8) == mixed.finite_bound(8)))
        print(f"  leading = {report.term.leading}; target = {expected}: {'MATCH' if equal else 'DIFFERS'}")
    # Additional full ordered-writer controls of existing rows, not new
    # Table 2 rows. Compare under the strict physical version contract.
    for label,program,name,paper,certified in (
        ("GEMM scaling",scaled_gemm(7,11,13),"product",target("IJK",2),None),
        ("LU two stages",ordered_lu(7),"update",target("NNN",Fraction(2,3)),None),
        ("Cholesky right-looking three stages",ordered_cholesky(7),"update",
         target("NNN",Fraction(1,3)),target("NNN",radicand=Fraction(1,18),root=2)),
    ):
        dims = dict(i="I",j="J",k="K") if name=="product" else None
        report = analyze_ordered_projections(program,name,dimensions=dims)
        term = report.candidates[-1].term.leading
        equal = term.equivalent(paper)
        known = certified is not None and term.equivalent(certified)
        failed += not (equal or known)
        volumes = "; ".join(f"{n}: {v}" for n,v in program.symbolic_work(dimensions=dims).items())
        print(f"{label}: {report.contract}; V = {volumes}")
        print(f"  leading = {term}; target = {paper}: "
              f"{'MATCH' if equal else 'CERTIFIED WEAKER' if known else 'DIFFERS'} (supplemental)")
    print(f"{matches} algebraic matches on declared models, {weaker} known weaker bounds, "
          f"{failed} unexpected differences.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
