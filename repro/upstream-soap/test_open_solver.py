"""Check the open solver's closed forms against their expected shapes and a numerical solve."""

import json
import unittest
import sympy as sp

import open_solver
from open_solver import S, X, OpenSolver, UnsupportedRequest, numerical_check, solve

GEMM = "i*j + i*k + j*k;i*j*k"
MTTKRP_FUSED = "i*j*k + i*l + j*l + k*l;i*j*k*l"
MTTKRP_CONSUMER = "i*j*k + j*k*l + i*l;i*j*k*l"
MTTKRP_PRODUCT = "j*l + k*l;j*k*l"
EVERY_REQUEST = (GEMM, MTTKRP_FUSED, MTTKRP_CONSUMER, MTTKRP_PRODUCT, "2*i*j + i*k + j*k;i*j*k")


def same(left, right):
    """Compare two symbolic expressions exactly."""
    return sp.simplify(left - right) == 0


class ClosedFormTests(unittest.TestCase):
    def test_gemm_recovers_the_soap_result(self):
        solution = solve(GEMM)
        self.assertEqual(solution.variables, ("i", "j", "k"))
        for tile in solution.tiles:
            self.assertTrue(same(tile, (X / 3) ** sp.Rational(1, 2)))
        self.assertTrue(same(solution.work, (X / 3) ** sp.Rational(3, 2)))
        self.assertTrue(same(solution.budget, 3 * S))
        self.assertTrue(same(solution.intensity, sp.sqrt(S) / 2))

    def test_fused_mttkrp_recovers_the_parameters_deinsum_prints(self):
        solution = solve(MTTKRP_FUSED)
        a = (2 * X / 5) ** sp.Rational(1, 3)
        for tile, expected in zip(solution.tiles, (a, a, a, a * a / 2)):
            self.assertTrue(same(tile, expected))
        self.assertTrue(same(solution.budget, 5 * S / 2))
        self.assertTrue(same(solution.intensity, S ** sp.Rational(2, 3) / 3))

    def test_single_mttkrp_statements_have_their_own_optima(self):
        product, consumer = solve(MTTKRP_PRODUCT), solve(MTTKRP_CONSUMER)
        self.assertEqual(product.tile_texts, ("X/2", "X/2", "1"))
        self.assertTrue(same(product.intensity, S))
        # The consumer alone is not the symmetric cube: its optimum lies where j and k are smaller.
        self.assertTrue(same(consumer.work, (X / 3) ** sp.Rational(3, 2)))
        self.assertTrue(same(consumer.intensity, sp.sqrt(S) / 2))

    def test_every_answer_passes_its_numerical_check(self):
        for request in EVERY_REQUEST:
            with self.subTest(request=request):
                report = numerical_check(request, solve(request))
                self.assertTrue(report["passed"], report)
                self.assertTrue(all(abs(row["relative_gap"]) < 1e-6 for row in report["tile"]))

    def test_doubling_work_doubles_intensity_and_numerical_work_at_the_same_tile(self):
        request = GEMM.replace(";i*j*k", ";2*i*j*k")
        solution = solve(request)
        self.assertTrue(same(solution.intensity, sp.sqrt(S)))
        check = numerical_check(request, solution, budgets=(12,))
        self.assertAlmostEqual(check["tile"][0]["numeric"], 16)
        self.assertTrue(check["passed"])

    def test_failed_numerical_check_does_not_send_a_reply(self):
        solver = OpenSolver()
        with self.assertRaisesRegex(UnsupportedRequest, "numerical check"):
            solver.send_command("1000*i*j + i*k + j*k;i*j*k")
        self.assertFalse(solver.log[-1]["check"]["passed"])
        self.assertNotIn("response", solver.log[-1])

    def test_reply_is_in_upstreams_format_and_survives_its_rewriting(self):
        reply = json.loads(solve(GEMM).response())
        self.assertEqual(list(reply), ["variables", "rhoOpts", "varsOpt", "Xopts", "inner_tile", "outer_tile"])
        for field in ("variables", "varsOpt", "inner_tile", "outer_tile"):
            self.assertEqual(len(reply[field]), 3)
        self.assertEqual(reply["Xopts"], ["3*S"])
        # upstream's parse_solution applies these replacements before sympifying every field
        rewritten = json.loads(json.dumps(reply).replace("Inf", "oo").replace("^", "**").replace("S", "Ss"))
        self.assertEqual([str(sp.sympify(text)) for text in rewritten["inner_tile"]], ["sqrt(Ss)"] * 3)
        self.assertEqual(str(sp.sympify(rewritten["rhoOpts"][0])), "sqrt(Ss)/2")

    def test_inner_tile_at_the_best_budget_is_the_published_tile(self):
        reply = json.loads(solve(MTTKRP_FUSED).response())
        at_best = [sp.sympify(text.replace("S", "Ss")) for text in reply["inner_tile"]]
        memory = sp.Symbol("Ss")  # upstream's rewrite creates it without assumptions
        for tile in at_best[:3]:
            self.assertTrue(same(tile, memory ** sp.Rational(1, 3)))
        self.assertTrue(same(at_best[3], memory ** sp.Rational(2, 3) / 2))

    def test_requests_without_a_closed_form_are_rejected_not_guessed(self):
        for request, message in [
            ("i*j + i;i*j", "weight zero"),  # a dominated monomial: the cover bound is loose here
            ("i*S;j*k", "rewrites every 'S'"),
            ("i + j", "a request is"),
            ("i*j*k + i;j*k*l", "never occurs"),
        ]:
            with self.subTest(request=request), self.assertRaisesRegex(UnsupportedRequest, message):
                solve(request)

    def test_a_dominated_monomial_really_does_make_the_cover_loose(self):
        # Ignoring the monomial i, the cover would claim (X/2)**2. In truth i*j <= i*j + i <= X - i <= X - 1,
        # which i = 1 and j = X - 1 attain: at X = 1000 the true optimum is 999, not 250000.
        budget = 1000
        self.assertEqual(1 * (budget - 1), budget - 1)
        self.assertLess(budget - 1, (budget / 2) ** 2)

    def test_solver_matches_the_calls_upstream_makes(self):
        solver = OpenSolver(check=False)
        solver.start_solver()
        solver.set_timeout(300)
        reply = solver.send_command(GEMM)
        solver.end_solver()
        self.assertEqual((solver.status, solver.log[0]["request"], solver.log[0]["check"]),
                         ("disconnected", GEMM, None))
        self.assertEqual(json.loads(reply)["Xopts"], ["3*S"])

    def test_doctests(self):
        import doctest
        self.assertEqual(doctest.testmod(open_solver).failed, 0)


if __name__ == "__main__":
    unittest.main()
