"""Run the worked GEMM docstring examples as part of unittest discovery."""

import doctest

from gemm import exact, graphs, model, replay, soap


def load_tests(loader, tests, pattern):
    for module in (model, replay, exact, soap, graphs):
        tests.addTests(doctest.DocTestSuite(module))
    return tests
