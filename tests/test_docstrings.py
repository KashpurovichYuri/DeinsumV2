"""Run the worked contraction examples as part of unittest discovery."""

import doctest

from gemm import exact, graphs, model, replay, soap
from contractions import exact as dense_exact, examples, model as dense_model, mttkrp, replay as dense_replay, schedules


def load_tests(loader, tests, pattern):
    for module in (model, replay, exact, soap, graphs, dense_model, examples, dense_replay, schedules, dense_exact, mttkrp):
        tests.addTests(doctest.DocTestSuite(module))
    return tests
