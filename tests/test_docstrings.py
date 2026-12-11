"""Execute public examples as part of normal unittest discovery."""

import doctest
from importlib import import_module
from pkgutil import walk_packages

import deinsum


def load_tests(loader, tests, pattern):
    """Discover doctests in the installed package, including the public entry point."""
    tests.addTests(doctest.DocTestSuite(deinsum))
    for module in walk_packages(deinsum.__path__, deinsum.__name__ + "."):
        tests.addTests(doctest.DocTestSuite(import_module(module.name)))
    return tests
